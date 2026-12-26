"""检测执行器：把一帧图像按当前方案处理为 FrameResult。

本模块不依赖界面，可在测试、批处理与推理线程中直接使用。
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..ai.detector import Detector, DetectParams, ModelError
from ..ai.ocr import OcrParams, OcrService, run_ocr
from ..ai.tracking import Counter2D, CountLine, CountZone, ObjectTracker
from ..core.log import log
from ..core.types import CheckItem, Defect, Detection, Frame, FrameResult, Verdict, merge_verdicts
from ..flow.engine import FlowEngine, FlowError, Services, signature
from ..vision import ops
from ..vision.calibration import Calibration
from ..vision.defects import DefectInspector
from ..vision.measure import Ruler, apply_tolerance, measure_object, product_mask, run_items
from .scheme import merge_scheme


def _roi(value) -> tuple[int, int, int, int] | None:
    return tuple(int(v) for v in value) if value else None  # type: ignore[return-value]


def count_rules(detections: list[Detection], rules: list[dict]) -> list[CheckItem]:
    """数量规则：某类目标的数量须在 [min, max] 内；max 为 None 表示不限。"""
    out = []
    for rule in rules:
        n = sum(1 for d in detections if d.label == rule["label"])
        low, high = int(rule.get("min", 0)), rule.get("max")
        ok = n >= low and (high is None or n <= int(high))
        limit = f"≥{low}" if high is None else f"{low}～{high}"
        out.append(CheckItem(f"{rule['label']}数量", Verdict.OK if ok else Verdict.NG, f"{n}（要求 {limit}）"))
    return out


class Runner:
    def __init__(self, detector: Detector | None = None, ocr: OcrService | None = None):
        self.detector = detector or Detector()
        self.defect_detector = Detector(self.detector.prefer)
        self.ocr = ocr or OcrService()
        self.calibration = Calibration()
        self.flow: FlowEngine | None = None
        self.flow_error = ""
        self.services = Services(self.ocr, self.calibration, self.detector)
        self._lock = threading.RLock()
        self._ocr_pool = ThreadPoolExecutor(1, thread_name_prefix="ocr")
        self._ocr_future: Future | None = None
        self._ocr_last: tuple[list, list] = ([], [])
        self._ocr_error = ""
        self.configure({})

    # —— 配置 ——
    def configure(self, scheme: dict, calibration: Calibration | None = None) -> None:
        """应用方案。追踪配置未变化时保留计数，避免调整无关参数时清零。"""
        with self._lock:
            old = getattr(self, "scheme", None)
            self.scheme = merge_scheme(scheme)
            if calibration is not None:
                self.calibration = calibration
            if old is None or old["defect"] != self.scheme["defect"]:
                self.inspector = DefectInspector(self.scheme["defect"])
            if old is None or old["track"] != self.scheme["track"] or old["mode"] != self.scheme["mode"]:
                self._build_tracker(old)
            if old is None or old["ocr"] != self.scheme["ocr"]:
                self._ocr_last, self._ocr_error = ([], []), ""
            self.services.calibration = self.calibration
            if old is None or signature(old["flow"]) != signature(self.scheme["flow"]):
                try:
                    self.flow, self.flow_error = FlowEngine(self.scheme["flow"], self.services), ""
                except FlowError as exc:
                    self.flow, self.flow_error = None, str(exc)

    def _build_tracker(self, old: dict | None) -> None:
        t = self.scheme["track"]
        lines = [CountLine(x["name"], tuple(x["p1"]), tuple(x["p2"])) for x in t["lines"]]
        zones = [CountZone(z["name"], [tuple(p) for p in z["points"]]) for z in t["zones"]]
        self.counter = Counter2D(lines, zones, t["margin"])
        # 颜色分割的 score 是填充率，不能用来区分高低置信度，故阈值设低
        high = 0.1 if t["source"] == "color" else 0.25
        self.tracker = ObjectTracker(high=high, low=0.05, buffer=int(t["buffer"]))

    def reset(self) -> None:
        """更换来源时调用：清空追踪、计数与 OCR 缓存。"""
        with self._lock:
            self.tracker.reset()
            self.counter.reset()
            self._ocr_last, self._ocr_error = ([], []), ""

    def close(self) -> None:
        self._ocr_pool.shutdown(wait=False, cancel_futures=True)
        self.ocr.close()

    # —— 处理 ——
    def process(self, frame: Frame, live: bool = False, commit: bool = True) -> FrameResult:
        """live 为真时 OCR 异步执行，画面不等待识别完成。commit 为假时流程不写库、不通信。"""
        start = time.perf_counter()
        with self._lock:
            image = self.calibration.undistort(frame.image)
            if image is not frame.image:
                frame = Frame(image, frame.index, frame.timestamp, frame.source, frame.captured_at)
            result = FrameResult(frame, device=self.detector.device)
            self._commit = commit
            handler = getattr(self, "_" + self.scheme["mode"])
            try:
                handler(result, live)
            except ModelError as exc:
                result.messages.append(str(exc))
            result.total_ms = (time.perf_counter() - start) * 1000
            return result

    def _params(self, roi=None) -> DetectParams:
        d = self.scheme["detect"]
        return DetectParams(d["conf"], d["iou"], d["classes"], _roi(roi if roi is not None else d["roi"]), d["imgsz"])

    def _detect(self, result: FrameResult, live: bool) -> None:
        result.detections = self.detector.predict(result.frame.image, self._params())
        result.inference_ms = self.detector.last_ms
        self._mark_roi(result, self.scheme["detect"]["roi"])
        if rules := self.scheme["detect"]["rules"]:
            result.checks = count_rules(result.detections, rules)
            result.verdict = merge_verdicts([c.verdict for c in result.checks])

    def _defect(self, result: FrameResult, live: bool) -> None:
        cfg = self.scheme["defect"]
        image = result.frame.image
        deep, error = self.deep_defects(image, cfg) if cfg["deep"]["enabled"] else (None, "")
        out = self.inspector.inspect(image, Ruler(self.calibration, image.shape), deep, error)
        result.verdict, result.defects, result.checks = out.verdict, out.defects, out.checks
        result.measurements, result.processed = out.measurements, out.processed
        if cfg["deep"]["enabled"]:
            result.inference_ms = self.defect_detector.last_ms

    def deep_defects(self, image: np.ndarray, cfg: dict) -> tuple[list[Defect] | None, str]:
        """深度学习缺陷检测。通用预训练模型不认识缺陷，必须拒绝而不是输出“合格”。"""
        path = cfg.get("model", "")
        if not path:
            return None, "未选择缺陷检测模型，请先在“模型训练”中训练"
        det = self.defect_detector
        if det.info is None or det.info.path != path:
            try:
                det.load(path)
            except ModelError as exc:
                return None, str(exc)
        if det.info and det.info.is_generic:
            return None, "所选模型是通用预训练模型，不具备缺陷识别能力，请使用自行训练的缺陷模型"
        found = det.predict(image, DetectParams(conf=cfg["deep"]["conf"]))
        name = Path(path).name
        return [Defect(d.label, d.box, d.score, "深度学习", f"模型 {name}") for d in found], ""

    def _measure(self, result: FrameResult, live: bool) -> None:
        cfg, image = self.scheme["measure"], result.frame.image
        ruler = Ruler(self.calibration, image.shape)
        failed: list[str] = []
        if cfg["auto"]:
            s = cfg["segment"]
            mask = product_mask(image, s["method"], s["value"], s["invert"], s["min_area"])
            if mask is None:
                failed.append("自动测量：画面中没有找到目标")
            else:
                result.processed = mask
                result.measurements += measure_object(mask, ruler)
        items, errors = run_items(image, cfg["items"], ruler)
        failed += errors
        result.measurements = apply_tolerance(result.measurements + items, cfg["tolerances"])
        if self.calibration.has_scale and ruler.calib is None:
            w, h = self.calibration.image_size
            result.messages.append(f"图像分辨率与标定时（{w}×{h}）不同，标定无效，结果以像素显示")
        result.messages += failed
        by_name = {m.name: m for m in result.measurements}
        for name, tol in cfg["tolerances"].items():
            m = by_name.get(name)
            if m is None:
                result.checks.append(CheckItem(name, Verdict.UNKNOWN, "未测到"))
            elif m.verdict is None:
                result.checks.append(CheckItem(name, Verdict.UNKNOWN, f"公差单位 {tol.get('unit')} 与测量单位 {m.unit} 不一致"))
            else:
                result.checks.append(CheckItem(name, m.verdict, f"{m.text}（{m.lower:g}～{m.upper:g}）"))
        if result.checks:
            result.verdict = merge_verdicts([c.verdict for c in result.checks])

    def _track(self, result: FrameResult, live: bool) -> None:
        cfg, frame = self.scheme["track"], result.frame
        if cfg["source"] == "color":
            start = time.perf_counter()
            classes = [ops.ColorClass(c["name"], tuple(c["low"]), tuple(c["high"])) for c in cfg["colors"]]
            if not classes:
                result.messages.append("尚未设置颜色类别")
            found = ops.detect_color_blobs(frame.image, classes, cfg["min_area"], cfg["min_fill"], _roi(cfg["roi"]))
            result.inference_ms = (time.perf_counter() - start) * 1000
            result.device = "传统算法"
        else:
            found = self.detector.predict(frame.image, self._params(cfg["roi"]))
            result.inference_ms = self.detector.last_ms
        result.detections = self.tracker.update(found, frame.timestamp)
        ruler = Ruler(self.calibration, frame.image.shape)
        for det in result.detections:
            track = self.tracker.tracks[det.track_id]  # type: ignore[index]
            det.label = track.label
            speed = track.speed()
            if speed is not None:
                scale = ruler.calib.local_scale(det.center) if ruler.calib else 1.0
                det.extra["speed"], det.extra["speed_unit"] = speed * scale, ruler.unit + "/s"
            if cfg["trail"]:
                det.extra["trail"] = list(track.points)
        result.events = self.counter.update(result.detections, self.tracker.tracks, frame.timestamp)
        for event in result.events:
            track = self.tracker.tracks[event["track_id"]]
            if track.flags:
                event["verdict"] = Verdict.NG if track.flags["bad"] > track.flags["good"] else Verdict.OK
        result.counts = self.counter.summary()
        self._mark_roi(result, cfg["roi"])
        for line in self.counter.lines:
            s = result.counts["lines"][line.name]
            result.overlay.append({"type": "count_line", "p1": line.p1, "p2": line.p2,
                                   "text": f"{line.name}  正向 {s['forward']}  反向 {s['backward']}"})
        for zone in self.counter.zones:
            s = result.counts["zones"][zone.name]
            result.overlay.append({"type": "zone", "points": zone.points,
                                   "text": f"{zone.name}  当前 {s['now']}  累计 {s['total']}"})

    def _ocr(self, result: FrameResult, live: bool) -> None:
        cfg = self.scheme["ocr"]
        params = OcrParams(_roi(cfg["roi"]), cfg["read_text"], cfg["read_code"], cfg["min_score"], cfg["regex"],
                           cfg["expected"])
        image = result.frame.image
        if not live:
            start = time.perf_counter()
            try:
                result.texts, result.checks = run_ocr(self.ocr, image, params)
            except Exception as exc:
                log.error("文字识别失败：%s", exc)
                result.messages.append(f"文字识别失败：{exc}")
                return
            result.inference_ms = (time.perf_counter() - start) * 1000
        else:
            if self._ocr_future is not None and self._ocr_future.done():
                try:
                    self._ocr_last, self._ocr_error = self._ocr_future.result(), ""
                except Exception as exc:
                    self._ocr_error = f"文字识别失败：{exc}"
                self._ocr_future = None
            if self._ocr_future is None:
                self._ocr_future = self._ocr_pool.submit(run_ocr, self.ocr, image.copy(), params)
            result.texts, result.checks = self._ocr_last
            if self._ocr_error:
                result.messages.append(self._ocr_error)
        if result.checks:
            result.verdict = merge_verdicts([c.verdict for c in result.checks])
        self._mark_roi(result, cfg["roi"])

    def _flow(self, result: FrameResult, live: bool) -> None:
        if self.flow is None or not self.flow.order:
            result.messages.append(self.flow_error or "流程为空，请先在“流程编辑”页添加节点")
            return
        self.flow.run_frame(result, self._commit, live)
        source = result.frame.image
        for i in reversed(self.flow.order):  # “处理结果”画面取流程中最后一幅中间图像
            out = self.flow.outputs.get(i)
            if out is not None and (image := out.data.get("image")) is not None and image is not source:
                result.processed = image
                break

    @staticmethod
    def _mark_roi(result: FrameResult, roi) -> None:
        if roi:
            result.overlay.append({"type": "roi", "rect": tuple(roi)})
