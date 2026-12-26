"""应用会话：连接采集线程、推理线程、数据库、通信与界面。

线程关系：采集线程 → FrameSlot → 推理线程 → latest → 界面定时器取用。
界面刷新慢时只会少画几帧，不会阻塞推理。
"""

from __future__ import annotations

import copy
import socket
import threading
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QObject, QTimer, Signal

from ..ai import tracking
from ..ai.detector import Detector, ModelError
from ..ai.ocr import OcrService
from ..capture.sources import Source, create_source
from ..capture.worker import CaptureWorker, FrameSlot, Recorder, State
from ..comm.service import PlcConfig, PlcService
from ..core import paths
from ..core.imgio import imwrite
from ..core.log import log, op_log
from ..core.settings import Settings
from ..core.types import Frame, FrameResult, Verdict
from ..data.database import Database
from ..pipeline.recorder import ResultRecorder
from ..pipeline.runner import Runner
from ..project.project import Project
from ..vision.calibration import Calibration
from . import overlay


def port_free(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


class Session(QObject):
    capture_state = Signal(object, str)  # State, 说明
    source_changed = Signal()
    scheme_changed = Signal()  # 整个方案被替换，面板需要重新读取
    param_changed = Signal(str)  # 单个参数变化
    project_changed = Signal()
    model_loaded = Signal(object)  # ModelInfo 或 None
    model_failed = Signal(str)
    record_added = Signal(object)  # Record
    analysis_changed = Signal(bool)
    plc_changed = Signal()
    calibration_changed = Signal()
    device_changed = Signal(str)
    notice = Signal(str)
    verdict_event = Signal(object, object)  # Verdict, 事件字典

    def __init__(self, settings: Settings, db: Database):
        super().__init__()
        self.settings, self.db = settings, db
        prefer = settings.get("device.prefer", "auto")
        self.detector = Detector(prefer, settings.get("device.half", True))
        self.ocr = OcrService(settings.get("ocr.engine", "auto"))
        self.runner = Runner(self.detector, self.ocr)
        self.recorder = ResultRecorder(db, overlay.render)
        self.apply_save_settings()
        self.plc = PlcService()
        self.runner.services.plc = self.plc
        self.runner.services.render = overlay.render
        self.runner.services.record = self._flow_record
        self.project = Project()
        self.calibration = Calibration()

        self.slot = FrameSlot()
        self.capture: CaptureWorker | None = None
        self.video: Recorder | None = None
        self.analyzing = False
        self.infer_fps = 0.0
        self._latest: FrameResult | None = None
        self._last_frame: Frame | None = None
        self._latest_lock = threading.Lock()
        self._manual = threading.Event()
        self._rerun = threading.Event()
        self._include_current = threading.Event()  # 开始检测时停留的图片尚未检测
        self._times: list[float] = []
        self._stop = threading.Event()
        self._last_record = 0.0
        self._loading = False
        self._warming = False
        self._ready = threading.Event()  # AI 组件已加载，在此之前不开始推理
        QTimer.singleShot(200, self.warm_up)  # 排在窗口显示与打开项目之后，不与它们争抢 CPU

        # 参数连续变化（拖动滑块）时合并后再生效
        self._apply_timer = QTimer(self, singleShot=True, interval=80)
        self._apply_timer.timeout.connect(self.apply_scheme)
        self._thread = threading.Thread(target=self._infer_loop, name="inference", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self.close_source()
        self._stop.set()
        self.slot.close()
        self._thread.join(5)
        self.plc.stop()
        self.runner.close()
        self.recorder.close()
        self.db.close()

    # —— 方案与参数 ——
    @property
    def scheme(self) -> dict:
        return self.project.scheme

    @property
    def mode(self) -> str:
        return self.scheme["mode"]

    def get(self, dotted: str):
        node = self.scheme
        for part in dotted.split("."):
            node = node[part]
        return node

    def set(self, dotted: str, value) -> None:
        *parents, leaf = dotted.split(".")
        node = self.scheme
        for part in parents:
            node = node[part]
        if node.get(leaf) == value:
            return
        node[leaf] = value
        self.project.dirty = True
        self._apply_timer.start()
        self.param_changed.emit(dotted)

    def apply_scheme(self) -> None:
        self._apply_timer.stop()
        self.runner.configure(copy.deepcopy(self.scheme), self.calibration)
        self._rerun.set()

    def set_mode(self, mode: str) -> None:
        if mode != self.mode:
            self.set("mode", mode)
            self.apply_scheme()

    def use_scheme(self, index: int) -> None:
        self.project.active = index
        self.project.dirty = True
        self.apply_scheme()
        self.scheme_changed.emit()
        self._ensure_model()

    def set_project(self, project: Project) -> None:
        self.stop_analysis()
        self.close_source()
        self.project = project
        self.calibration = Calibration.from_dict(project.calibration)
        self.runner.reset()
        self.apply_scheme()
        self.project_changed.emit()
        self.scheme_changed.emit()
        self.calibration_changed.emit()
        op_log.info("打开项目：%s", project.name)
        config = PlcConfig.from_dict(project.plc)
        if config.mode == "virtual":
            for _ in range(9):  # 端口可能被另一个 VisionLab 占用，自动换用后面的端口
                if port_free(config.virtual_port):
                    break
                config.virtual_port += 1
            self.start_plc(config)
        else:  # 真实设备由用户在通信页手动连接
            self.plc.stop()
            self.plc.config = PlcConfig(mode="off")
            self.plc_changed.emit()
        self._ensure_model()
        if project.source and project.source.get("kind") != "camera":
            self.open_source(project.source)  # 相机涉及隐私与占用，由用户手动打开

    def set_calibration(self, calib: Calibration) -> None:
        self.calibration = calib
        self.project.calibration = calib.to_dict()
        self.project.dirty = True
        self.apply_scheme()
        self.calibration_changed.emit()

    # —— 通信 ——
    def start_plc(self, config: PlcConfig) -> str:
        error = self.plc.start(config)
        if error:
            log.error("PLC 通信启动失败：%s", error)
            self.notice.emit(f"PLC 通信启动失败：{error}")
        self.plc.running_flag = self.analyzing
        self.plc_changed.emit()
        return error

    # —— 模型 ——
    def _ensure_model(self) -> None:
        path = self.scheme["detect"]["model"]
        if path and (self.detector.info is None or self.detector.info.path != path):
            self.load_model(path)

    def warm_up(self) -> None:
        """后台加载 PyTorch 并检测推理设备。可重复调用，只执行一次。"""
        if self._warming:
            return
        self._warming = True

        def work() -> None:
            start = time.perf_counter()
            try:
                device = self.detector.device
                tracking.preload()
                log.info("AI 组件加载完成，用时 %.1f 秒", time.perf_counter() - start)
            except Exception:
                log.exception("AI 组件加载失败")
                device = self.detector.known_device or "cpu"
            self._ready.set()
            if not self._stop.is_set():
                self.device_changed.emit(device)

        threading.Thread(target=work, name="ai-warmup", daemon=True).start()

    def load_model(self, path: str) -> None:
        """后台加载模型，结果通过信号返回。"""
        if self._loading:
            self.notice.emit("正在加载模型，请稍候")
            return
        self._loading = True
        self.warm_up()

        def work() -> None:
            self._ready.wait()  # 避免两个线程同时首次导入 PyTorch
            try:
                info = self.detector.load(path)
            except ModelError as exc:
                log.error("%s", exc)
                self.model_failed.emit(str(exc))
            else:
                self.model_loaded.emit(info)
                self._rerun.set()
            finally:
                self._loading = False

        threading.Thread(target=work, name="model-loader", daemon=True).start()

    def set_device(self, prefer: str) -> None:
        self.settings.set("device.prefer", prefer)

        def work() -> None:
            try:
                device = self.detector.set_device(prefer)
                self.runner.defect_detector.set_device(prefer)
            except ModelError as exc:
                self.model_failed.emit(str(exc))
                return
            if prefer == "gpu" and device == "cpu":
                self.notice.emit("未检测到可用的 CUDA GPU，已自动使用 CPU")
            self.device_changed.emit(device)
            self._rerun.set()

        threading.Thread(target=work, name="device-switch", daemon=True).start()

    @property
    def device(self) -> str | None:
        """推理设备；仍在后台检测时为 None。"""
        return self.detector.known_device

    # —— 图像来源 ——
    @property
    def source(self) -> Source | None:
        return self.capture.source if self.capture else None

    def open_source(self, spec: dict, start_paused: bool | None = None) -> None:
        self.close_source()
        source = create_source(spec)
        still = source.kind == "images"
        self.runner.reset()
        # 图片默认停在第一张，由用户逐张或连续播放
        self.capture = CaptureWorker(
            source, self._on_frame, self._on_state, self.slot, drop_frames=self.settings.get("capture.drop_frames"),
            reconnect=self.settings.get("capture.reconnect"), start_paused=still if start_paused is None else start_paused)
        self.project.source = spec
        self.project.dirty = True
        self.capture.start()
        op_log.info("打开图像来源：%s", source.name)
        self.source_changed.emit()

    def close_source(self) -> None:
        self.stop_recording()
        if self.capture is not None:
            if not self.capture.stop():
                log.warning("采集线程未能在规定时间内退出：%s", self.capture.source.name)
            self.capture = None
            with self._latest_lock:
                self._latest = self._last_frame = None
            self.slot.clear()  # 会唤醒推理线程，须在清除上一帧之后
            self.source_changed.emit()
            self.capture_state.emit(State.IDLE, "")

    def _on_frame(self, frame: Frame) -> None:
        if self.video is not None:
            self.video.write(frame.image)

    def _on_state(self, state: State, message: str) -> None:
        if message:
            (log.error if state is State.ERROR else log.warning if state is State.RECONNECTING else log.info)("%s", message)
        self.capture_state.emit(state, message)

    def toggle_pause(self) -> None:
        if self.capture:
            if self.capture.state is State.FINISHED:
                self.runner.reset()
                self.capture.pause(False)
                self.capture.seek(0)
            else:
                self.capture.pause(not self.capture.paused)

    def seek(self, index: int) -> None:
        if self.capture:
            self.runner.reset()  # 跳转后轨迹不连续，继续沿用会造成误计数
            self.capture.seek(index)

    # —— 分析 ——
    def start_analysis(self) -> None:
        if self.analyzing:
            return
        self.runner.reset()
        self.apply_scheme()
        self._last_record = 0.0
        # 当前停留的这张图片也要计入记录。须在 analyzing 之前设置，推理线程据此避免漏记或重复
        if self.source is not None and self.source.kind == "images":
            self._include_current.set()
        else:
            self._include_current.clear()
        self.analyzing = self.plc.running_flag = True
        self.warm_up()
        if not self._ready.is_set():
            self.notice.emit("AI 组件正在加载，完成后自动开始检测")
        op_log.info("开始检测：%s", self.scheme["name"])
        self.analysis_changed.emit(True)

    def stop_analysis(self) -> None:
        if self.analyzing:
            self.analyzing = self.plc.running_flag = False
            op_log.info("停止检测")
            self._rerun.set()
            self.analysis_changed.emit(False)

    def trigger(self) -> None:
        """手动触发：把下一帧结果写入记录。"""
        self._manual.set()
        self._rerun.set()

    def take_latest(self) -> FrameResult | None:
        with self._latest_lock:
            result, self._latest = self._latest, None
            return result

    def _infer_loop(self) -> None:
        while not self._stop.is_set():
            frame = self.slot.get(0.05)
            analyzing = self.analyzing
            while analyzing and not self._ready.wait(0.1):  # 保留已取到的图片，加载完成后再处理
                if self._stop.is_set():
                    return
                analyzing = self.analyzing
            last = self._last_frame
            if analyzing and self._include_current.is_set():
                # 开始检测后可能立即播放，下一张图片已经到达；先补上停留的这张，按新图片处理
                self._include_current.clear()
                if last is not None:
                    self._infer(last, True, False)
                    # 期间可能已停止，或停止后又重新开始
                    analyzing = self.analyzing and not self._include_current.is_set()
                    if frame is None:
                        continue
            rerun = False
            if frame is None:
                # 暂停状态下修改参数，对当前帧重新计算
                if not self._rerun.is_set() or last is None:
                    continue
                if self.capture and self.capture.state is State.RUNNING:
                    self._rerun.clear()
                    continue
                frame, rerun = last, True
            self._last_frame = frame
            self._infer(frame, analyzing, rerun)

    def _infer(self, frame: Frame, analyzing: bool, rerun: bool) -> None:
        """处理一帧并发布结果。rerun 表示同一帧重新计算，默认不写记录。"""
        self._rerun.clear()
        source = self.source
        try:
            if not analyzing:
                result = FrameResult(replace(frame, image=self.runner.calibration.undistort(frame.image)))
            elif rerun and self.mode == "track":
                return  # 同一帧重复送入追踪器会破坏轨迹
            else:
                live = bool(source and (source.live or source.kind == "video"))
                result = self.runner.process(frame, live, commit=not rerun or self._manual.is_set())
                self._store(result, source, rerun)
                now = time.perf_counter()
                self._times = [t for t in self._times if now - t < 1.0] + [now]
                if len(self._times) > 1:
                    self.infer_fps = (len(self._times) - 1) / (self._times[-1] - self._times[0])
        except Exception as exc:
            log.exception("检测过程出错")
            result = FrameResult(frame, messages=[f"检测出错：{exc}"])
        with self._latest_lock:
            self._latest = result

    def _store(self, result: FrameResult, source: Source | None, rerun: bool) -> None:
        project, product, mode = self.project.name, self.scheme["product"], self.mode
        for event in result.events:
            if event["type"] in ("line", "zone"):
                self.db.add_count(project, event["name"], event["direction"], event["label"], event["track_id"])
                self.verdict_event.emit(event.get("verdict"), event)
            if event["type"] == "line" and event.get("verdict"):
                self.plc.submit(event["verdict"])
            if event["type"] == "line" and event.get("verdict") and self.scheme["track"]["record"]:
                single = replace(result, detections=[d for d in result.detections if d.track_id == event["track_id"]])
                self._add(single, project, product, mode, event["verdict"])
        manual = self._manual.is_set()
        self._manual.clear()
        if result.verdict is None or mode in ("track", "flow"):  # 流程由其中的节点决定是否写库与通信
            return
        if manual:
            pass
        elif rerun:
            return
        elif source is not None and source.kind == "images":
            pass  # 图片：每张记录一次
        else:
            how = self.settings.get("inspection.trigger")
            now = time.monotonic()
            if how != "interval" or now - self._last_record < self.settings.get("inspection.interval_s"):
                return
            self._last_record = now
        self._add(result, project, product, mode, result.verdict)
        self.plc.submit(result.verdict)
        self.verdict_event.emit(result.verdict, {"type": "inspect"})

    def _add(self, result: FrameResult, project: str, product: str, mode: str, verdict: Verdict) -> None:
        self.record_added.emit(self.recorder.add(result, project, product, mode, verdict))

    def _flow_record(self, result: FrameResult, verdict: Verdict) -> int:
        record = self.recorder.add(result, self.project.name, self.scheme["product"], "flow", verdict)
        self.record_added.emit(record)
        return record.id

    def apply_save_settings(self) -> None:
        get = self.settings.get
        self.recorder.save = {Verdict.OK: get("inspection.save_ok"), Verdict.NG: get("inspection.save_ng"),
                              Verdict.UNKNOWN: get("inspection.save_unknown")}

    # —— 拍照与录像 ——
    def snapshot(self, result: FrameResult, annotated: bool) -> Path:
        path = paths.captures_dir() / f"{datetime.now():%Y%m%d_%H%M%S_%f}"[:-3]
        path = path.with_name(path.name + ("_标注.png" if annotated else ".png"))
        imwrite(path, overlay.render(result) if annotated else result.frame.image)
        op_log.info("拍照：%s", path)
        return path

    def start_recording(self) -> Path | None:
        if self.capture is None or self.video is not None:
            return None
        fps = self.capture.measured_fps if self.source and self.source.live else (self.source.fps if self.source else 25)
        path = paths.captures_dir() / f"{datetime.now():%Y%m%d_%H%M%S}.mp4"
        self.video = Recorder(path, fps or 25)
        op_log.info("开始录像：%s", path)
        return path

    def stop_recording(self) -> Recorder | None:
        video, self.video = self.video, None
        if video is not None:
            video.close()
            op_log.info("录像结束：%s，共 %d 帧，丢弃 %d 帧", video.path, video.frames, video.dropped)
        return video
