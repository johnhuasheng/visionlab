"""文字、条形码与二维码识别。"""

from __future__ import annotations

import re
import subprocess
import threading
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from ..core import paths, proc
from ..core.imgio import to_bgr
from ..core.log import log
from ..core.types import CheckItem, TextItem, Verdict
from .ocr_worker import receive, send

REGEX_PRESETS = {
    "不过滤": "",
    "序列号（字母数字 6 位以上）": r"(?<![A-Z0-9])(?=[A-Z]*\d)[A-Z0-9]{6,}(?![A-Z0-9])",
    "生产日期": r"(?<![A-Z0-9])(?:19|20)\d{2}[-/.年]?(?:1[0-2]|0?[1-9])[-/.月]?(?:3[01]|[12]\d|0?[1-9])日?(?![A-Z0-9])",
    "纯数字": r"\d+",
}


class OcrError(RuntimeError):
    pass


class RapidEngine:
    """RapidOCR：PP-OCR 模型的 ONNX 版本，模型随安装包提供，可离线使用。"""

    name = "RapidOCR（PP-OCR ONNX）"

    def __init__(self) -> None:
        import logging

        from rapidocr import RapidOCR

        logging.getLogger("RapidOCR").setLevel(logging.WARNING)
        self._engine = RapidOCR()

    def read(self, image: np.ndarray) -> list[TextItem]:
        result = self._engine(image)
        if result.txts is None:
            return []
        return [TextItem(t, float(s), [(float(x), float(y)) for x, y in b])
                for t, s, b in zip(result.txts, result.scores, result.boxes, strict=True)]

    def close(self) -> None:
        pass


class PaddleEngine:
    """PaddleOCR，运行在独立进程中。首次使用需要联网下载模型。"""

    name = "PaddleOCR"

    def __init__(self, timeout: float = 300.0) -> None:
        self._log = open(paths.logs_dir() / "paddleocr.log", "ab")  # noqa: SIM115
        self._proc = proc.popen(proc.worker_command("ocr"), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=self._log)
        reply = self._receive(timeout)
        if not reply.get("ready"):
            self.close()
            raise OcrError(reply.get("error", "PaddleOCR 启动失败"))

    def _receive(self, timeout: float) -> dict:
        # 管道读取没有超时参数，用定时器终止卡死的进程
        timer = threading.Timer(timeout, self._proc.kill)
        timer.start()
        try:
            message = receive(self._proc.stdout)
        finally:
            timer.cancel()
        if message is None:
            raise OcrError("PaddleOCR 进程已退出，详见 logs/paddleocr.log")
        return message[0]

    def read(self, image: np.ndarray) -> list[TextItem]:
        image = np.ascontiguousarray(to_bgr(image))
        try:
            send(self._proc.stdin, {"shape": image.shape}, image.tobytes())
        except OSError as exc:
            raise OcrError("PaddleOCR 进程已退出，详见 logs/paddleocr.log") from exc
        reply = self._receive(60)
        if "error" in reply:
            raise OcrError(reply["error"])
        return [TextItem(t, s, [tuple(p) for p in b]) for t, s, b in reply["items"]]

    def close(self) -> None:
        for stream in (self._proc.stdin, self._proc.stdout):
            if stream:
                try:
                    stream.close()
                except OSError:
                    pass
        try:
            self._proc.wait(3)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait()
        self._log.close()


ENGINES: dict[str, Callable[[], RapidEngine | PaddleEngine]] = {"paddle": PaddleEngine, "rapid": RapidEngine}


class OcrService:
    """按设置选择引擎；auto 先试 PaddleOCR，失败时改用 RapidOCR 并说明原因。"""

    def __init__(self, choice: str = "auto"):
        self.choice = choice
        self._engine: RapidEngine | PaddleEngine | None = None
        self._lock = threading.Lock()
        self.fallback_reason = ""

    @property
    def engine_name(self) -> str:
        return self._engine.name if self._engine else "未启动"

    def set_choice(self, choice: str) -> None:
        with self._lock:
            if choice != self.choice:
                self.choice = choice
                self._close()

    def _close(self) -> None:
        if self._engine:
            self._engine.close()
            self._engine = None

    def close(self) -> None:
        with self._lock:
            self._close()

    def _ensure(self) -> RapidEngine | PaddleEngine:
        if self._engine is None:
            order = ["paddle", "rapid"] if self.choice == "auto" else [self.choice]
            errors = []
            for key in order:
                try:
                    self._engine = ENGINES[key]()
                    break
                except Exception as exc:  # 引擎依赖众多，任何初始化错误都应尝试下一个
                    errors.append(f"{key}: {exc}")
                    log.warning("OCR 引擎 %s 无法使用：%s", key, exc)
            self.fallback_reason = "；".join(errors)
            if self._engine is None:
                raise OcrError("没有可用的 OCR 引擎。" + self.fallback_reason)
            log.info("OCR 引擎：%s", self._engine.name)
        return self._engine

    def read_text(self, image: np.ndarray) -> list[TextItem]:
        with self._lock:
            engine = self._ensure()
            try:
                return engine.read(to_bgr(image))
            except OcrError:
                self._close()  # 下次调用时重新启动
                raise


def read_codes(image: np.ndarray) -> list[TextItem]:
    """识别条形码与二维码。"""
    import zxingcpp

    out = []
    for code in zxingcpp.read_barcodes(to_bgr(image)):
        p = code.position
        box = [(float(q.x), float(q.y)) for q in (p.top_left, p.top_right, p.bottom_right, p.bottom_left)]
        out.append(TextItem(code.text, 1.0, box, str(code.format).split(".")[-1]))
    return out


@dataclass
class OcrParams:
    roi: tuple[int, int, int, int] | None = None
    read_text: bool = True
    read_code: bool = True
    min_score: float = 0.5
    regex: str = ""
    expected: list[str] = field(default_factory=list)


def _norm(text: str) -> str:
    return re.sub(r"\s+", "", text).upper()


def run_ocr(service: OcrService, image: np.ndarray, p: OcrParams) -> tuple[list[TextItem], list[CheckItem]]:
    """识别、过滤、比对。返回识别项与判定项（设置了比对编号时才有判定）。"""
    pattern = re.compile(p.regex) if p.regex else None  # 非法正则由调用方在界面上提示
    ox = oy = 0
    if p.roi:
        ox, oy, w, h = (int(v) for v in p.roi)
        image = image[oy:oy + h, ox:ox + w]
        if image.size == 0:
            return [], []
    items = service.read_text(image) if p.read_text else []
    items = [i for i in items if i.score >= p.min_score]
    if p.read_code:
        items += read_codes(image)
    out = []
    for item in items:
        item.box = [(x + ox, y + oy) for x, y in item.box]
        if pattern:
            hit = pattern.search(item.text)
            if not hit:
                continue
            item.text = hit.group(0)
        out.append(item)
    checks: list[CheckItem] = []
    if p.expected:
        wanted = {_norm(e) for e in p.expected if e.strip()}
        for item in out:
            item.matched = _norm(item.text) in wanted
        hits = [i.text for i in out if i.matched]
        if hits:
            checks.append(CheckItem("编号比对", Verdict.OK, "、".join(hits)))
        elif out:
            checks.append(CheckItem("编号比对", Verdict.NG, "识别内容与预设编号均不一致"))
        else:
            checks.append(CheckItem("编号比对", Verdict.UNKNOWN, "没有识别到可比对的内容"))
    return out, checks
