"""各模块共用的数据结构。"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class Verdict(str, Enum):
    OK = "OK"
    NG = "NG"
    UNKNOWN = "UNKNOWN"

    @property
    def text(self) -> str:
        return {"OK": "合格", "NG": "不合格", "UNKNOWN": "无法可靠判断"}[self.value]


def merge_verdicts(verdicts: list[Verdict]) -> Verdict:
    """合并多项判定：任一 NG 即 NG；否则任一 UNKNOWN 即 UNKNOWN；空列表为 UNKNOWN。"""
    if not verdicts:
        return Verdict.UNKNOWN
    if Verdict.NG in verdicts:
        return Verdict.NG
    if Verdict.UNKNOWN in verdicts:
        return Verdict.UNKNOWN
    return Verdict.OK


@dataclass
class Frame:
    """一帧原始图像。timestamp 对视频文件为媒体时间，对相机为单调时钟（秒）。"""

    image: np.ndarray
    index: int = 0
    timestamp: float = 0.0
    source: str = ""
    captured_at: float = field(default_factory=time.time)


@dataclass
class Detection:
    box: tuple[float, float, float, float]  # x1, y1, x2, y2（像素）
    score: float
    class_id: int
    label: str
    track_id: int | None = None
    mask: np.ndarray | None = None  # 多边形 (N, 2)
    keypoints: np.ndarray | None = None  # (K, 3) x, y, conf
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return (x1 + x2) / 2, (y1 + y2) / 2


@dataclass
class Defect:
    """一处缺陷。kind 为缺陷类别，method 说明由哪种算法给出。"""

    kind: str
    box: tuple[float, float, float, float]
    score: float
    method: str
    detail: str = ""


@dataclass
class Measurement:
    """一项测量值。unit 只能是 px、mm、px²、mm²、° 或 ΔE 等明确单位。"""

    name: str
    value: float
    unit: str
    points: list[tuple[float, float]] = field(default_factory=list)
    kind: str = "line"  # line / circle / angle / polygon / none
    lower: float | None = None
    upper: float | None = None

    @property
    def verdict(self) -> Verdict | None:
        """未设公差时返回 None。"""
        if self.lower is None and self.upper is None:
            return None
        if self.lower is not None and self.value < self.lower:
            return Verdict.NG
        if self.upper is not None and self.value > self.upper:
            return Verdict.NG
        return Verdict.OK

    @property
    def text(self) -> str:
        digits = 3 if self.unit == "mm" else 1
        return f"{self.value:.{digits}f} {self.unit}"


@dataclass
class TextItem:
    text: str
    score: float
    box: list[tuple[float, float]]
    kind: str = "text"  # text / 条码格式名
    matched: bool | None = None


@dataclass
class CheckItem:
    """一条检测项目的结论，用于结果面板与数据库。"""

    name: str
    verdict: Verdict
    detail: str = ""


@dataclass
class FrameResult:
    """一帧的完整处理结果，界面、数据库与通信均以此为准。"""

    frame: Frame
    detections: list[Detection] = field(default_factory=list)
    defects: list[Defect] = field(default_factory=list)
    measurements: list[Measurement] = field(default_factory=list)
    texts: list[TextItem] = field(default_factory=list)
    checks: list[CheckItem] = field(default_factory=list)
    verdict: Verdict | None = None
    processed: np.ndarray | None = None
    inference_ms: float = 0.0
    total_ms: float = 0.0
    device: str = "cpu"
    counts: dict[str, Any] = field(default_factory=dict)
    overlay: list[dict[str, Any]] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
