"""多目标追踪（ByteTrack）与计数。"""

from __future__ import annotations

import math
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field

import numpy as np

from ..core.types import Detection


class _Boxes:
    """BYTETracker 所需的最小检测结果接口，使传统算法的检测结果也能追踪。"""

    def __init__(self, xywh: np.ndarray, conf: np.ndarray, cls: np.ndarray):
        self.xywh, self.conf, self.cls = xywh, conf, cls

    def __getitem__(self, idx) -> _Boxes:
        return _Boxes(self.xywh[idx], self.conf[idx], self.cls[idx])

    def __len__(self) -> int:
        return len(self.conf)

    @property
    def xyxy(self) -> np.ndarray:
        half = self.xywh[:, 2:4] / 2
        return np.hstack([self.xywh[:, :2] - half, self.xywh[:, :2] + half])


@dataclass
class Track:
    track_id: int
    points: deque = field(default_factory=lambda: deque(maxlen=60))  # (x, y)
    times: deque = field(default_factory=lambda: deque(maxlen=60))
    votes: Counter = field(default_factory=Counter)
    last_seen: int = 0
    flags: Counter = field(default_factory=Counter)

    @property
    def label(self) -> str:
        return self.votes.most_common(1)[0][0] if self.votes else ""

    def speed(self, window_s: float = 0.5) -> float | None:
        """最近一段时间的平均速度（像素/秒），数据不足时返回 None。"""
        if len(self.points) < 3:
            return None
        end = self.times[-1]
        start = next((i for i, t in enumerate(self.times) if end - t <= window_s), 0)
        dt = end - self.times[start]
        if dt < 0.05:
            return None
        (x0, y0), (x1, y1) = self.points[start], self.points[-1]
        return math.hypot(x1 - x0, y1 - y0) / dt


def preload() -> None:
    """提前加载追踪库（会连带加载 PyTorch），在后台线程中调用。"""
    import ultralytics.trackers.byte_tracker  # noqa: F401


class ObjectTracker:
    def __init__(self, high: float = 0.25, low: float = 0.1, buffer: int = 30, match: float = 0.8):
        self.args = (high, low, buffer, match)
        self.reset()

    def reset(self) -> None:
        self._impl = None  # 首次更新时再创建，避免启动时加载 PyTorch
        self.tracks: dict[int, Track] = {}
        self.frame = 0

    def _create(self):
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.utils import IterableSimpleNamespace

        high, low, buffer, match = self.args
        return BYTETracker(IterableSimpleNamespace(
            tracker_type="bytetrack", track_high_thresh=high, track_low_thresh=low, new_track_thresh=high,
            track_buffer=buffer, match_thresh=match, fuse_score=True))

    def update(self, detections: list[Detection], timestamp: float) -> list[Detection]:
        """给检测结果写入 track_id，返回已确认追踪的目标。"""
        if self._impl is None:
            self._impl = self._create()
        self.frame += 1
        n = len(detections)
        xyxy = np.array([d.box for d in detections], np.float32).reshape(n, 4)
        xywh = np.hstack([(xyxy[:, :2] + xyxy[:, 2:]) / 2, xyxy[:, 2:] - xyxy[:, :2]])
        boxes = _Boxes(xywh, np.array([d.score for d in detections], np.float32),
                       np.array([d.class_id for d in detections], np.float32))
        out = []
        for row in self._impl.update(boxes):
            det = detections[int(row[7])]
            det.track_id = int(row[4])
            track = self.tracks.setdefault(det.track_id, Track(det.track_id))
            track.points.append(det.center)
            track.times.append(timestamp)
            track.votes[det.label] += 1
            track.last_seen = self.frame
            if det.extra.get("bad") is not None:
                track.flags["bad" if det.extra["bad"] else "good"] += 1
            out.append(det)
        limit = self.args[2] * 3
        self.tracks = {k: t for k, t in self.tracks.items() if self.frame - t.last_seen <= limit}
        return out


@dataclass
class CountLine:
    name: str
    p1: tuple[float, float]
    p2: tuple[float, float]


@dataclass
class CountZone:
    name: str
    points: list[tuple[float, float]]


def _side(line: CountLine, p: tuple[float, float]) -> float:
    """点到直线的有符号距离（像素）。沿 p1→p2 方向看，右侧为正（图像坐标系 y 向下）。"""
    (x1, y1), (x2, y2) = line.p1, line.p2
    length = math.hypot(x2 - x1, y2 - y1) or 1.0
    return ((x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1)) / length


def _crosses(line: CountLine, a: tuple[float, float], b: tuple[float, float]) -> bool:
    """线段 ab 是否穿过计数线段（只看端点范围，左右穿越由调用方判断）。"""
    da, db = _side(line, a), _side(line, b)
    if da == db:
        return False
    t = da / (da - db)
    x, y = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
    (x1, y1), (x2, y2) = line.p1, line.p2
    along = ((x - x1) * (x2 - x1) + (y - y1) * (y2 - y1)) / (((x2 - x1) ** 2 + (y2 - y1) ** 2) or 1.0)
    return 0.0 <= along <= 1.0


def _inside(points: list[tuple[float, float]], p: tuple[float, float]) -> bool:
    inside = False
    j = len(points) - 1
    for i in range(len(points)):
        (xi, yi), (xj, yj) = points[i], points[j]
        if (yi > p[1]) != (yj > p[1]) and p[0] < (xj - xi) * (p[1] - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


class Counter2D:
    """计数线与计数区域。

    重复计数抑制：目标必须越过计数线两侧 margin 像素才算穿越，来回抖动不会触发；
    同一编号在同一条线的同一方向只计一次。
    """

    def __init__(self, lines: list[CountLine] | None = None, zones: list[CountZone] | None = None, margin: float = 6.0):
        self.lines, self.zones, self.margin = lines or [], zones or [], margin
        self.reset()

    def reset(self) -> None:
        self.forward: dict[str, Counter] = defaultdict(Counter)
        self.backward: dict[str, Counter] = defaultdict(Counter)
        self.zone_total: dict[str, Counter] = defaultdict(Counter)
        self.zone_now: dict[str, int] = {}
        self._sides: dict[tuple[str, int], tuple[int, tuple[float, float]]] = {}
        self._done: set[tuple[str, int, int]] = set()
        self._zone_seen: dict[tuple[str, int], int] = {}

    def update(self, detections: list[Detection], tracks: dict[int, Track], timestamp: float) -> list[dict]:
        """返回本帧新产生的计数事件。"""
        events: list[dict] = []
        for det in detections:
            if det.track_id is None:
                continue
            label = tracks[det.track_id].label if det.track_id in tracks else det.label
            for line in self.lines:
                distance = _side(line, det.center)
                if abs(distance) < self.margin:
                    continue
                side = 1 if distance > 0 else -1
                key = (line.name, det.track_id)
                previous = self._sides.get(key)
                self._sides[key] = (side, det.center)
                if previous is None or previous[0] == side or not _crosses(line, previous[1], det.center):
                    continue
                if (line.name, det.track_id, side) in self._done:
                    continue
                self._done.add((line.name, det.track_id, side))
                (self.forward if side > 0 else self.backward)[line.name][label] += 1
                events.append({"type": "line", "name": line.name, "direction": "正向" if side > 0 else "反向",
                               "track_id": det.track_id, "label": label, "time": timestamp})
        self.zone_now = {}
        for zone in self.zones:
            now = 0
            for det in detections:
                if det.track_id is None or not _inside(zone.points, det.center):
                    continue
                now += 1
                key = (zone.name, det.track_id)
                self._zone_seen[key] = self._zone_seen.get(key, 0) + 1
                if self._zone_seen[key] == 2:  # 连续停留两帧才计入，滤除误检
                    label = tracks[det.track_id].label if det.track_id in tracks else det.label
                    self.zone_total[zone.name][label] += 1
                    events.append({"type": "zone", "name": zone.name, "direction": "进入",
                                   "track_id": det.track_id, "label": label, "time": timestamp})
            self.zone_now[zone.name] = now
        return events

    def summary(self) -> dict:
        return {
            "lines": {ln.name: {"forward": sum(self.forward[ln.name].values()),
                                "backward": sum(self.backward[ln.name].values()),
                                "by_class": dict(self.forward[ln.name] + self.backward[ln.name])}
                      for ln in self.lines},
            "zones": {z.name: {"now": self.zone_now.get(z.name, 0), "total": sum(self.zone_total[z.name].values()),
                               "by_class": dict(self.zone_total[z.name])} for z in self.zones},
        }
