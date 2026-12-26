"""尺寸测量。所有函数都通过 Ruler 输出，单位由标定状态决定。"""

from __future__ import annotations

import math

import cv2
import numpy as np

from ..core.imgio import to_gray
from ..core.types import Measurement
from . import ops
from .calibration import Calibration

Point = tuple[float, float]


class Ruler:
    """像素到长度的换算器。标定无效时一律返回 px。"""

    def __init__(self, calib: Calibration | None, shape: tuple[int, ...]):
        self.calib = calib if calib is not None and calib.usable_for(shape) else None

    @property
    def unit(self) -> str:
        return "mm" if self.calib else "px"

    def map(self, points) -> np.ndarray:
        pts = np.asarray(points, np.float64).reshape(-1, 2)
        return self.calib.to_mm(pts) if self.calib else pts

    def distance(self, a: Point, b: Point, name: str = "距离") -> Measurement:
        p = self.map([a, b])
        return Measurement(name, float(np.linalg.norm(p[1] - p[0])), self.unit, [a, b], "line")

    def angle(self, a: Point, vertex: Point, b: Point, name: str = "角度") -> Measurement:
        p = self.map([a, vertex, b])
        v1, v2 = p[0] - p[1], p[2] - p[1]
        cross, dot = v1[0] * v2[1] - v1[1] * v2[0], float(v1 @ v2)
        return Measurement(name, abs(math.degrees(math.atan2(cross, dot))), "°", [a, vertex, b], "angle")

    def polygon(self, points: list[Point], name: str = "区域") -> list[Measurement]:
        p = self.map(points)
        x, y = p[:, 0], p[:, 1]
        area = abs(float(x @ np.roll(y, -1) - y @ np.roll(x, -1))) / 2
        perimeter = float(np.linalg.norm(p - np.roll(p, -1, axis=0), axis=1).sum())
        return [Measurement(f"{name}面积", area, self.unit + "²", list(points), "polygon"),
                Measurement(f"{name}周长", perimeter, self.unit, [], "none")]

    def circle3(self, a: Point, b: Point, c: Point, name: str = "直径") -> Measurement | None:
        """三点定圆；三点共线时返回 None。"""
        fit = _circle_from_3(self.map([a, b, c]))
        draw = _circle_from_3(np.array([a, b, c], np.float64))
        if fit is None or draw is None:
            return None
        (cx, cy), r = draw
        return Measurement(name, fit[1] * 2, self.unit, [(cx, cy), (cx + r, cy)], "circle")


def _circle_from_3(p: np.ndarray) -> tuple[Point, float] | None:
    a = np.array([[p[1, 0] - p[0, 0], p[1, 1] - p[0, 1]], [p[2, 0] - p[0, 0], p[2, 1] - p[0, 1]]])
    if abs(np.linalg.det(a)) < 1e-6:
        return None
    b = np.array([(p[1] @ p[1] - p[0] @ p[0]) / 2, (p[2] @ p[2] - p[0] @ p[0]) / 2])
    center = np.linalg.solve(a, b)
    return (float(center[0]), float(center[1])), float(np.linalg.norm(p[0] - center))


def fit_circle(points: np.ndarray) -> tuple[Point, float]:
    """最小二乘圆拟合（Kåsa 法）。"""
    x, y = points[:, 0], points[:, 1]
    a = np.column_stack([2 * x, 2 * y, np.ones(len(x))])
    (cx, cy, k), *_ = np.linalg.lstsq(a, x * x + y * y, rcond=None)
    return (float(cx), float(cy)), math.sqrt(max(0.0, k + cx * cx + cy * cy))


def _profile(gray: np.ndarray, p1: Point, p2: Point, width: int, step: float = 0.25) -> tuple[np.ndarray, float]:
    """沿 p1→p2 采样灰度，横向取 width 像素平均以抑制噪声。"""
    length = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
    n = max(8, int(length / step))
    t = np.linspace(0, 1, n, dtype=np.float32)
    dx, dy = (p2[0] - p1[0]) / length, (p2[1] - p1[1]) / length
    offsets = np.arange(width, dtype=np.float32) - (width - 1) / 2
    xs = p1[0] + (p2[0] - p1[0]) * t[None] - dy * offsets[:, None]
    ys = p1[1] + (p2[1] - p1[1]) * t[None] + dx * offsets[:, None]
    samples = cv2.remap(gray, xs.astype(np.float32), ys.astype(np.float32), cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
    return samples.astype(np.float32).mean(axis=0), length


def caliper(gray: np.ndarray, p1: Point, p2: Point, width: int = 9, min_contrast: float = 12.0
            ) -> tuple[Point, Point] | None:
    """卡尺：在测量线上找最外侧的两条边缘，亚像素定位。找不到两条边时返回 None。"""
    profile, length = _profile(gray, p1, p2, width)
    grad = np.abs(np.gradient(cv2.GaussianBlur(profile.reshape(1, -1), (0, 0), 3).ravel()))
    # 灰度台阶经 σ=3 采样点的高斯平滑后，梯度峰值 = 对比度 / (σ·√2π)
    limit = min_contrast / (3 * math.sqrt(2 * math.pi))
    peaks = [i for i in range(1, len(grad) - 1) if grad[i] >= limit and grad[i] >= grad[i - 1] and grad[i] > grad[i + 1]]
    if len(peaks) < 2:
        return None

    def refine(i: int) -> float:
        a, b, c = grad[i - 1], grad[i], grad[i + 1]
        d = a - 2 * b + c
        return (i + (0.5 * (a - c) / d if d else 0.0)) / (len(grad) - 1)

    def at(t: float) -> Point:
        return p1[0] + (p2[0] - p1[0]) * t, p1[1] + (p2[1] - p1[1]) * t

    first, last = refine(peaks[0]), refine(peaks[-1])
    return (at(first), at(last)) if (last - first) * length >= 2 else None


def _pixel_edge_rect(contour: np.ndarray) -> np.ndarray:
    """最小外接矩形的四角。

    轮廓经过边界像素中心，比真实边界内缩半个像素，因此长宽各补 1 像素。
    """
    center, (w, h), angle = cv2.minAreaRect(contour)
    return cv2.boxPoints((center, (w + 1, h + 1), angle))


def product_mask(image: np.ndarray, method: str = "otsu", value: int = 128, invert: bool = False,
                 min_area: int = 500) -> np.ndarray | None:
    """分割产品前景，保留最大连通域（内部孔洞保留）。没有足够大的目标时返回 None。"""
    binary = ops.threshold(cv2.GaussianBlur(to_gray(image), (5, 5), 0), method, value, invert)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n < 2:
        return None
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[best, cv2.CC_STAT_AREA] < min_area:
        return None
    return np.where(labels == best, 255, 0).astype(np.uint8)


def measure_object(mask: np.ndarray, ruler: Ruler, circularity: float = 0.88, min_hole_area: int = 80,
                   prefix: str = "") -> list[Measurement]:
    """自动测量一个目标：长、宽、面积、周长、圆孔直径；圆形目标给出外径。"""
    found, tree = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    outer = [i for i in range(len(found)) if tree[0][i][3] < 0]
    if not outer:
        return []
    main = max(outer, key=lambda i: cv2.contourArea(found[i]))
    contour = found[main]
    corners = [(float(x), float(y)) for x, y in _pixel_edge_rect(contour)]
    side_a, side_b = ruler.distance(corners[0], corners[1]), ruler.distance(corners[1], corners[2])
    length, width = sorted((side_a, side_b), key=lambda m: -m.value)
    length.name, width.name = prefix + "长度", prefix + "宽度"
    out = [length, width]

    filled = np.zeros_like(mask)
    cv2.drawContours(filled, found, main, 255, -1)
    outer_pixels, solid_pixels = cv2.countNonZero(filled), cv2.countNonZero(mask)
    moments = cv2.moments(filled, True)
    center = (moments["m10"] / moments["m00"], moments["m01"] / moments["m00"])
    scale = ruler.calib.local_scale(center) if ruler.calib else 1.0
    out.append(Measurement(prefix + "面积", solid_pixels * scale * scale, ruler.unit + "²", [], "none"))
    perimeter = ruler.polygon([(float(p[0][0]), float(p[0][1])) for p in cv2.approxPolyDP(contour, 0.8, True)])[1]
    perimeter.name = prefix + "周长"
    out.append(perimeter)

    peri = cv2.arcLength(contour, True)
    if peri and 4 * math.pi * cv2.contourArea(contour) / peri**2 >= circularity:
        diameter = _circle_measure(contour, outer_pixels, ruler, prefix + "外径")
        out.append(diameter)

    holes = []
    for i in range(len(found)):
        if tree[0][i][3] != main:
            continue
        hole = np.zeros_like(mask)
        cv2.drawContours(hole, found, i, 255, -1)
        hole = cv2.bitwise_and(hole, cv2.bitwise_not(mask))
        pixels = cv2.countNonZero(hole)
        if pixels < min_hole_area:
            continue
        inner, _ = cv2.findContours(hole, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        shape = max(inner, key=cv2.contourArea)
        peri = cv2.arcLength(shape, True)
        if peri and 4 * math.pi * cv2.contourArea(shape) / peri**2 >= circularity * 0.95:
            holes.append(_circle_measure(shape, pixels, ruler, ""))
    # 从上到下、从左到右编号，保证同一位置的孔每次名称一致
    holes.sort(key=lambda m: (round(m.points[0][1] / 40), m.points[0][0]))
    for i, hole_m in enumerate(holes, 1):
        hole_m.name = f"{prefix}孔{i}直径"
    return out + holes


def _circle_measure(contour: np.ndarray, pixels: int, ruler: Ruler, name: str) -> Measurement:
    """用像素面积反算等效直径，对边缘锯齿不敏感。"""
    (cx, cy), _ = fit_circle(contour.reshape(-1, 2).astype(np.float64))
    r = math.sqrt(pixels / math.pi)
    if ruler.calib and ruler.calib.homography is not None:
        t = np.linspace(0, 2 * math.pi, 64, endpoint=False)
        rim = np.column_stack([cx + r * np.cos(t), cy + r * np.sin(t)])
        diameter = fit_circle(ruler.map(rim))[1] * 2
    else:
        diameter = 2 * r * (ruler.calib.mm_per_px if ruler.calib else 1.0)  # type: ignore[operator]
    return Measurement(name, diameter, ruler.unit, [(cx, cy), (cx + r, cy)], "circle")


def apply_tolerance(items: list[Measurement], tolerances: dict[str, dict]) -> list[Measurement]:
    """按名称套用公差。公差单位与测量单位不一致时不套用，避免用像素去比毫米。"""
    for item in items:
        tol = tolerances.get(item.name)
        if not tol or tol.get("unit", item.unit) != item.unit:
            continue
        nominal = float(tol["nominal"])
        item.lower, item.upper = nominal - abs(float(tol["minus"])), nominal + abs(float(tol["plus"]))
    return items


def run_items(image: np.ndarray, items: list[dict], ruler: Ruler) -> tuple[list[Measurement], list[str]]:
    """执行用户保存的测量项（手动点位或卡尺）。返回测量结果与失败说明。"""
    gray = to_gray(image)
    out: list[Measurement] = []
    failed: list[str] = []
    for item in items:
        pts = [(float(x), float(y)) for x, y in item["points"]]
        name, kind = item["name"], item["type"]
        if kind == "distance":
            out.append(ruler.distance(pts[0], pts[1], name))
        elif kind == "caliper":
            edge = caliper(gray, pts[0], pts[1], int(item.get("width", 9)))
            if edge is None:
                failed.append(f"{name}：测量线上没有找到两条清晰边缘")
            else:
                out.append(ruler.distance(*edge, name))
        elif kind == "angle":
            out.append(ruler.angle(pts[0], pts[1], pts[2], name))
        elif kind == "circle":
            circle = ruler.circle3(pts[0], pts[1], pts[2], name)
            if circle is None:
                failed.append(f"{name}：三点共线，无法确定圆")
            else:
                out.append(circle)
        elif kind == "polygon":
            out.extend(ruler.polygon(pts, name))
    return out, failed
