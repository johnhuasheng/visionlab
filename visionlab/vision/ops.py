"""传统机器视觉基础算法。全部为无状态函数，供检测方案与流程节点共用。"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from ..core.imgio import to_bgr, to_gray
from ..core.types import Detection


def odd(value: int) -> int:
    value = max(1, int(value))
    return value if value % 2 else value + 1


def gaussian(image: np.ndarray, ksize: int = 5, sigma: float = 0.0) -> np.ndarray:
    k = odd(ksize)
    return cv2.GaussianBlur(image, (k, k), sigma)


def enhance(image: np.ndarray, method: str = "clahe", clip: float = 2.0, gamma: float = 1.0,
            alpha: float = 1.0, beta: float = 0.0) -> np.ndarray:
    """图像增强：clahe / equalize / gamma / linear / sharpen。"""
    if method == "gamma":
        table = (np.linspace(0, 1, 256) ** (1.0 / max(gamma, 0.01)) * 255).astype(np.uint8)
        return cv2.LUT(image, table)
    if method == "linear":
        return cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
    if method == "sharpen":
        return cv2.addWeighted(image, 1.6, cv2.GaussianBlur(image, (0, 0), 2), -0.6, 0)

    def apply(channel: np.ndarray) -> np.ndarray:
        if method == "equalize":
            return cv2.equalizeHist(channel)
        return cv2.createCLAHE(clip, (8, 8)).apply(channel)

    if image.ndim == 2:
        return apply(image)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lab[..., 0] = apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def threshold(image: np.ndarray, method: str = "otsu", value: int = 128, invert: bool = False,
              block: int = 31, c: float = 5.0) -> np.ndarray:
    gray = to_gray(image)
    kind = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    if method == "adaptive":
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, kind, max(3, odd(block)), c)
    if method == "otsu":
        return cv2.threshold(gray, 0, 255, kind | cv2.THRESH_OTSU)[1]
    return cv2.threshold(gray, value, 255, kind)[1]


def edges(image: np.ndarray, method: str = "canny", low: int = 50, high: int = 150) -> np.ndarray:
    gray = to_gray(image)
    if method == "canny":
        return cv2.Canny(gray, low, high)
    if method == "sobel":
        gx, gy = cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)
        return np.clip(cv2.magnitude(gx, gy), 0, 255).astype(np.uint8)
    return cv2.convertScaleAbs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))


MORPH = {"erode": cv2.MORPH_ERODE, "dilate": cv2.MORPH_DILATE, "open": cv2.MORPH_OPEN, "close": cv2.MORPH_CLOSE,
         "gradient": cv2.MORPH_GRADIENT, "tophat": cv2.MORPH_TOPHAT, "blackhat": cv2.MORPH_BLACKHAT}


def morphology(image: np.ndarray, op: str = "open", ksize: int = 3, iterations: int = 1) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(ksize), odd(ksize)))
    return cv2.morphologyEx(image, MORPH[op], kernel, iterations=iterations)


@dataclass
class Component:
    box: tuple[int, int, int, int]  # x, y, w, h
    area: int
    center: tuple[float, float]


def components(mask: np.ndarray, min_area: int = 1, max_area: int = 0) -> list[Component]:
    """连通域分析，按面积从大到小返回。max_area 为 0 表示不限。"""
    _n, _labels, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = [Component(tuple(int(v) for v in s[:4]), int(s[4]), (float(c[0]), float(c[1])))  # type: ignore[arg-type]
           for s, c in zip(stats[1:], centers[1:], strict=True)
           if s[4] >= min_area and (not max_area or s[4] <= max_area)]
    return sorted(out, key=lambda c: -c.area)


def contours(mask: np.ndarray, min_area: float = 1, max_area: float = 0, holes: bool = False) -> list[np.ndarray]:
    mode = cv2.RETR_CCOMP if holes else cv2.RETR_EXTERNAL
    found, _ = cv2.findContours(to_gray(mask), mode, cv2.CHAIN_APPROX_NONE)
    keep = [c for c in found if cv2.contourArea(c) >= min_area and (not max_area or cv2.contourArea(c) <= max_area)]
    return sorted(keep, key=cv2.contourArea, reverse=True)


@dataclass
class Match:
    box: tuple[int, int, int, int]  # x, y, w, h
    score: float


def match_template(image: np.ndarray, template: np.ndarray, min_score: float = 0.8, max_count: int = 10) -> list[Match]:
    """归一化互相关模板匹配，带非极大值抑制。"""
    gray, tpl = to_gray(image), to_gray(template)
    th, tw = tpl.shape
    if th > gray.shape[0] or tw > gray.shape[1]:
        return []
    if float(tpl.std()) < 1.0:
        raise ValueError("模板区域几乎没有纹理，无法用于匹配，请重新框选")
    score = cv2.matchTemplate(gray, tpl, cv2.TM_CCOEFF_NORMED)
    score = np.nan_to_num(score, nan=-1.0, posinf=-1.0, neginf=-1.0)
    out: list[Match] = []
    while len(out) < max_count:
        _, best, _, (x, y) = cv2.minMaxLoc(score)
        if best < min_score:
            break
        out.append(Match((x, y, tw, th), float(best)))
        score[max(0, y - th // 2):y + th // 2 + 1, max(0, x - tw // 2):x + tw // 2 + 1] = -1.0
    return out


def mean_lab(image: np.ndarray, mask: np.ndarray | None = None) -> tuple[float, float, float]:
    """区域平均颜色，返回真实 CIE L*a*b* 值（L 0~100）。"""
    lab = cv2.cvtColor(to_bgr(image).astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    mean = cv2.mean(lab, mask)
    return float(mean[0]), float(mean[1]), float(mean[2])


def delta_e(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    """CIEDE2000 色差。"""
    l1, a1, b1 = a
    l2, a2, b2 = b
    c_bar = (math.hypot(a1, b1) + math.hypot(a2, b2)) / 2
    g = 0.5 * (1 - math.sqrt(c_bar**7 / (c_bar**7 + 25.0**7)))
    a1p, a2p = (1 + g) * a1, (1 + g) * a2
    c1, c2 = math.hypot(a1p, b1), math.hypot(a2p, b2)
    h1 = math.degrees(math.atan2(b1, a1p)) % 360 if c1 else 0.0
    h2 = math.degrees(math.atan2(b2, a2p)) % 360 if c2 else 0.0
    dh = 0.0
    if c1 * c2:
        dh = (h2 - h1 + 180) % 360 - 180
    dhp = 2 * math.sqrt(c1 * c2) * math.sin(math.radians(dh / 2))
    l_bar, cp_bar = (l1 + l2) / 2, (c1 + c2) / 2
    if c1 * c2 == 0:
        h_bar = h1 + h2
    elif abs(h1 - h2) <= 180:
        h_bar = (h1 + h2) / 2
    else:
        h_bar = (h1 + h2 + 360) / 2 if h1 + h2 < 360 else (h1 + h2 - 360) / 2
    t = (1 - 0.17 * math.cos(math.radians(h_bar - 30)) + 0.24 * math.cos(math.radians(2 * h_bar))
         + 0.32 * math.cos(math.radians(3 * h_bar + 6)) - 0.20 * math.cos(math.radians(4 * h_bar - 63)))
    sl = 1 + 0.015 * (l_bar - 50) ** 2 / math.sqrt(20 + (l_bar - 50) ** 2)
    sc, sh = 1 + 0.045 * cp_bar, 1 + 0.015 * cp_bar * t
    rc = 2 * math.sqrt(cp_bar**7 / (cp_bar**7 + 25.0**7))
    rt = -math.sin(math.radians(60 * math.exp(-(((h_bar - 275) / 25) ** 2)))) * rc
    x, y, z = (l2 - l1) / sl, (c2 - c1) / sc, dhp / sh
    return math.sqrt(max(0.0, x * x + y * y + z * z + rt * y * z))


@dataclass
class ColorClass:
    """HSV 颜色类别。H 0~179；h_low > h_high 表示跨越红色 0 点。"""

    name: str
    low: tuple[int, int, int]
    high: tuple[int, int, int]


def sample_hsv(region: np.ndarray) -> tuple[list[int], list[int]]:
    """由取色区域估计 HSV 范围，低饱和度与高亮端适当放宽以适应光照变化。"""
    hsv = cv2.cvtColor(to_bgr(region), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    # 色相是环形量：先转到以平均色相为中心的坐标再取分位数
    angle = hsv[:, 0].astype(float) * np.pi / 90
    center = np.degrees(np.arctan2(np.sin(angle).mean(), np.cos(angle).mean())) / 2 % 180
    offset = (hsv[:, 0] - center + 90) % 180 - 90
    lo, hi = np.percentile(offset, 5) - 6, np.percentile(offset, 95) + 6
    s_lo, v_lo = np.percentile(hsv[:, 1], 5) - 40, np.percentile(hsv[:, 2], 5) - 50
    return ([int((center + lo) % 180), int(max(0, s_lo)), int(max(0, v_lo))], [int((center + hi) % 180), 255, 255])


def color_mask(image: np.ndarray, cls: ColorClass) -> np.ndarray:
    hsv = cv2.cvtColor(to_bgr(image), cv2.COLOR_BGR2HSV)
    if cls.low[0] <= cls.high[0]:
        return cv2.inRange(hsv, cls.low, cls.high)
    upper = cv2.inRange(hsv, cls.low, (179, cls.high[1], cls.high[2]))
    return cv2.bitwise_or(upper, cv2.inRange(hsv, (0, cls.low[1], cls.low[2]), cls.high))


def detect_color_blobs(image: np.ndarray, classes: list[ColorClass], min_area: int = 500,
                       min_fill: float = 0.0, roi: tuple[int, int, int, int] | None = None) -> list[Detection]:
    """按颜色分割目标。

    min_fill > 0 时检查实心度：目标内部颜色缺失的比例过大（孔洞、污点）则 extra["bad"]=True。
    score 为目标颜色填充率，是几何量而非模型置信度。
    """
    ox = oy = 0
    if roi:
        ox, oy, w, h = roi
        image = image[oy:oy + h, ox:ox + w]
    out: list[Detection] = []
    for class_id, cls in enumerate(classes):
        mask = morphology(color_mask(image, cls), "open", 5)
        for contour in contours(mask, min_area):
            x, y, w, h = cv2.boundingRect(contour)
            hull = np.zeros((h, w), np.uint8)
            cv2.fillConvexPoly(hull, cv2.convexHull(contour) - (x, y), 255)
            fill = cv2.countNonZero(cv2.bitwise_and(mask[y:y + h, x:x + w], hull)) / max(1, cv2.countNonZero(hull))
            det = Detection((x + ox, y + oy, x + w + ox, y + h + oy), float(fill), class_id, cls.name)
            if min_fill > 0:
                det.extra["bad"] = bool(fill < min_fill)
            out.append(det)
    return out
