"""相机标定与像素—毫米换算。

原则：没有有效标定时，任何函数都不会返回毫米值。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import cv2
import numpy as np

from ..core.imgio import to_gray

LIMITS_TEXT = """单目平面测量的适用条件与误差来源

适用条件
· 被测特征必须位于标定时的同一平面上。
· 标定后相机位置、焦距、对焦、分辨率均不得改变，否则必须重新标定。
· “参考物标定”只适用于相机光轴垂直于被测平面的情况；相机倾斜时请使用“棋盘格平面标定”或“四点透视标定”。

误差来源
· 高度差：工件比标定平面高出 h、相机距平面 H 时，尺寸约偏大 h/(H−h)。例如 H=500 mm、h=5 mm 约偏大 1%。
· 镜头畸变：广角镜头边缘可达数个百分点，应先做镜头标定。
· 边缘定位：一般为 0.1～1 像素，乘以“毫米/像素”即为该项误差。
· 光照与打光角度：反光、阴影会移动边缘位置。
· 参考物自身的尺寸误差会按比例传递到所有结果。

本软件不能替代经计量检定的量具。用于质量判定前，请用已知尺寸的标准件验证误差。"""


class CalibrationError(RuntimeError):
    pass


@dataclass
class Calibration:
    """标定数据。镜头标定（畸变）与平面标定（毫米换算）相互独立。"""

    image_size: tuple[int, int] = (0, 0)
    camera_matrix: list[list[float]] | None = None
    dist_coeffs: list[float] | None = None
    rms: float = 0.0
    method: str = ""  # scale / checkerboard / four_points
    mm_per_px: float | None = None
    homography: list[list[float]] | None = None  # 像素 → 毫米
    created: str = ""
    note: str = ""
    _maps: tuple | None = field(default=None, repr=False, compare=False)

    # —— 状态 ——
    @property
    def has_lens(self) -> bool:
        return self.camera_matrix is not None and self.dist_coeffs is not None

    @property
    def has_scale(self) -> bool:
        return self.mm_per_px is not None or self.homography is not None

    def usable_for(self, shape: tuple[int, ...]) -> bool:
        """图像分辨率必须与标定时一致，毫米换算才有效。"""
        return self.has_scale and tuple(self.image_size) == (shape[1], shape[0])

    # —— 换算 ——
    def to_mm(self, points: np.ndarray | list) -> np.ndarray:
        pts = np.asarray(points, np.float64).reshape(-1, 2)
        if self.homography is not None:
            return cv2.perspectiveTransform(pts[None], np.array(self.homography))[0]
        if self.mm_per_px is not None:
            return pts * self.mm_per_px
        raise CalibrationError("尚未完成平面标定，无法输出毫米值")

    def local_scale(self, point: tuple[float, float]) -> float:
        """某点附近的毫米/像素。"""
        x, y = point
        p = self.to_mm([(x - 0.5, y), (x + 0.5, y), (x, y - 0.5), (x, y + 0.5)])
        return float((np.linalg.norm(p[1] - p[0]) + np.linalg.norm(p[3] - p[2])) / 2)

    def undistort(self, image: np.ndarray) -> np.ndarray:
        if not self.has_lens or tuple(self.image_size) != (image.shape[1], image.shape[0]):
            return image
        if self._maps is None:
            k = np.array(self.camera_matrix)
            self._maps = cv2.initUndistortRectifyMap(
                k, np.array(self.dist_coeffs), None, k, tuple(self.image_size), cv2.CV_16SC2)
        return cv2.remap(image, self._maps[0], self._maps[1], cv2.INTER_LINEAR)

    # —— 序列化 ——
    def to_dict(self) -> dict:
        keys = ("image_size", "camera_matrix", "dist_coeffs", "rms", "method", "mm_per_px", "homography",
                "created", "note")
        return {k: getattr(self, k) for k in keys}

    @classmethod
    def from_dict(cls, data: dict | None) -> Calibration:
        data = dict(data or {})
        data["image_size"] = tuple(data.get("image_size", (0, 0)))
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__ and not k.startswith("_")})

    def describe(self) -> str:
        parts = [f"镜头标定：已完成（重投影误差 {self.rms:.3f} px）" if self.has_lens else "镜头标定：未完成"]
        if self.mm_per_px is not None:
            parts.append(f"平面标定：参考物比例 {self.mm_per_px:.5f} mm/px")
        elif self.homography is not None:
            name = "棋盘格平面" if self.method == "checkerboard" else "四点透视"
            parts.append(f"平面标定：{name}")
        else:
            parts.append("平面标定：未完成，测量结果仅以像素显示")
        if self.has_scale:
            parts.append(f"标定分辨率 {self.image_size[0]}×{self.image_size[1]}，{self.created}")
        return "\n".join(parts)


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def find_corners(image: np.ndarray, cols: int, rows: int) -> np.ndarray | None:
    """查找棋盘格内角点。cols、rows 是内角点数量，不是方格数量。"""
    gray = to_gray(image)
    ok, corners = cv2.findChessboardCornersSB(gray, (cols, rows), flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
    if ok:
        return corners.reshape(-1, 2).astype(np.float32)
    ok, corners = cv2.findChessboardCorners(gray, (cols, rows))
    if not ok:
        return None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-3)
    return cv2.cornerSubPix(gray, corners, (7, 7), (-1, -1), criteria).reshape(-1, 2)


def board_points(cols: int, rows: int, square_mm: float) -> np.ndarray:
    grid = np.zeros((cols * rows, 3), np.float32)
    grid[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_mm
    return grid


def calibrate_lens(images: list[np.ndarray], cols: int, rows: int, square_mm: float
                   ) -> tuple[Calibration, list[float | None]]:
    """镜头标定。返回标定结果与每张图的重投影误差（未找到角点为 None）。"""
    if not images:
        raise CalibrationError("没有标定图片")
    size = (images[0].shape[1], images[0].shape[0])
    if any((im.shape[1], im.shape[0]) != size for im in images):
        raise CalibrationError("标定图片的分辨率不一致")
    corners = [find_corners(im, cols, rows) for im in images]
    used = [c for c in corners if c is not None]
    if len(used) < 5:
        raise CalibrationError(f"仅 {len(used)} 张图片找到完整棋盘格，至少需要 5 张（建议 10～20 张不同角度）")
    obj = board_points(cols, rows, square_mm)
    rms, k, dist, rvecs, tvecs = cv2.calibrateCamera([obj] * len(used), used, size, None, None)
    errors: list[float | None] = []
    it = iter(zip(used, rvecs, tvecs, strict=True))
    for c in corners:
        if c is None:
            errors.append(None)
            continue
        pts, rvec, tvec = next(it)
        proj, _ = cv2.projectPoints(obj, rvec, tvec, k, dist)
        errors.append(float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - pts) ** 2, axis=1)))))
    return Calibration(size, k.tolist(), dist.ravel().tolist(), float(rms), created=_now()), errors


def calibrate_plane(calib: Calibration, image: np.ndarray, cols: int, rows: int, square_mm: float) -> float:
    """用平放在测量平面上的棋盘格建立像素到毫米的映射。image 为去畸变后的图像。返回毫米残差 RMS。"""
    corners = find_corners(image, cols, rows)
    if corners is None:
        raise CalibrationError("未找到完整棋盘格，请检查内角点数量、光照和遮挡")
    target = board_points(cols, rows, square_mm)[:, :2]
    h, _ = cv2.findHomography(corners, target)
    if h is None:
        raise CalibrationError("平面映射计算失败")
    _set_plane(calib, image, h, "checkerboard")
    residual = calib.to_mm(corners) - target
    return float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))


def calibrate_four_points(calib: Calibration, image: np.ndarray, points: list[tuple[float, float]],
                          width_mm: float, height_mm: float) -> None:
    """用平面上一个已知长宽的矩形做透视标定。points 依次为左上、右上、右下、左下。"""
    if len(points) != 4 or width_mm <= 0 or height_mm <= 0:
        raise CalibrationError("需要 4 个角点以及大于 0 的实际长宽")
    src = np.array(points, np.float32)
    if abs(cv2.contourArea(src)) < 100:
        raise CalibrationError("四个点围成的面积过小，请重新选择")
    dst = np.array([(0, 0), (width_mm, 0), (width_mm, height_mm), (0, height_mm)], np.float32)
    _set_plane(calib, image, cv2.getPerspectiveTransform(src, dst), "four_points")


def calibrate_scale(calib: Calibration, image: np.ndarray, p1: tuple[float, float], p2: tuple[float, float],
                    length_mm: float) -> float:
    """参考物标定：两点间像素距离对应已知长度。返回毫米/像素。"""
    pixels = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
    if length_mm <= 0:
        raise CalibrationError("参考长度必须大于 0")
    if pixels < 10:
        raise CalibrationError("两点距离过近（小于 10 像素），标定误差会很大，请重新选择")
    calib.image_size = (image.shape[1], image.shape[0])
    calib.mm_per_px, calib.homography = length_mm / pixels, None
    calib.method, calib.created = "scale", _now()
    return calib.mm_per_px


def _set_plane(calib: Calibration, image: np.ndarray, h: np.ndarray, method: str) -> None:
    calib.image_size = (image.shape[1], image.shape[0])
    calib.homography, calib.mm_per_px = h.tolist(), None
    calib.method, calib.created = method, _now()


def rectify(image: np.ndarray, points: list[tuple[float, float]], width: int, height: int) -> np.ndarray:
    """透视变换：把四边形区域拉正为 width×height 的图像。"""
    dst = np.array([(0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)], np.float32)
    return cv2.warpPerspective(image, cv2.getPerspectiveTransform(np.array(points, np.float32), dst), (width, height))
