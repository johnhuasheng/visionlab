"""合成示例数据。

本模块生成的全部图像与视频都是程序绘制的演示素材，画面左上角带有“DEMO”字样，
文件夹内附说明文件。它们用于学习软件操作和自动化测试，不是真实工业检测数据。
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from ..core import paths
from ..core.imgio import imwrite

NOTICE = """示例数据说明
============
本文件夹中的图像、视频和标注均由程序合成（visionlab/demos/synthetic.py），
仅用于演示软件功能与自动化测试，不是真实工业检测数据。
用这些数据训练出的模型也只适用于演示，不能用于实际产品的质量判定。
"""

DEFECT_CLASSES = ["划痕", "裂纹", "污渍", "缺角"]
CONVEYOR_FPS = 30
CONVEYOR_SPEED = 6  # 像素/帧


def _noise(rng: np.random.Generator, image: np.ndarray, sigma: float) -> np.ndarray:
    noise = rng.normal(0, sigma, image.shape[:2]).astype(np.float32)
    return np.clip(image.astype(np.float32) + noise[..., None], 0, 255).astype(np.uint8)


def _demo_mark(image: np.ndarray) -> None:
    cv2.putText(image, "DEMO", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 120, 120), 1, cv2.LINE_AA)


# —— 金属支架零件：120 × 80 mm，四角安装孔 + 中心孔，5 px = 1 mm ——
PLATE_PX_PER_MM = 5.0
PLATE_MM = (120.0, 80.0)
HOLE_MM = 10.0
CENTER_HOLE_MM = 24.0
PLATE_ORIGIN = (140, 120)  # 图像 880 × 640 中左上角位置


def plate(rng: np.random.Generator, defect: str | None = None, shift: tuple[int, int] = (0, 0),
          color: tuple[int, int, int] = (176, 172, 168), width_mm: float = PLATE_MM[0],
          ) -> tuple[np.ndarray, list[tuple[int, tuple[int, int, int, int]]]]:
    """绘制零件，返回图像与缺陷框列表 [(类别序号, (x1, y1, x2, y2))]。"""
    s = PLATE_PX_PER_MM
    image = np.full((640, 880, 3), 38, np.uint8)
    x0, y0 = PLATE_ORIGIN[0] + shift[0], PLATE_ORIGIN[1] + shift[1]
    w, h = int(width_mm * s), int(PLATE_MM[1] * s)
    cv2.rectangle(image, (x0, y0), (x0 + w - 1, y0 + h - 1), color, -1)
    # 拉丝纹理
    streak = rng.normal(0, 3.0, (h, 1)).astype(np.float32)
    area = image[y0:y0 + h, x0:x0 + w].astype(np.float32) + streak[..., None]
    image[y0:y0 + h, x0:x0 + w] = np.clip(area, 0, 255).astype(np.uint8)
    margin = int(12 * s)
    holes = [(x0 + margin, y0 + margin), (x0 + w - margin, y0 + margin),
             (x0 + margin, y0 + h - margin), (x0 + w - margin, y0 + h - margin)]
    if defect == "缺件":
        holes = holes[:-1]
    for cx, cy in holes:
        cv2.circle(image, (cx, cy), int(HOLE_MM * s / 2), (38, 38, 38), -1, cv2.LINE_AA)
    cv2.circle(image, (x0 + w // 2, y0 + h // 2), int(CENTER_HOLE_MM * s / 2), (38, 38, 38), -1, cv2.LINE_AA)

    boxes: list[tuple[int, tuple[int, int, int, int]]] = []

    def spot() -> tuple[int, int]:
        """在避开孔的区域取点。"""
        while True:
            px = int(rng.integers(x0 + 60, x0 + w - 60))
            py = int(rng.integers(y0 + 50, y0 + h - 50))
            if all(math.hypot(px - cx, py - cy) > 75 for cx, cy in holes) and \
                    math.hypot(px - x0 - w / 2, py - y0 - h / 2) > 110:
                return px, py

    if defect == "划痕":
        px, py = spot()
        angle, length = rng.uniform(0, math.pi), rng.uniform(50, 95)
        dx, dy = math.cos(angle) * length / 2, math.sin(angle) * length / 2
        p1, p2 = (int(px - dx), int(py - dy)), (int(px + dx), int(py + dy))
        cv2.line(image, p1, p2, (240, 240, 238), int(rng.integers(2, 4)), cv2.LINE_AA)
        pts = np.array([p1, p2])
        boxes.append((0, (*(pts.min(0) - 4), *(pts.max(0) + 4))))
    elif defect == "裂纹":
        px, py = spot()
        angle = rng.uniform(0, math.pi)
        pts = [(px, py)]
        for _ in range(int(rng.integers(6, 10))):
            angle += rng.uniform(-0.7, 0.7)
            step = rng.uniform(8, 13)
            pts.append((int(pts[-1][0] + math.cos(angle) * step), int(pts[-1][1] + math.sin(angle) * step)))
        arr = np.array(pts, np.int32)
        cv2.polylines(image, [arr], False, (62, 60, 58), 2, cv2.LINE_AA)
        boxes.append((1, (*(arr.min(0) - 4), *(arr.max(0) + 4))))
    elif defect == "污渍":
        px, py = spot()
        layer = np.zeros(image.shape[:2], np.uint8)
        for _ in range(5):
            center = (px + int(rng.integers(-12, 13)), py + int(rng.integers(-12, 13)))
            axes = (int(rng.integers(8, 20)), int(rng.integers(8, 20)))
            cv2.ellipse(layer, center, axes, float(rng.uniform(0, 180)), 0, 360, 255, -1)
        ys, xs = np.nonzero(layer)
        alpha = (cv2.GaussianBlur(layer, (9, 9), 0).astype(np.float32) / 255 * 0.6)[..., None]
        stain = np.array([50, 78, 104], np.float32)
        image = (image * (1 - alpha) + stain * alpha).astype(np.uint8)
        boxes.append((2, (int(xs.min()) - 3, int(ys.min()) - 3, int(xs.max()) + 3, int(ys.max()) + 3)))
    elif defect == "缺角":
        size = int(rng.integers(34, 58))
        corner = int(rng.integers(0, 4))
        cx, sx = (x0, 1) if corner % 2 == 0 else (x0 + w - 1, -1)
        cy, sy = (y0, 1) if corner < 2 else (y0 + h - 1, -1)
        tri = np.array([(cx - sx * 2, cy - sy * 2), (cx + sx * size, cy - sy * 2), (cx - sx * 2, cy + sy * size)])
        cv2.fillPoly(image, [tri.astype(np.int32)], (38, 38, 38))
        boxes.append((3, (int(tri[:, 0].min()), int(tri[:, 1].min()), int(tri[:, 0].max()), int(tri[:, 1].max()))))
    image = _noise(rng, image, 2.0)
    _demo_mark(image)
    clean = [(c, tuple(int(v) for v in box)) for c, box in boxes]
    return image, clean  # type: ignore[return-value]


# —— 传送带 ——
WORKPIECES = {
    "圆片": (60, 170, 235),  # BGR：黄
    "方块": (200, 130, 50),  # 蓝
    "六角": (90, 175, 80),  # 绿
}


def _draw_piece(image: np.ndarray, kind: str, cx: float, cy: float, bad: bool) -> None:
    color = WORKPIECES[kind]
    center = (int(cx), int(cy))
    if kind == "圆片":
        cv2.circle(image, center, 38, color, -1, cv2.LINE_AA)
    elif kind == "方块":
        cv2.rectangle(image, (center[0] - 36, center[1] - 36), (center[0] + 36, center[1] + 36), color, -1)
    else:
        pts = [(center[0] + 40 * math.cos(math.pi / 3 * k), center[1] + 40 * math.sin(math.pi / 3 * k))
               for k in range(6)]
        cv2.fillPoly(image, [np.array(pts, np.int32)], color, cv2.LINE_AA)
    if bad:
        cv2.circle(image, (center[0] + 8, center[1] - 6), 13, (30, 30, 30), -1, cv2.LINE_AA)


def conveyor_plan(seed: int = 7, count: int = 24) -> list[dict]:
    """传送带上每个工件的真实信息，供测试核对计数。"""
    rng = np.random.default_rng(seed)
    kinds = list(WORKPIECES)
    plan, x = [], -80.0
    for i in range(count):
        plan.append({"id": i, "kind": kinds[int(rng.integers(0, 3))], "bad": bool(rng.random() < 0.25),
                     "x0": x, "y": float(rng.integers(300, 420))})
        x -= float(rng.integers(150, 260))
    return plan


def conveyor_frame(plan: list[dict], t: int) -> np.ndarray:
    image = np.full((720, 1280, 3), 62, np.uint8)
    cv2.rectangle(image, (0, 210), (1280, 510), (46, 46, 48), -1)
    offset = (t * CONVEYOR_SPEED) % 80
    for x in range(-80 + offset, 1280, 80):  # 皮带接缝，随传送带移动
        cv2.line(image, (x, 212), (x, 508), (52, 52, 54), 2)
    for y in (204, 510):
        cv2.rectangle(image, (0, y), (1280, y + 8), (128, 128, 130), -1)
    for item in plan:
        x = item["x0"] + t * CONVEYOR_SPEED
        if -60 < x < 1340:
            _draw_piece(image, item["kind"], x, item["y"], item["bad"])
    _demo_mark(image)
    return image


def make_conveyor_video(path: Path, seed: int = 7, count: int = 24) -> dict:
    plan = conveyor_plan(seed, count)
    frames = int((1340 - plan[-1]["x0"]) / CONVEYOR_SPEED) + 5
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*"mp4v"), CONVEYOR_FPS, (1280, 720))
    if not writer.isOpened():
        raise OSError(f"无法写入视频：{path}")
    rng = np.random.default_rng(seed)
    noise = [rng.integers(0, 7, (720, 1280, 1), np.uint8) for _ in range(4)]
    for t in range(frames):
        writer.write(cv2.add(conveyor_frame(plan, t), cv2.merge([noise[t % 4]] * 3)))
    writer.release()
    truth = {"说明": "合成示例视频的真实工件信息，用于核对计数结果", "frames": frames,
             "fps": CONVEYOR_FPS, "speed_px_per_frame": CONVEYOR_SPEED, "items": plan}
    path.with_suffix(".json").write_text(json.dumps(truth, ensure_ascii=False, indent=2), encoding="utf-8")
    return truth


# —— 标签 ——
def label_image(serial: str = "VL20261222A7", product: str = "VL-4070-A", date: str = "2026-12-22") -> np.ndarray:
    """带二维码、条码和文字的产品标签。"""
    import zxingcpp

    image = np.full((520, 900, 3), 250, np.uint8)
    cv2.rectangle(image, (16, 16), (883, 503), (60, 60, 60), 2)
    _demo_mark(image)
    lines = [("PRODUCT LABEL", 1.2, 80), (f"MODEL {product}", 1.0, 150),
             (f"SN {serial}", 1.0, 215), (f"DATE {date}", 1.0, 280)]
    for text, scale, y in lines:
        cv2.putText(image, text, (50, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 20, 20), 2, cv2.LINE_AA)

    def paste(content: str, fmt, x: int, y: int, w: int, h: int) -> None:
        code = np.array(zxingcpp.create_barcode(content, fmt).to_image(scale=4))
        code = cv2.resize(code, (w, h), interpolation=cv2.INTER_NEAREST)
        image[y:y + h, x:x + w] = cv2.cvtColor(code, cv2.COLOR_GRAY2BGR)

    paste(f"https://example.com/p/{serial}", zxingcpp.BarcodeFormat.QRCode, 640, 60, 200, 200)
    paste(serial, zxingcpp.BarcodeFormat.Code128, 60, 330, 640, 120)
    return image


def checkerboard_views(cols: int = 9, rows: int = 6, square_mm: float = 25.0, count: int = 12,
                       seed: int = 3) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """用已知内参渲染棋盘格，返回（图像, 真实相机矩阵, 真实畸变系数）。"""
    rng = np.random.default_rng(seed)
    size = (1280, 720)
    k = np.array([[1000.0, 0, 640], [0, 1000.0, 360], [0, 0, 1]])
    dist = np.array([-0.18, 0.05, 0.0, 0.0, 0.0])
    views = []
    while len(views) < count:
        rvec = rng.uniform(-0.45, 0.45, 3)
        width, height = (cols + 1) * square_mm, (rows + 1) * square_mm
        tvec = np.array([-width / 2 + rng.uniform(-70, 70), -height / 2 + rng.uniform(-35, 35), rng.uniform(420, 620)])
        image = np.full((size[1] * 2, size[0] * 2), 205, np.uint8)

        def poly(points, project_k=k) -> np.ndarray:
            pts, _ = cv2.projectPoints(np.asarray(points, np.float64), rvec, tvec, project_k, dist)
            return np.round((pts.reshape(-1, 2) + 0.5) * 2 * 16).astype(np.int32)

        def quad(x0, y0, x1, y1, n=6):
            t = np.linspace(0, 1, n)[:-1]
            top = [(x0 + (x1 - x0) * a, y0, 0) for a in t]
            right = [(x1, y0 + (y1 - y0) * a, 0) for a in t]
            bottom = [(x1 - (x1 - x0) * a, y1, 0) for a in t]
            left = [(x0, y1 - (y1 - y0) * a, 0) for a in t]
            return top + right + bottom + left

        m = square_mm * 0.6
        cv2.fillPoly(image, [poly(quad(-m, -m, width + m, height + m))], 245, cv2.LINE_AA, 4)
        for r in range(rows + 1):
            for c in range(cols + 1):
                if (r + c) % 2 == 0:
                    x, y = c * square_mm, r * square_mm
                    cv2.fillPoly(image, [poly(quad(x, y, x + square_mm, y + square_mm))], 25, cv2.LINE_AA, 4)
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        views.append(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
    return views, k, dist


def make_parts(folder: Path, seed: int = 11) -> dict:
    """生成合格品模板与待检图片，truth.json 给出每张图的真实状态。"""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    golden, _ = plate(rng)
    imwrite(folder / "golden" / "合格品模板.png", golden)
    cases = [("ok_1", None, {}), ("ok_2", None, {"shift": (6, -4)}), ("ok_3", None, {"shift": (-8, 5)}),
             ("scratch", "划痕", {}), ("crack", "裂纹", {}), ("stain", "污渍", {}), ("chip", "缺角", {}),
             ("missing_hole", "缺件", {}), ("wrong_color", None, {"color": (120, 160, 190)}),
             ("wrong_size", None, {"width_mm": 116.0})]
    truth: dict = {"说明": "合成示例图片的真实状态", "px_per_mm": PLATE_PX_PER_MM, "images": {}}
    for name, defect, kwargs in cases:
        image, boxes = plate(rng, defect, **kwargs)
        imwrite(folder / "test" / f"{name}.png", image)
        truth["images"][f"{name}.png"] = {"ok": name.startswith("ok"), "defect": defect or name, "boxes": boxes}
    (folder / "truth.json").write_text(json.dumps(truth, ensure_ascii=False, indent=2), encoding="utf-8")
    return truth


def make_defect_dataset(folder: Path, count: int = 160, seed: int = 21) -> None:
    """生成 YOLO 格式的合成缺陷数据（images/ 与 labels/ 平铺，尚未划分）。"""
    rng = np.random.default_rng(seed)
    kinds = [*DEFECT_CLASSES, None]
    for i in range(count):
        gray = int(rng.integers(140, 200))
        image, boxes = plate(rng, kinds[i % len(kinds)], (int(rng.integers(-40, 41)), int(rng.integers(-40, 41))),
                             (gray + 4, gray, gray - 4))
        imwrite(folder / "images" / f"demo_{i:04d}.jpg", image)
        h, w = image.shape[:2]
        rows = [f"{c} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"
                for c, (x1, y1, x2, y2) in boxes]
        label = folder / "labels" / f"demo_{i:04d}.txt"
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text("\n".join(rows), encoding="utf-8")


def ensure_demo_data(root: Path | None = None) -> Path:
    """首次使用时生成示例素材，已存在则直接返回。"""
    root = root or paths.demo_dir()
    done = root / ".ready"
    if done.exists():
        return root
    root.mkdir(parents=True, exist_ok=True)
    (root / "说明_合成示例数据.txt").write_text(NOTICE, encoding="utf-8")
    make_parts(root / "parts")
    make_conveyor_video(root / "conveyor.mp4")
    imwrite(root / "label" / "产品标签.png", label_image())
    views, _, _ = checkerboard_views()
    for i, view in enumerate(views):
        imwrite(root / "checkerboard" / f"view_{i:02d}.png", view)
    done.write_text("1", encoding="utf-8")
    return root
