"""检测结果绘制。界面显示与保存标注图片使用同一段代码，保证所见即所存。"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter, QPen, QPolygonF

from ..core.imgio import to_bgr
from ..core.types import Detection, FrameResult, Measurement, Verdict
from . import theme

SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
            (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6)]
# 画面上的叠加颜色与主题无关：背景是相机图像而不是界面
OK_C, NG_C, UNK_C = QColor("#4cc47c"), QColor("#ff5a52"), QColor("#f0b545")
MEASURE_C, ROI_C, COUNT_C = QColor("#5ad1ff"), QColor("#f0b545"), QColor("#ffd24a")

Mapper = Callable[[float, float], QPointF]


def class_color(class_id: int) -> QColor:
    return QColor(theme.SERIES[class_id % len(theme.SERIES)])


class OverlayPainter:
    def __init__(self, painter: QPainter, mapper: Mapper, scale: float, font: QFont, line: float = 1.6):
        self.p, self.map, self.scale, self.line = painter, mapper, scale, line
        self.p.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.p.setFont(font)
        self.metrics = QFontMetricsF(font)

    def pen(self, color: QColor, width: float = 0, style: Qt.PenStyle = Qt.PenStyle.SolidLine) -> None:
        self.p.setPen(QPen(color, width or self.line, style))
        self.p.setBrush(Qt.BrushStyle.NoBrush)

    def rect(self, x1: float, y1: float, x2: float, y2: float) -> QRectF:
        return QRectF(self.map(x1, y1), self.map(x2, y2)).normalized()

    def poly(self, points) -> QPolygonF:
        return QPolygonF([self.map(float(x), float(y)) for x, y in points])

    def tag(self, pos: QPointF, text: str, color: QColor, above: bool = True) -> None:
        """带底色的文字标签，保证在任何画面上都可读。"""
        w, h = self.metrics.horizontalAdvance(text) + 8, self.metrics.height() + 2
        box = QRectF(pos.x(), pos.y() - h if above else pos.y(), w, h)
        view = self.p.viewport()
        if box.top() < view.top():
            box.moveTop(pos.y())
        if box.right() > view.right():
            box.moveRight(max(view.right(), w))
        self.p.fillRect(box, color)
        dark = color.lightnessF() > 0.55
        self.p.setPen(QColor("#111") if dark else QColor("#fff"))
        self.p.drawText(box, Qt.AlignmentFlag.AlignCenter, text)

    # —— 各类对象 ——
    def detection(self, d: Detection, coords: bool) -> None:
        color = class_color(d.class_id)
        if d.extra.get("bad"):
            color = NG_C
        if d.mask is not None:
            fill = QColor(color)
            fill.setAlpha(70)
            self.pen(color, 1)
            self.p.setBrush(fill)
            self.p.drawPolygon(self.poly(d.mask))
        rect = self.rect(*d.box)
        self.pen(color)
        self.p.drawRect(rect)
        if d.keypoints is not None:
            visible = d.keypoints[:, 2] > 0.4
            pts = [self.map(float(k[0]), float(k[1])) for k in d.keypoints]
            if len(pts) == 17:
                for a, b in SKELETON:
                    if visible[a] and visible[b]:
                        self.p.drawLine(pts[a], pts[b])
            self.p.setBrush(color)
            for ok, pt in zip(visible, pts, strict=True):
                if ok:
                    self.p.drawEllipse(pt, 2.6, 2.6)
        trail = d.extra.get("trail")
        if trail and len(trail) > 1:
            self.pen(color, 1.4)
            self.p.drawPolyline(self.poly(trail))
        cx, cy = d.center
        c = self.map(cx, cy)
        self.pen(color, 1.2)
        self.p.drawLine(QPointF(c.x() - 4, c.y()), QPointF(c.x() + 4, c.y()))
        self.p.drawLine(QPointF(c.x(), c.y() - 4), QPointF(c.x(), c.y() + 4))
        text = f"{d.label} {d.score:.2f}"
        if d.track_id is not None:
            text = f"#{d.track_id} {text}"
        if "speed" in d.extra:
            text += f"  {d.extra['speed']:.0f} {d.extra['speed_unit']}"
        self.tag(rect.topLeft(), text, color)
        if coords and rect.width() > 60:
            text, w = f"{cx:.0f}, {cy:.0f}", self.metrics.horizontalAdvance(f"{cx:.0f}, {cy:.0f}") + 8
            box = QRectF(c.x() - w / 2, c.y() + 7, w, self.metrics.height())
            self.p.fillRect(box, QColor(0, 0, 0, 150))
            self.p.setPen(QColor("#fff"))
            self.p.drawText(box, Qt.AlignmentFlag.AlignCenter, text)

    def measurement(self, m: Measurement) -> None:
        if m.kind == "none" or not m.points:
            return
        color = NG_C if m.verdict is Verdict.NG else OK_C if m.verdict is Verdict.OK else MEASURE_C
        pts = [self.map(x, y) for x, y in m.points]
        self.pen(color)
        label = f"{m.name} {m.text}"
        if m.kind == "line":
            a, b = pts
            self.p.drawLine(a, b)
            length = math.hypot(b.x() - a.x(), b.y() - a.y()) or 1
            nx, ny = -(b.y() - a.y()) / length * 6, (b.x() - a.x()) / length * 6
            for q in (a, b):
                self.p.drawLine(QPointF(q.x() - nx, q.y() - ny), QPointF(q.x() + nx, q.y() + ny))
            self.tag(QPointF((a.x() + b.x()) / 2 + 6, (a.y() + b.y()) / 2 - 3), label, color)
        elif m.kind == "circle":
            c, rim = pts
            r = math.hypot(rim.x() - c.x(), rim.y() - c.y())
            self.p.drawEllipse(c, r, r)
            self.p.drawLine(QPointF(c.x() - r, c.y()), QPointF(c.x() + r, c.y()))
            self.tag(QPointF(c.x() - r, c.y() - r - 2), label, color)
        elif m.kind == "angle":
            self.p.drawPolyline(QPolygonF(pts))
            self.tag(QPointF(pts[1].x() + 8, pts[1].y() - 4), label, color)
        elif m.kind == "polygon":
            self.p.drawPolygon(QPolygonF(pts))
            self.tag(pts[0], label, color)

    def shape(self, item: dict) -> None:
        kind = item["type"]
        if kind == "roi":
            x, y, w, h = item["rect"]
            self.pen(ROI_C, 1.3, Qt.PenStyle.DashLine)
            rect = self.rect(x, y, x + w, y + h)
            self.p.drawRect(rect)
            self.tag(rect.bottomLeft(), item.get("text", "检测区域"), ROI_C, above=False)
        elif kind == "count_line":
            a, b = self.map(*item["p1"]), self.map(*item["p2"])
            self.pen(COUNT_C, 2.2)
            self.p.drawLine(a, b)
            # 箭头指向“正向”一侧
            length = math.hypot(b.x() - a.x(), b.y() - a.y()) or 1
            nx, ny = -(b.y() - a.y()) / length, (b.x() - a.x()) / length
            mx, my = (a.x() + b.x()) / 2, (a.y() + b.y()) / 2
            tip = QPointF(mx + nx * 26, my + ny * 26)
            self.p.drawLine(QPointF(mx, my), tip)
            for s in (-1, 1):
                self.p.drawLine(tip, QPointF(tip.x() - nx * 8 + s * ny * 5, tip.y() - ny * 8 - s * nx * 5))
            top = a if a.y() < b.y() else b
            self.tag(QPointF(top.x() + 6, top.y()), item["text"], COUNT_C, above=False)
        elif kind == "zone":
            fill = QColor(COUNT_C)
            fill.setAlpha(28)
            self.pen(COUNT_C, 1.6)
            self.p.setBrush(fill)
            poly = self.poly(item["points"])
            self.p.drawPolygon(poly)
            self.tag(poly.boundingRect().bottomLeft(), item["text"], COUNT_C, above=False)
        elif kind == "polyline":
            self.pen(QColor(item.get("color", "#5ad1ff")), 1.2)
            self.p.drawPolygon(self.poly(item["points"]))
        elif kind == "box":
            color = QColor(item.get("color", "#5ad1ff"))
            self.pen(color)
            rect = self.rect(*item["box"])
            self.p.drawRect(rect)
            if item.get("text"):
                self.tag(rect.topLeft(), item["text"], color)

    def result(self, r: FrameResult, coords: bool = True) -> None:
        for item in r.overlay:
            self.shape(item)
        show_coords = coords and len(r.detections) <= 30
        for d in r.detections:
            self.detection(d, show_coords)
        for t in r.texts:
            color = OK_C if t.matched else NG_C if t.matched is False else MEASURE_C
            self.pen(color)
            poly = self.poly(t.box)
            self.p.drawPolygon(poly)
            self.tag(poly.boundingRect().topLeft(), t.text if t.kind == "text" else f"[{t.kind}] {t.text}", color)
        for m in r.measurements:
            self.measurement(m)
        for f in r.defects:
            self.pen(NG_C, 2)
            rect = self.rect(*f.box)
            self.p.drawRect(rect)
            self.tag(rect.topLeft(), f.kind + (f" {f.score:.2f}" if f.method == "深度学习" else ""), NG_C)

    def verdict_mark(self, r: FrameResult, right: float, top: float) -> None:
        if r.verdict is None:
            return
        color = {Verdict.OK: OK_C, Verdict.NG: NG_C, Verdict.UNKNOWN: UNK_C}[r.verdict]
        font = QFont(self.p.font())
        font.setPixelSize(int(self.metrics.height() * 2))
        font.setBold(True)
        self.p.save()
        self.p.setFont(font)
        w, h = QFontMetricsF(font).horizontalAdvance(r.verdict.value) + 24, QFontMetricsF(font).height() + 4
        box = QRectF(right - w - 10, top + 10, w, h)
        self.p.fillRect(box, color)
        self.p.setPen(QColor("#111"))
        self.p.drawText(box, Qt.AlignmentFlag.AlignCenter, r.verdict.value)
        self.p.restore()


def to_qimage(image: np.ndarray) -> QImage:
    """共享内存的 QImage，调用方必须保证 image 在使用期间不被释放。"""
    image = np.ascontiguousarray(image)
    h, w = image.shape[:2]
    if image.ndim == 2:
        q = QImage(image.data, w, h, w, QImage.Format.Format_Grayscale8)
    else:
        q = QImage(image.data, w, h, w * 3, QImage.Format.Format_BGR888)
    q._array = image  # 延长数组生命周期
    return q


def render(result: FrameResult) -> np.ndarray:
    """生成带标注的图像（BGR），用于保存与导出。可在工作线程调用。"""
    image = to_bgr(result.frame.image).copy()
    q = to_qimage(image)
    painter = QPainter(q)
    size = max(13, round(max(image.shape[:2]) / 70))
    font = theme.ui_font(9)
    font.setPixelSize(size)
    overlay = OverlayPainter(painter, QPointF, 1.0, font, max(1.6, size / 8))
    overlay.result(result)
    overlay.verdict_mark(result, image.shape[1], 0)
    painter.end()
    return q._array.copy()
