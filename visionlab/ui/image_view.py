"""图像显示控件：缩放、平移、对比、绘制工具。"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QMouseEvent, QPainter, QPen, QPolygonF, QWheelEvent
from PySide6.QtWidgets import QSizePolicy, QWidget

from ..core.types import FrameResult
from . import theme
from .overlay import OverlayPainter, to_qimage

# 工具名称 → 需要的点数；0 表示任意多点，双击或回车结束
TOOLS = {"rect": 2, "line": 2, "point2": 2, "point3": 3, "point4": 4, "polygon": 0}


class ImageView(QWidget):
    """左键绘制或平移，中键/右键平移，滚轮缩放，双击适应窗口。坐标均为图像像素。"""

    drawn = Signal(str, list)  # 工具名、点列表
    cancelled = Signal()
    hovered = Signal(int, int, str)  # x, y, 像素值描述

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(240, 160)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.result: FrameResult | None = None
        self.placeholder = "未打开图像来源"
        self.show_overlay = True
        self.show_coords = True
        self.compare = False
        self.hud: list[str] = []
        self._image: QImage | None = None
        self._processed: QImage | None = None
        self._array: np.ndarray | None = None
        self._zoom, self._offset = 1.0, QPointF(0, 0)
        self._fit = True
        self._tool: str | None = None
        self._hint = ""
        self._points: list[tuple[float, float]] = []
        self._cursor: tuple[float, float] | None = None
        self._pan_from: QPoint | None = None
        self._pressed = False

    # —— 内容 ——
    @property
    def has_image(self) -> bool:
        return self._image is not None

    @property
    def array(self) -> np.ndarray | None:
        return self._array

    def set_result(self, result: FrameResult | None) -> None:
        self.result = result
        if result is None:
            self._image = self._processed = self._array = None
        else:
            self._set_array(result.frame.image)
            self._processed = to_qimage(result.processed) if result.processed is not None else None
        self.update()

    def set_image(self, image: np.ndarray | None) -> None:
        self.result = None
        self._processed = None
        if image is None:
            self._image = self._array = None
        else:
            self._set_array(image)
        self.update()

    def _set_array(self, image: np.ndarray) -> None:
        old = self._image.size() if self._image else None
        self._array, self._image = image, to_qimage(image)
        if self._image.size() != old:
            self._fit = True

    # —— 坐标变换 ——
    def _panes(self) -> list[QRectF]:
        w, h = float(self.width()), float(self.height())
        if not self.compare:
            return [QRectF(0, 0, w, h)]
        half = (w - 3) / 2
        return [QRectF(0, 0, half, h), QRectF(half + 3, 0, half, h)]

    def _update_fit(self) -> None:
        if self._image is None or not self._fit:
            return
        pane = self._panes()[0]
        self._zoom = min(pane.width() / self._image.width(), pane.height() / self._image.height())
        self._offset = QPointF((pane.width() - self._image.width() * self._zoom) / 2,
                               (pane.height() - self._image.height() * self._zoom) / 2)

    def _pane_at(self, pos: QPointF) -> QRectF:
        return next((p for p in self._panes() if p.contains(pos)), self._panes()[0])

    def to_widget(self, x: float, y: float) -> QPointF:
        return QPointF(x * self._zoom + self._offset.x(), y * self._zoom + self._offset.y())

    def to_image(self, pos: QPointF) -> tuple[float, float]:
        pane = self._pane_at(pos)
        return ((pos.x() - pane.left() - self._offset.x()) / self._zoom, (pos.y() - self._offset.y()) / self._zoom)

    def _clamped(self, pos: QPointF) -> tuple[float, float]:
        x, y = self.to_image(pos)
        assert self._image is not None
        return min(max(x, 0.0), float(self._image.width())), min(max(y, 0.0), float(self._image.height()))

    @property
    def zoom(self) -> float:
        return self._zoom

    def fit(self) -> None:
        self._fit = True
        self.update()

    def actual_size(self) -> None:
        if self._image is None:
            return
        pane = self._panes()[0]
        self._fit, self._zoom = False, 1.0
        self._offset = QPointF((pane.width() - self._image.width()) / 2, (pane.height() - self._image.height()) / 2)
        self.update()

    def set_compare(self, on: bool) -> None:
        self.compare = on
        self._fit = True
        self.update()

    # —— 工具 ——
    def start_tool(self, name: str | None, hint: str = "") -> None:
        self._tool, self._hint = name, hint
        self._points.clear()
        self.setCursor(Qt.CursorShape.CrossCursor if name else Qt.CursorShape.ArrowCursor)
        if name:
            self.setFocus()
        self.update()

    @property
    def tool(self) -> str | None:
        return self._tool

    def _finish(self) -> None:
        name, points = self._tool, [(round(x, 2), round(y, 2)) for x, y in self._points]
        self.start_tool(None)
        assert name is not None
        if name == "rect":
            (x1, y1), (x2, y2) = points
            points = [(min(x1, x2), min(y1, y2)), (max(x1, x2), max(y1, y2))]
            if points[1][0] - points[0][0] < 3 or points[1][1] - points[0][1] < 3:
                self.cancelled.emit()
                return
        self.drawn.emit(name, points)

    def cancel_tool(self) -> None:
        if self._tool:
            self.start_tool(None)
            self.cancelled.emit()

    # —— 事件 ——
    def mousePressEvent(self, e: QMouseEvent) -> None:
        if self._image is None:
            return
        if e.button() == Qt.MouseButton.LeftButton and self._tool:
            self._points.append(self._clamped(e.position()))
            self._pressed = True
            need = TOOLS[self._tool]
            if need and len(self._points) >= need:
                self._finish()
            self.update()
        elif e.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            self._pan_from = e.position().toPoint()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, e: QMouseEvent) -> None:
        if self._image is None:
            return
        if self._pan_from is not None:
            delta = e.position().toPoint() - self._pan_from
            self._pan_from = e.position().toPoint()
            self._fit = False
            self._offset += QPointF(delta)
            self.update()
            return
        x, y = self.to_image(e.position())
        if self._tool:
            self._cursor = self._clamped(e.position())
            self.update()
        if self._array is not None and 0 <= x < self._image.width() and 0 <= y < self._image.height():
            value = self._array[int(y), int(x)]
            text = f"灰度 {int(value)}" if np.ndim(value) == 0 else f"R {value[2]}  G {value[1]}  B {value[0]}"
            self.hovered.emit(int(x), int(y), text)

    def mouseReleaseEvent(self, e: QMouseEvent) -> None:
        if self._pan_from is not None:
            self._pan_from = None
            self.setCursor(Qt.CursorShape.CrossCursor if self._tool else Qt.CursorShape.ArrowCursor)
        # 两点工具同时支持“按住拖动”和“点两下”
        if self._pressed and self._tool in ("rect", "line") and len(self._points) == 1:
            end = self._clamped(e.position())
            if abs(end[0] - self._points[0][0]) + abs(end[1] - self._points[0][1]) > 8 / self._zoom:
                self._points.append(end)
                self._finish()
        self._pressed = False

    def mouseDoubleClickEvent(self, e: QMouseEvent) -> None:
        if self._tool == "polygon":
            if len(self._points) >= 3:
                self._finish()
        elif not self._tool and e.button() == Qt.MouseButton.LeftButton:
            self.fit()

    def keyPressEvent(self, e) -> None:
        if self._tool and e.key() == Qt.Key.Key_Escape:
            self.cancel_tool()
        elif self._tool == "polygon" and e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and len(self._points) >= 3:
            self._finish()
        elif self._tool and e.key() == Qt.Key.Key_Backspace and self._points:
            self._points.pop()
            self.update()
        else:
            super().keyPressEvent(e)

    def wheelEvent(self, e: QWheelEvent) -> None:
        if self._image is None:
            return
        factor = 1.0015 ** e.angleDelta().y()
        zoom = min(max(self._zoom * factor, 0.02), 60.0)
        pane = self._pane_at(e.position())
        local = QPointF(e.position().x() - pane.left(), e.position().y())
        self._offset = local - (local - self._offset) * (zoom / self._zoom)
        self._zoom, self._fit = zoom, False
        self.update()

    # —— 绘制 ——
    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(theme.current.canvas))
        if self._image is None:
            p.setPen(QColor(theme.current.muted))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.placeholder)
            return
        self._update_fit()
        panes = self._panes()
        for i, pane in enumerate(panes):
            p.save()
            p.setClipRect(pane)
            p.translate(pane.left(), 0)
            image = self._image
            if i == 1 and self._processed is not None:
                image = self._processed
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self._zoom < 3)
            target = QRectF(self._offset.x(), self._offset.y(), self._image.width() * self._zoom,
                            self._image.height() * self._zoom)
            p.drawImage(target, image)
            # 对比模式左侧为未叠加的原图
            if self.show_overlay and (not self.compare or i == 1):
                self.paint_overlay(p)
            p.restore()
        p.setPen(QColor(theme.current.muted))
        if self.compare:
            p.fillRect(QRectF(panes[0].right(), 0, 3, self.height()), QColor(theme.current.border))
            self._caption(p, panes[0], "原始图像")
            self._caption(p, panes[1], "处理结果" if self._processed is not None else "检测结果")
        if self.result is not None and self.show_overlay:
            OverlayPainter(p, self.to_widget, self._zoom, self.font()).verdict_mark(self.result, self.width(), 0)
        self._paint_hud(p)
        if self._tool:
            self._paint_tool(p)

    def paint_overlay(self, p: QPainter) -> None:
        if self.result is not None:
            OverlayPainter(p, self.to_widget, self._zoom, self.font()).result(self.result, self.show_coords)

    def _caption(self, p: QPainter, pane: QRectF, text: str) -> None:
        w = p.fontMetrics().horizontalAdvance(text) + 14
        box = QRectF(pane.center().x() - w / 2, 8, w, p.fontMetrics().height() + 6)
        p.fillRect(box, QColor(0, 0, 0, 150))
        p.setPen(QColor("#e6e8eb"))
        p.drawText(box, Qt.AlignmentFlag.AlignCenter, text)

    def _paint_hud(self, p: QPainter) -> None:
        if not self.hud:
            return
        fm = p.fontMetrics()
        w, h = max(fm.horizontalAdvance(t) for t in self.hud) + 16, fm.height() * len(self.hud) + 10
        p.fillRect(QRectF(10, 10, w, h), QColor(0, 0, 0, 150))
        p.setPen(QColor("#e6e8eb"))
        for i, text in enumerate(self.hud):
            p.drawText(QPointF(18, 15 + fm.ascent() + i * fm.height()), text)

    def _paint_tool(self, p: QPainter) -> None:
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        shift = 0.0
        points = [self.to_widget(*pt) + QPointF(shift, 0) for pt in self._points]
        moving = points + ([self.to_widget(*self._cursor)] if self._cursor and points else [])
        for color, width in ((QColor(0, 0, 0, 160), 3.5), (QColor("#ffd24a"), 1.5)):
            p.setPen(QPen(color, width))
            p.setBrush(Qt.BrushStyle.NoBrush)
            if self._tool == "rect" and len(moving) == 2:
                p.drawRect(QRectF(moving[0], moving[1]).normalized())
            elif len(moving) > 1:
                p.drawPolyline(QPolygonF(moving))
                if self._tool in ("polygon", "point4") and len(moving) > 2:
                    p.drawLine(moving[-1], moving[0])
        p.setBrush(QColor("#ffd24a"))
        for pt in points:
            p.drawEllipse(pt, 3.5, 3.5)
        hint = (self._hint or "按住左键绘制") + "　Esc 取消"
        font = QFont(self.font())
        p.setFont(font)
        w = p.fontMetrics().horizontalAdvance(hint) + 24
        box = QRectF((self.width() - w) / 2, self.height() - 40, w, 26)
        p.fillRect(box, QColor(0, 0, 0, 190))
        p.setPen(QColor("#ffd24a"))
        p.drawText(box, Qt.AlignmentFlag.AlignCenter, hint)
