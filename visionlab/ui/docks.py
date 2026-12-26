"""停靠面板：标题栏、检测结果、运行日志、性能监控。"""

from __future__ import annotations

import logging
from collections import deque

import pyqtgraph as pg
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QColor, QFont, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import (
    QBoxLayout, QComboBox, QDockWidget, QGridLayout, QHBoxLayout, QLabel, QPlainTextEdit, QTabWidget, QVBoxLayout, QWidget)

from ..core import log as vlog
from ..core.types import FrameResult, Verdict
from ..data.monitor import Monitor
from . import theme
from .widgets import fill_table, muted, row, table, tool_button


class Dock(QDockWidget):
    """自绘标题栏，图标与主题一致。"""

    def __init__(self, title: str, name: str, widget: QWidget):
        super().__init__(title)
        self.setObjectName(name)
        bar = QWidget(objectName="dockTitle")
        bar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        box = QHBoxLayout(bar)
        box.setContentsMargins(10, 2, 4, 2)
        box.setSpacing(0)
        box.addWidget(QLabel(title))
        box.addStretch(1)
        self.float_button = tool_button("float", "浮动或停靠", lambda: self.setFloating(not self.isFloating()))
        self.close_button = tool_button("close", "隐藏面板（可在“视图”菜单中恢复）", self.close)
        for b in (self.float_button, self.close_button):
            b.setIconSize(b.iconSize() * 0.75)
            box.addWidget(b)
        self.setTitleBarWidget(bar)
        self.setWidget(widget)


class ResultPanel(QWidget):
    """检测结论、判定项目、目标列表。"""

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("panel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.verdict = QLabel("—", alignment=Qt.AlignmentFlag.AlignCenter)
        self.verdict.setFixedHeight(54)
        self.message = QLabel(wordWrap=True, objectName="warn")
        self.message.hide()
        self.summary = muted("尚未开始检测")
        self.checks = table(["判定项目", "结论", "说明"], 2)
        self.checks.setColumnWidth(0, 92)
        self.checks.setColumnWidth(1, 70)
        self.objects = table(["名称", "数值", "位置"], 2)
        self.objects.setColumnWidth(0, 112)
        self.objects.setColumnWidth(1, 92)
        tabs = QTabWidget()
        tabs.addTab(self.objects, "目标与测量")
        tabs.addTab(self.checks, "判定明细")
        self.tabs = tabs
        box = QVBoxLayout(self)
        box.setContentsMargins(8, 8, 8, 8)
        box.setSpacing(6)
        box.addWidget(self.verdict)
        box.addWidget(self.summary)
        box.addWidget(self.message)
        box.addWidget(tabs, 1)
        self.show_result(None, False)

    def show_result(self, r: FrameResult | None, analyzing: bool, event: dict | None = None) -> None:
        """event 为最近一次过线事件；追踪计数按工件判定，结论取自该事件而不是整帧。"""
        verdict = r.verdict if r else None
        if r and analyzing and event and event.get("verdict"):
            verdict = event["verdict"]
        color = theme.verdict_color(verdict.value if verdict else None)
        if verdict:
            self.verdict.setText(f"#{event['track_id']} {event['label']}　{verdict.value}" if event else f"{verdict.value}　{verdict.text}")
            style = f"background: {color}; color: #111; font-size: 17pt; font-weight: 700;"
        else:
            hint = "等待工件过线" if r and r.counts else "未设置合格标准"
            self.verdict.setText(hint if analyzing else "未开始检测")
            style = f"background: {theme.current.raised}; color: {theme.current.muted}; font-size: 12pt;"
        self.verdict.setStyleSheet(style + " border-radius: 3px;")
        if r is None or not analyzing:
            self.summary.setText("点击工具栏“开始检测”，或按 F5。")
            fill_table(self.objects, [])
            fill_table(self.checks, [])
            self.message.hide()
            return
        self.message.setText("\n".join(r.messages))
        self.message.setVisible(bool(r.messages))
        parts = []
        if r.detections:
            tally: dict[str, int] = {}
            for d in r.detections:
                tally[d.label] = tally.get(d.label, 0) + 1
            parts.append(f"目标 {len(r.detections)} 个：" + "，".join(f"{k} {v}" for k, v in sorted(tally.items(), key=lambda i: -i[1])))
        if r.defects:
            parts.append(f"缺陷 {len(r.defects)} 处")
        for name, c in r.counts.get("lines", {}).items():
            by = "，".join(f"{k} {v}" for k, v in c["by_class"].items())
            parts.append(f"{name}：正向 {c['forward']}，反向 {c['backward']}" + (f"（{by}）" if by else ""))
        for name, c in r.counts.get("zones", {}).items():
            parts.append(f"{name}：当前 {c['now']}，累计 {c['total']}")
        if r.measurements:
            parts.append(f"测量 {len(r.measurements)} 项")
        if r.texts:
            parts.append(f"识别内容 {len(r.texts)} 条")
        if not parts:
            parts.append("未发现异常" if r.verdict is Verdict.OK else "没有检测到目标")
        self.summary.setText("\n".join(parts))

        rows: list[list] = []
        colors: dict[tuple[int, int], str] = {}
        at = lambda b: f"({(b[0] + b[2]) / 2:.0f}, {(b[1] + b[3]) / 2:.0f})  {b[2] - b[0]:.0f}×{b[3] - b[1]:.0f}"  # noqa: E731
        for f in r.defects:
            colors[(len(rows), 0)] = theme.current.ng
            rows.append([f.kind, f.method, f"{at(f.box)}  {f.detail}"])
        for m in r.measurements:
            if m.verdict:
                colors[(len(rows), 1)] = theme.verdict_color(m.verdict.value)
            rows.append([m.name, m.text, "" if m.lower is None else f"公差 {m.lower:g}～{m.upper:g}"])
        for t in r.texts:
            rows.append(["文字" if t.kind == "text" else t.kind, f"{t.score:.2f}", t.text])
        for d in r.detections:
            rows.append([(f"#{d.track_id} " if d.track_id is not None else "") + d.label, f"{d.score:.2f}", at(d.box)])
        fill_table(self.objects, rows[:200], colors)
        fill_table(self.checks, [[c.name, c.verdict.value, c.detail] for c in r.checks],
                   {(i, 1): theme.verdict_color(c.verdict.value) for i, c in enumerate(r.checks)})


class _Bridge(QObject):
    record = Signal(object)


class LogPanel(QWidget):
    """运行日志，可按级别筛选。"""

    LEVELS = [("全部", 0), ("警告及以上", logging.WARNING), ("仅错误", logging.ERROR)]

    def __init__(self, limit: int):
        super().__init__()
        self.setObjectName("panel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self._records: deque[tuple[int, str]] = deque(maxlen=limit)
        self.view = QPlainTextEdit(readOnly=True, maximumBlockCount=limit)
        self.view.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.view.setStyleSheet("border: 0;")
        self.level = QComboBox()
        for text, value in self.LEVELS:
            self.level.addItem(text, value)
        self.level.currentIndexChanged.connect(self._rebuild)
        bar = QVBoxLayout()
        bar.addWidget(self.level)
        bar.addLayout(row(tool_button("delete", "清空显示（不删除日志文件）", self._clear), 1))
        bar.addStretch(1)
        box = QHBoxLayout(self)
        box.setContentsMargins(4, 4, 6, 4)
        box.addWidget(self.view, 1)
        box.addLayout(bar)
        self._bridge = _Bridge()
        self._bridge.record.connect(self._append)
        vlog.add_listener(self._bridge.record.emit)

    def close_bridge(self) -> None:
        vlog.remove_listener(self._bridge.record.emit)

    def _append(self, rec: logging.LogRecord) -> None:
        when = logging.Formatter().formatTime(rec, "%H:%M:%S")
        name = {"INFO": "信息", "WARNING": "警告", "ERROR": "错误", "CRITICAL": "严重"}.get(rec.levelname, rec.levelname)
        text = f"{when}  {name}  {rec.getMessage()}"
        if rec.exc_info and rec.exc_info[1]:
            text += f"（{type(rec.exc_info[1]).__name__}: {rec.exc_info[1]}）"
        self._records.append((rec.levelno, text))
        if rec.levelno >= self.level.currentData():
            self._write(rec.levelno, text)

    def _write(self, level: int, text: str) -> None:
        bar = self.view.verticalScrollBar()
        follow = bar.value() >= bar.maximum() - 4
        fmt = QTextCharFormat()
        p = theme.current
        fmt.setForeground(QColor(p.ng if level >= logging.ERROR else p.unknown if level >= logging.WARNING else p.text))
        cursor = self.view.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertText(("\n" if not self.view.document().isEmpty() else "") + text, fmt)
        if follow:
            bar.setValue(bar.maximum())

    def _rebuild(self) -> None:
        self.view.clear()
        for level, text in self._records:
            if level >= self.level.currentData():
                self._write(level, text)

    def _clear(self) -> None:
        self._records.clear()
        self.view.clear()


def style_plot(plot: pg.PlotItem, grid: bool = True) -> None:
    p = theme.current
    for side in ("left", "bottom"):
        axis = plot.getAxis(side)
        axis.setPen(p.border)
        axis.setTextPen(p.muted)
    plot.showGrid(x=False, y=grid, alpha=0.15)
    plot.hideButtons()
    plot.setMenuEnabled(False)


class MonitorPanel(QWidget):
    """性能监控：最近两分钟曲线。没有数据的项目显示“—”。

    宽度不足时依次改为：名称与数值分两行、省略容量（悬停可见）、分两排显示，保证文字不被截断。
    """

    ITEMS = [("fps", "推理帧率", " FPS"), ("cpu", "CPU", " %"), ("memory", "内存", " %"), ("gpu", "GPU", " %"),
             ("vram", "显存", " %"), ("temp", "GPU 温度", " °C")]
    # 按最长的可能值估算宽度，数值变化时布局不会来回跳动
    WIDEST = {"fps": "999 FPS", "temp": "100 °C"}
    WIDEST_DETAIL = {"memory": "  999.9 GB", "vram": "  99.9/99 GB"}
    LAYOUTS = [(6, False, True), (6, True, True), (6, True, False), (3, False, False)]  # 列数、分两行、显示容量
    GAP, PLOT_H = 6, 24

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("panel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.monitor = Monitor()
        self._data = {k: deque([float("nan")] * 120, maxlen=120) for k, *_ in self.ITEMS}
        self._labels, self._curves, self._plots = {}, {}, {}
        self._names, self._heads, self._cells = {}, {}, {}
        self._text = {k: ("—", "") for k, *_ in self.ITEMS}
        self._layout: tuple[int, bool, bool] | None = None
        self._grid = grid = QGridLayout(self)
        grid.setContentsMargins(10, 6, 10, 6)
        grid.setVerticalSpacing(self.GAP)
        grid.setSizeConstraint(QGridLayout.SizeConstraint.SetNoConstraint)  # 最小尺寸由 _relayout 的排法决定
        for key, name, _unit in self.ITEMS:
            value = QLabel("—")
            font = QFont(value.font())
            font.setPointSize(font.pointSize() + 2)
            font.setBold(True)
            value.setFont(font)
            plot = pg.PlotWidget()
            plot.setMouseEnabled(False, False)
            plot.setMinimumSize(self.PLOT_H, self.PLOT_H)
            if key != "fps":
                plot.setYRange(0, 100, padding=0.02)
            self._curves[key] = plot.plot([])
            self._names[key], self._labels[key], self._plots[key] = muted(name, False), value, plot
            head = self._heads[key] = QBoxLayout(QBoxLayout.Direction.LeftToRight)
            head.addWidget(self._names[key])
            head.addWidget(value, 1)
            self._cells[key] = cell = QWidget()
            box = QVBoxLayout(cell)
            box.setContentsMargins(0, 0, 0, 0)
            box.setSpacing(self.GAP)
            box.addLayout(head)
            box.addWidget(plot, 1)
            box.addStretch(0)
        self.setMinimumSize(max(320, self._need(self.LAYOUTS[-1])), 84)
        self._relayout()
        self.restyle()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._relayout()

    def _need(self, layout: tuple[int, bool, bool]) -> int:
        """该排法完整显示所有文字需要的宽度。"""
        columns, stacked, detail = layout
        widths = [0] * columns
        for i, (key, _name, unit) in enumerate(self.ITEMS):
            for label in (self._names[key], self._labels[key]):
                label.ensurePolished()
            widest = self.WIDEST.get(key, f"100{unit}") + (self.WIDEST_DETAIL.get(key, "") if detail else "")
            name = self._names[key].sizeHint().width()
            value = self._labels[key].fontMetrics().horizontalAdvance(widest) + 2
            widths[i % columns] = max(widths[i % columns], max(name, value) if stacked else name + self.GAP + value)
        margins = self._grid.contentsMargins()
        return sum(widths) + self._spacing(columns) * (columns - 1) + margins.left() + margins.right()

    @staticmethod
    def _spacing(columns: int) -> int:
        return 16 if columns == 6 else 12

    def _relayout(self) -> None:
        layout = next((x for x in self.LAYOUTS if self._need(x) <= self.width()), self.LAYOUTS[-1])
        columns, stacked, _detail = layout
        if layout != self._layout:
            self._layout = layout
            self._grid.setHorizontalSpacing(self._spacing(columns))
            side = Qt.AlignmentFlag.AlignLeft if stacked else Qt.AlignmentFlag.AlignRight
            for i, (key, *_rest) in enumerate(self.ITEMS):
                self._heads[key].setDirection(QBoxLayout.Direction.TopToBottom if stacked else QBoxLayout.Direction.LeftToRight)
                self._heads[key].setSpacing(0 if stacked else self.GAP)
                self._labels[key].setAlignment(side | Qt.AlignmentFlag.AlignVCenter)
                self._grid.removeWidget(self._cells[key])
                self._grid.addWidget(self._cells[key], i // columns, i % columns)
                self._grid.setColumnStretch(i, 1 if i < columns else 0)
                self._show_text(key)
        # 高度放不下曲线时只显示数值
        rows = len(self.ITEMS) // columns
        margins = self._grid.contentsMargins()
        head = max(h.sizeHint().height() for h in self._heads.values())
        room = (self.height() - margins.top() - margins.bottom() - self.GAP * (rows - 1)) / rows - head - self.GAP
        for plot in self._plots.values():
            plot.setVisible(room >= self.PLOT_H)

    def _show_text(self, key: str) -> None:
        text, detail = self._text[key]
        self._labels[key].setText(text + detail if self._layout and self._layout[2] else text)
        self._cells[key].setToolTip(f"{self._names[key].text()}：{text}{detail}")

    def restyle(self) -> None:
        for i, (key, *_rest) in enumerate(self.ITEMS):
            self._plots[key].setBackground(theme.current.panel)
            style_plot(self._plots[key].getPlotItem())
            self._plots[key].hideAxis("bottom")
            self._plots[key].hideAxis("left")
            self._curves[key].setPen(pg.mkPen(theme.SERIES[i], width=1.5))

    def tick(self, fps: float | None) -> None:
        s = self.monitor.sample()
        values = {"fps": fps, "cpu": s.cpu, "memory": s.memory, "gpu": s.gpu, "vram": s.vram, "temp": s.gpu_temp}
        extra = {"memory": f"  {s.memory_gb:.1f} GB", "vram": f"  {s.vram_gb:.1f}/{s.vram_total_gb:.0f} GB" if s.vram_gb else ""}
        for key, _name, unit in self.ITEMS:
            v = values[key]
            self._data[key].append(float("nan") if v is None else v)
            self._text[key] = ("—", "") if v is None else (f"{v:.0f}{unit}", extra.get(key, ""))
            self._show_text(key)
            if self.isVisible():
                self._curves[key].setData(list(self._data[key]), connect="finite")


