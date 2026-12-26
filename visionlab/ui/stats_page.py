"""数据统计页：筛选、汇总、图表、记录查询与导出。全部数据来自检测数据库。"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QDate, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox, QDateEdit, QFileDialog, QGridLayout, QLabel, QMenu, QScrollArea, QSplitter, QTabWidget, QToolButton, QVBoxLayout, QWidget)

from ..core import paths
from ..core.imgio import imread
from ..core.log import log, op_log
from ..data import export
from ..data.database import Query
from ..pipeline.scheme import MODES
from . import icons, theme
from .docks import style_plot
from .image_view import ImageView
from .widgets import button, fill_table, info, muted, row, table, tool_button

if TYPE_CHECKING:
    from .main_window import MainWindow

PAGE = 200
PERIODS = [("今日", 0), ("最近 7 天", 6), ("最近 30 天", 29), ("自定义", None), ("全部", -1)]
# 图表颜色：红绿对色觉障碍者难以区分，故合格用蓝色
CHART = {"ok": ("#4a90e2", "合格"), "ng": ("#d9534f", "不合格"), "unknown": ("#8d939c", "无法判断")}


def buckets(q: Query, by: str, rows: list[dict]) -> list[dict]:
    """补齐没有记录的时间段，避免图表把相隔很久的数据画成相邻。"""
    if not rows:
        return []
    fmt = "%Y-%m-%d %H" if by == "hour" else "%Y-%m-%d"
    step = timedelta(hours=1) if by == "hour" else timedelta(days=1)
    have = {r["bucket"]: r for r in rows}
    t, end = datetime.strptime(rows[0]["bucket"], fmt), datetime.strptime(rows[-1]["bucket"], fmt)
    out = []
    while t <= end:
        key = t.strftime(fmt)
        out.append(have.get(key, {"bucket": key, "ok": 0, "ng": 0, "unknown": 0}))
        t += step
    return out


class Chart(pg.PlotWidget):
    """带悬停提示的图表。hint(x, y) 返回提示文字，空字符串表示不显示。"""

    def __init__(self, title: str):
        super().__init__()
        self.title = title
        self.hint: Callable[[float, float], str] = lambda _x, _y: ""
        self.setMouseEnabled(False, False)
        self.setMinimumHeight(86)
        self.scene().sigMouseMoved.connect(self._hover)

    def _hover(self, pos) -> None:
        box = self.getViewBox()
        inside = box.sceneBoundingRect().contains(pos)
        p = box.mapSceneToView(pos) if inside else None
        self.setToolTip(self.hint(p.x(), p.y()) if p is not None else "")

    def restyle(self) -> None:
        self.setBackground(theme.current.panel)
        style_plot(self.getPlotItem())


class StatsPage(QWidget):
    exported = Signal(str, str)  # 成功说明, 错误说明

    def __init__(self, win: MainWindow):
        super().__init__(objectName="page")
        self.win, self.db = win, win.session.db
        self.rows: list[dict] = []
        self.offset = 0
        self._dirty = True
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="export")
        self.exported.connect(self._exported)

        self.period = QComboBox()
        for text, days in PERIODS:
            self.period.addItem(text, days)
        self.start, self.end = QDateEdit(QDate.currentDate()), QDateEdit(QDate.currentDate())
        for w in (self.start, self.end):
            w.setCalendarPopup(True)
            w.setDisplayFormat("yyyy-MM-dd")
            w.setEnabled(False)
        self.product, self.verdict, self.project = QComboBox(), QComboBox(), QComboBox()
        self.product.setMinimumWidth(130)
        self.project.setMinimumWidth(150)
        for text, value in (("全部结果", ""), ("OK 合格", "OK"), ("NG 不合格", "NG"), ("UNKNOWN 无法判断", "UNKNOWN")):
            self.verdict.addItem(text, value)
        self.period.activated.connect(self._period_changed)
        for w in (self.product, self.verdict, self.project):
            w.activated.connect(lambda _=0: self.refresh())
        for w in (self.start, self.end):
            w.dateChanged.connect(lambda _=None: self.period.currentData() is None and self.refresh())
        export_b = QToolButton(text="导出", icon=icons.icon("export"), toolButtonStyle=Qt.ToolButtonStyle.ToolButtonTextBesideIcon,
                               popupMode=QToolButton.ToolButtonPopupMode.InstantPopup)
        export_b.setProperty("iconName", "export")
        menu = QMenu(export_b)
        menu.addAction("Excel 工作簿…", lambda: self._save("检测记录", "xlsx", export.export_excel))
        menu.addAction("CSV 表格…", lambda: self._save("检测记录", "csv", export.export_csv))
        menu.addAction("PDF 报告…", lambda: self._save("质量检测报告", "pdf", export.export_pdf))
        menu.addAction("标注图片…", self._save_images)
        menu.addAction("计数明细（Excel）…", lambda: self._save("计数明细", "xlsx", lambda p, db, q: export.export_counts(p, db, q.start, q.end)))
        export_b.setMenu(menu)
        bar = QWidget(objectName="panel")
        bar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        line = row(self.period, self.start, QLabel("至"), self.end, self.project, self.product, self.verdict,
                   button("刷新", "refresh", self.refresh), export_b, 1)
        line.setContentsMargins(8, 6, 8, 6)
        bar.setLayout(line)

        self.figures: dict[str, QLabel] = {}
        summary = QWidget(objectName="panel")
        summary.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        grid = QGridLayout(summary)
        grid.setContentsMargins(14, 8, 14, 8)
        for c, (key, name) in enumerate((("total", "检测总数"), ("ok", "合格"), ("ng", "不合格"), ("unknown", "无法判断"), ("rate", "合格率"),
                                         ("hourly", "平均每小时产量"), ("avg", "平均耗时"), ("counted", "过线计数"))):
            value = QLabel("—")
            value.setStyleSheet("font-size: 15pt; font-weight: 600;")
            self.figures[key] = value
            grid.addWidget(muted(name, False), 0, c)
            grid.addWidget(value, 1, c)
            grid.setColumnStretch(c, 1)

        self.trend = Chart("产量")
        self.rate = Chart("合格率")
        self.defects = Chart("缺陷")
        self.trend_title, self.defect_title = QLabel(), QLabel("缺陷占比")
        self.legend = QLabel(textFormat=Qt.TextFormat.RichText)
        left = QWidget(objectName="panel")
        left.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        box = QVBoxLayout(left)
        box.setContentsMargins(10, 6, 6, 4)
        box.setSpacing(2)
        box.addLayout(row(self.trend_title, 1, self.legend))
        box.addWidget(self.trend, 3)
        box.addWidget(QLabel("合格率趋势（%）"))
        box.addWidget(self.rate, 2)
        right = QWidget(objectName="panel")
        right.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        box = QVBoxLayout(right)
        box.setContentsMargins(10, 6, 6, 4)
        box.addWidget(self.defect_title)
        box.addWidget(self.defects, 1)
        charts = QSplitter()
        charts.addWidget(left)
        charts.addWidget(right)
        charts.setSizes([760, 420])

        self.records = table(["编号", "时间", "型号", "类型", "结果", "耗时(ms)", "缺陷", "说明"], 7)
        for c, w in enumerate((56, 142, 120, 72, 76, 70, 110)):
            self.records.setColumnWidth(c, w)
        self.records.itemSelectionChanged.connect(self._select)
        self.page_label = muted("", False)
        self.prev = tool_button("prev", "上一页", lambda: self._turn(-PAGE))
        self.next = tool_button("next", "下一页", lambda: self._turn(PAGE))
        holder = QWidget()
        box = QVBoxLayout(holder)
        box.setContentsMargins(0, 0, 0, 2)
        box.addWidget(self.records, 1)
        box.addLayout(row(1, self.page_label, self.prev, self.next))
        self.counts = table(["时间", "项目", "计数器", "方向", "类别", "目标编号"], 1)
        self.counts.setColumnWidth(0, 160)
        tabs = QTabWidget()
        tabs.addTab(holder, "检测记录")
        tabs.addTab(self.counts, "计数记录")
        self.image = ImageView()
        self.image.placeholder = "选择一条记录查看图片"
        self.detail = QLabel(wordWrap=True, alignment=Qt.AlignmentFlag.AlignTop)
        self.detail.setContentsMargins(8, 4, 8, 4)
        self.detail.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        side = QSplitter(Qt.Orientation.Vertical)
        side.addWidget(self.image)
        scroll = QScrollArea(widgetResizable=True)
        scroll.setWidget(self.detail)
        side.addWidget(scroll)
        side.setSizes([260, 90])
        bottom = QSplitter()
        bottom.addWidget(tabs)
        bottom.addWidget(side)
        bottom.setSizes([860, 380])
        body = QSplitter(Qt.Orientation.Vertical)
        body.addWidget(charts)
        body.addWidget(bottom)
        body.setSizes([330, 300])
        body.setCollapsible(0, False)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(1)
        outer.addWidget(bar)
        outer.addWidget(summary)
        outer.addWidget(body, 1)

        self._timer = QTimer(self, interval=2000)  # 检测过程中定时刷新，避免逐条查询
        self._timer.timeout.connect(lambda: self._dirty and self.refresh(keep=True))
        win.session.record_added.connect(self._mark)
        win.session.verdict_event.connect(self._mark)
        self.restyle()

    # —— 生命周期 ——
    def _mark(self, *_args) -> None:
        self._dirty = True

    def on_show(self) -> None:
        self._timer.start()
        self.refresh()

    def hideEvent(self, e) -> None:
        self._timer.stop()
        super().hideEvent(e)

    def shutdown(self) -> None:
        self._timer.stop()
        self._pool.shutdown(wait=True)

    def restyle(self) -> None:
        for c in (self.trend, self.rate, self.defects):
            c.restyle()
        self.legend.setText("　".join(f'<span style="color:{c}">■</span> {name}' for c, name in CHART.values()))
        if self.isVisible():
            self.refresh(keep=True)

    # —— 查询 ——
    def query(self) -> Query:
        days = self.period.currentData()
        q = Query(product=self.product.currentData() or "", verdict=self.verdict.currentData(), project=self.project.currentData() or "")
        if days == -1:
            return q
        if days is None:
            a, b = self.start.date().toPython(), self.end.date().toPython()
            first, last = min(a, b), max(a, b)
        else:
            last = datetime.now().date()
            first = last - timedelta(days=days)
        q.start = datetime(first.year, first.month, first.day)
        q.end = datetime(last.year, last.month, last.day) + timedelta(days=1)
        return q

    def _period_changed(self) -> None:
        custom = self.period.currentData() is None
        self.start.setEnabled(custom)
        self.end.setEnabled(custom)
        self.refresh()

    @staticmethod
    def _options(combo: QComboBox, title: str, values: list[str]) -> None:
        current = combo.currentData() or ""
        combo.clear()
        combo.addItem(title, "")
        for v in values:
            combo.addItem(v, v)
        combo.setCurrentIndex(max(0, combo.findData(current)))

    def refresh(self, keep: bool = False) -> None:
        self._dirty = False
        self._options(self.product, "全部型号", self.db.products())
        self._options(self.project, "全部项目", self.db.projects())
        q = self.query()
        if not keep:
            self.offset = 0
        s = self.db.summary(q)
        by = "hour" if q.start and q.end and (q.end - q.start).days <= 2 else "day"
        rows = self.db.trend(q, by)
        hours = self.db.active_hours(q)
        events = self.db.counts(q.start, q.end, q.project)
        text = {"total": s["total"], "ok": s["ok"], "ng": s["ng"], "unknown": s["unknown"],
                "rate": "—" if s["rate"] is None else f"{s['rate']:.1%}", "hourly": f"{s['total'] / hours:.0f} 件" if hours else "—",
                "avg": "—" if s["avg_ms"] is None else f"{s['avg_ms']:.1f} ms", "counted": sum(e["direction"] in ("正向", "反向") for e in events)}
        for key, value in text.items():
            self.figures[key].setText(str(value))
        self._draw_trend(buckets(q, by, rows), by)
        self._draw_defects(self.db.defect_counts(q))
        self._fill(q, s["total"])
        fill_table(self.counts, [[e["time"][:19], e["project"], e["counter"], e["direction"], e["label"], e["track_id"]] for e in events[-500:][::-1]])

    def _draw_trend(self, data: list[dict], by: str) -> None:
        self.trend_title.setText("每小时产量（件）" if by == "hour" else "每日产量（件）")
        for c in (self.trend, self.rate):
            c.clear()
        x = np.arange(len(data))
        labels = [d["bucket"][11:] + ":00" if by == "hour" else d["bucket"][5:] for d in data]
        step = max(1, len(data) // 12 + (len(data) % 12 > 0))
        ticks = [[(int(i), labels[i]) for i in range(0, len(data), step)]]
        base = np.zeros(len(data))
        for key, (color, _name) in CHART.items():
            h = np.array([d[key] for d in data], float)
            if h.sum():
                self.trend.addItem(pg.BarGraphItem(x=x, y0=base, height=h, width=0.6, brush=color, pen=pg.mkPen(theme.current.panel, width=2)))
            base += h
        judged = np.array([d["ok"] + d["ng"] for d in data], float)
        with np.errstate(divide="ignore", invalid="ignore"):
            rate = np.where(judged > 0, np.array([d["ok"] for d in data], float) / judged * 100, np.nan)
        if np.isfinite(rate).any():
            self.rate.plot(x, rate, connect="finite", pen=pg.mkPen(CHART["ok"][0], width=2), symbol="o", symbolSize=7,
                           symbolBrush=CHART["ok"][0], symbolPen=pg.mkPen(theme.current.panel, width=1.5))
        self.rate.setYRange(0, 100, padding=0.06)
        self.rate.getAxis("left").setTicks([[(v, str(v)) for v in (0, 50, 100)]])
        self.trend.getAxis("left").setTickSpacing(major=max(1, int(np.ceil(base.max() / 4))) if len(base) else 1, minor=1000000)
        self.trend.setYRange(0, max(1, base.max() if len(base) else 1), padding=0.05)
        for c in (self.trend, self.rate):
            c.getAxis("bottom").setTicks(ticks)
            c.getAxis("bottom").setHeight(24)
            c.getAxis("left").setWidth(38)
            c.setXRange(-0.6, max(5, len(data)) - 0.4, padding=0)

        def hint(px: float, _y: float) -> str:
            i = round(px)
            if not 0 <= i < len(data):
                return ""
            d, r = data[i], rate[i]
            return f"{d['bucket']}{' 时' if by == 'hour' else ''}\n" + "\n".join(f"{CHART[k][1]}：{d[k]}" for k in CHART) + \
                ("" if np.isnan(r) else f"\n合格率：{r:.1f}%")

        self.trend.hint = self.rate.hint = hint

    def _draw_defects(self, items: list[tuple[str, int]]) -> None:
        self.defects.clear()
        total = sum(n for _, n in items)
        shown = items[:8]
        if len(items) > 8:
            shown = [*items[:7], ("其他", sum(n for _, n in items[7:]))]
        self.defect_title.setText(f"缺陷占比（共 {total} 处）" if total else "缺陷占比（没有缺陷记录）")
        y = np.arange(len(shown))[::-1]
        top = max((n for _, n in shown), default=1)
        if shown:
            self.defects.addItem(pg.BarGraphItem(x0=0, y=y, width=np.array([n for _, n in shown], float), height=0.55, brush=CHART["ng"][0], pen=None))
        for yi, (_name, n) in zip(y, shown, strict=True):
            label = pg.TextItem(f"{n}（{n / total:.0%}）", color=theme.current.text, anchor=(0, 0.5))
            label.setPos(n + top * 0.02, yi)
            self.defects.addItem(label)
        self.defects.getAxis("left").setTicks([[(int(yi), name) for yi, (name, _n) in zip(y, shown, strict=True)]])
        self.defects.getAxis("left").setWidth(76)
        self.defects.hideAxis("bottom")
        self.defects.showGrid(x=False, y=False)
        self.defects.setXRange(0, top * 1.4, padding=0)
        self.defects.setYRange(-0.6, max(4, len(shown)) - 0.4, padding=0)
        self.defects.hint = lambda _x, py: next((f"{shown[i][0]}：{shown[i][1]} 处" for i, yi in enumerate(y) if abs(yi - py) < 0.4), "")

    def _fill(self, q: Query, total: int) -> None:
        self.offset = min(self.offset, max(0, (total - 1) // PAGE * PAGE))
        selected = self._current_id()
        self.rows = self.db.records(q, PAGE, self.offset)
        lines, colors = [], {}
        for i, r in enumerate(self.rows):
            checks = [c for c in r["detail"].get("checks", []) if c["verdict"] != "OK"] or r["detail"].get("checks", [])
            lines.append([r["id"], r["time"][:19], r["product"], MODES.get(r["mode"], r["mode"]), r["verdict"], f"{r['duration_ms']:.1f}",
                          "、".join(d["kind"] for d in r["defects"]), "；".join(f"{c['name']} {c['detail']}" for c in checks)])
            colors[(i, 4)] = theme.verdict_color(r["verdict"])
        fill_table(self.records, lines, colors)
        if selected is not None and (i := next((i for i, r in enumerate(self.rows) if r["id"] == selected), -1)) >= 0:
            self.records.blockSignals(True)
            self.records.selectRow(i)
            self.records.blockSignals(False)
        last = min(total, self.offset + PAGE)
        self.page_label.setText(f"{self.offset + 1 if total else 0}–{last}，共 {total} 条")
        self.prev.setEnabled(self.offset > 0)
        self.next.setEnabled(last < total)

    def _turn(self, delta: int) -> None:
        self.offset = max(0, self.offset + delta)
        self.refresh(keep=True)

    def _current_id(self) -> int | None:
        i = self.records.currentRow()
        return self.rows[i]["id"] if self.records.selectedItems() and 0 <= i < len(self.rows) else None

    def _select(self) -> None:
        i = self.records.currentRow()
        if not self.records.selectedItems() or i >= len(self.rows):
            return
        r = self.rows[i]
        image = imread(r["annotated"]) if r["annotated"] and Path(r["annotated"]).exists() else None
        self.image.placeholder = "该记录没有保存图片" if not r["annotated"] else "图片文件已被移动或删除"
        self.image.set_image(image)
        lines = [f"#{r['id']}　{r['time'][:19]}　{r['verdict']}", f"项目：{r['project']}　来源：{r['source']}"]
        lines += [f"{c['name']}：{c['verdict']} {c['detail']}" for c in r["detail"].get("checks", [])]
        if r["measurements"]:
            lines.append("测量：" + "，".join(f"{m['name']} {m['value']:.3f} {m['unit']}" for m in r["measurements"]))
        if texts := r["detail"].get("texts"):
            lines.append("识别：" + " | ".join(t["text"] for t in texts))
        self.detail.setText("\n".join(lines))

    # —— 导出 ——
    def _save(self, name: str, suffix: str, fn: Callable) -> None:
        default = paths.sub("exports") / f"{name}_{datetime.now():%Y%m%d_%H%M%S}.{suffix}"
        path, _ = QFileDialog.getSaveFileName(self, "导出", str(default), f"{suffix.upper()} 文件 (*.{suffix})")
        if path:
            self._run(lambda: (fn(Path(path), self.db, self.query_copy), f"已导出：{path}")[1])

    def _save_images(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择导出文件夹", str(paths.sub("exports")))
        if folder:
            def work() -> str:
                done, missing = export.export_images(Path(folder), self.db, self.query_copy)
                return f"已导出 {done} 张标注图片" + (f"，{missing} 张原文件已不存在" if missing else "") + f"：{folder}"

            self._run(work)

    def _run(self, fn: Callable[[], str]) -> None:
        self.query_copy = self.query()
        self.win.toast("正在导出…")

        def work() -> None:
            try:
                self.exported.emit(fn(), "")
            except PermissionError:
                self.exported.emit("", "文件被占用，请先关闭正在打开它的程序（例如 Excel）。")
            except Exception as exc:
                log.exception("导出失败")
                self.exported.emit("", f"导出失败：{exc}")

        self._pool.submit(work)

    def _exported(self, text: str, error: str) -> None:
        if error:
            info(self, "导出失败", error, True)
        else:
            op_log.info("%s", text)
            self.win.toast(text)
