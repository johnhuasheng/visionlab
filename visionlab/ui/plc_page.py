"""PLC 通信页：连接设置、寄存器映射、实时数值、分拣演示与通信日志。"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QLabel, QLineEdit, QPlainTextEdit, QSpinBox, QSplitter, QVBoxLayout, QWidget)

from ..comm import registers as reg
from ..comm.service import Link, PlcConfig
from ..core.types import FrameResult, Verdict
from . import theme
from .image_view import ImageView
from .widgets import Panel, Section, button, confirm, fill_table, guard_wheel, info, muted, row, table

if TYPE_CHECKING:
    from .main_window import MainWindow

MODES = [("虚拟 PLC（本机模拟）", "virtual"), ("Modbus TCP 设备", "modbus"), ("西门子 S7-1200/1500（预留，未经真机验证）", "s7")]


class SortingView(QWidget):
    """虚拟分拣线。工件位置与去向全部来自虚拟 PLC 的寄存器写入，不自行生成。"""

    def __init__(self, win: MainWindow):
        super().__init__()
        self.session = win.session
        self.setMinimumHeight(170)

    def paintEvent(self, _e) -> None:
        t = theme.current
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(t.canvas))
        plc = self.session.plc.virtual
        w, h = self.width(), self.height()
        if plc is None:
            p.setPen(QColor(t.muted))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "启动虚拟 PLC 后显示分拣过程")
            return
        font = QFont(p.font())
        font.setPixelSize(12)
        p.setFont(font)
        x0, x1, gate = 30.0, w - 130.0, w * 0.6
        y, belt = h * 0.36, 42.0
        chute = h - 40.0
        # 传送带与 NG 滑道
        p.setPen(QPen(QColor(t.border), 1))
        p.setBrush(QColor(t.raised))
        p.drawRect(QRectF(x0, y - belt / 2, x1 - x0, belt))
        p.drawRect(QRectF(gate - belt / 2, y + belt / 2, belt, chute - y - belt / 2))
        pieces = plc.scan()
        now = time.monotonic()
        busy = any(q.lane == "NG" and now - q.entered < plc.TRAVEL_S + 0.4 for q in pieces)
        p.setPen(QPen(QColor(t.ng if busy else t.muted), 4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        pivot = QPointF(gate - belt / 2, y - belt / 2 - 3)
        p.drawLine(pivot, QPointF(gate + belt / 2, y + belt / 2) if busy else QPointF(gate + belt / 2, y - belt / 2 - 3))
        for q in pieces:
            if q.position < 1:
                pos = QPointF(x0 + (gate - x0) * q.position, y)
            else:
                k = min(1.0, (now - q.entered - plc.TRAVEL_S) / plc.LINGER_S)
                pos = QPointF(gate + (x1 - 16 - gate) * k, y) if q.lane == "OK" else QPointF(gate, y + (chute - 18 - y) * k)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(t.ok if q.ok else t.ng))
            p.drawEllipse(pos, 13, 13)
            p.setPen(QColor("#ffffff"))
            p.drawText(QRectF(pos.x() - 14, pos.y() - 14, 28, 28), Qt.AlignmentFlag.AlignCenter, str(q.seq))
        p.setPen(QColor(t.muted))
        p.drawText(QPointF(x0, y - belt / 2 - 10), "相机检测位")
        p.drawText(QPointF(gate + belt / 2 + 8, y - belt / 2 - 10), "分拣挡板")
        p.setPen(QColor(t.ok))
        p.drawText(QPointF(x1 + 12, y + 4), f"合格 {plc.sorted_ok}")
        p.setPen(QColor(t.ng))
        p.drawText(QPointF(gate + belt / 2 + 12, chute - 4), f"不合格 {plc.sorted_ng}")


class PlcPage(QWidget):
    logged = Signal(str, str)

    def __init__(self, win: MainWindow):
        super().__init__(objectName="page")
        self.win, self.session, self.plc = win, win.session, win.session.plc
        self.logged.connect(self._append)
        self.plc.on_log = self.logged.emit

        form = Panel()
        form.setMinimumWidth(320)
        s = Section("连接")
        self.mode = QComboBox()
        for text, value in MODES:
            self.mode.addItem(text, value)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        s.field("设备", self.mode)
        self.host = QLineEdit()
        s.field("IP 地址", self.host)
        self.port = self._spin(1, 65535)
        s.field("端口", self.port)
        self.unit = self._spin(0, 247)
        s.field("站号", self.unit)
        self.db = self._spin(1, 65535)
        s.field("DB 块号", self.db)
        self.slot = self._spin(0, 31)
        s.field("插槽号", self.slot)
        self.timeout = QDoubleSpinBox(minimum=0.1, maximum=30, singleStep=0.1, decimals=1, suffix=" 秒")
        guard_wheel(self.timeout)
        s.field("超时", self.timeout, "超过该时间没有应答即视为断线并自动重连")
        self.pulse = self._spin(10, 5000, " ms")
        s.field("信号保持", self.pulse, "OK/NG 信号置 1 后保持的时间")
        self.start_b = button("启动通信", "link", self._toggle, primary=True)
        s.add(row(self.start_b, 1))
        self.hint = muted()
        s.add(self.hint)
        form.add(s)

        s = Section("写入保护")
        self.write = QCheckBox("允许向真实设备写入")
        self.write.clicked.connect(self._write_clicked)
        s.add(self.write)
        s.add(muted("默认关闭，此时只读取数据、不发送任何控制信号。每次启动通信后都需要重新开启。虚拟 PLC 不受此限制。"))
        form.add(s)

        s = Section("手动测试")
        s.add(row(button("发送 OK", "", lambda: self._test(Verdict.OK)), button("发送 NG", "", lambda: self._test(Verdict.NG)),
                  button("计数清零", "", self.plc.reset_counts), 1))
        form.add(s)

        s = Section("寄存器映射", expanded=False)
        s.add(muted("地址从 0 开始，对应 PLC 手册中的 0xxxx（线圈）与 4xxxx（保持寄存器）编号减 1。修改后重新启动通信生效。"))
        self.map: dict[str, QSpinBox] = {}
        for item in reg.ITEMS:
            self.map[item.key] = self._spin(0, 65535)
            s.field(item.name, self.map[item.key], item.note)
        s.add(row(button("恢复默认", "", lambda: self._fill_map(reg.default_map())), 1))
        form.add(s)

        self.state = QLabel("—")
        self.state.setStyleSheet("font-weight: 600;")
        self.stats = muted("", False)
        head = QWidget(objectName="panel")
        head.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        line = row(QLabel("通信状态"), self.state, self.stats, 1)
        line.setContentsMargins(10, 7, 10, 7)
        head.setLayout(line)

        self.video = ImageView()
        self.video.placeholder = "检测画面。打开“示例3 传送带工件计数与自动分拣”并开始检测，可观察联动"
        self.sorting = SortingView(win)
        self.values = table(["信号", "类型", "地址", "编号", "PLC 中的值", "说明"], 5)
        for c, w in enumerate((92, 80, 50, 60, 84)):
            self.values.setColumnWidth(c, w)
        self.log = QPlainTextEdit(readOnly=True, maximumBlockCount=1000)
        right = QSplitter(Qt.Orientation.Vertical)
        top = QSplitter()
        top.addWidget(self.video)
        top.addWidget(self.sorting)
        top.setSizes([500, 560])
        right.addWidget(top)
        bottom = QSplitter()
        bottom.addWidget(self.values)
        bottom.addWidget(self.log)
        bottom.setSizes([620, 440])
        right.addWidget(bottom)
        right.setSizes([330, 330])
        holder = QWidget()
        box = QVBoxLayout(holder)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        box.addWidget(head)
        box.addWidget(right, 1)
        split = QSplitter()
        split.addWidget(form)
        split.addWidget(holder)
        split.setSizes([330, 1000])
        split.setStretchFactor(1, 1)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(split)

        self._timer = QTimer(self, interval=33)
        self._timer.timeout.connect(self._refresh)
        self._ticks = 0
        self.session.plc_changed.connect(self.reload)
        for when, level, text in list(self.plc.log_lines)[-200:]:
            self._append(level, text, when)
        self.reload()

    @staticmethod
    def _spin(low: int, high: int, suffix: str = "") -> QSpinBox:
        s = QSpinBox(minimum=low, maximum=high, suffix=suffix)
        guard_wheel(s)
        return s

    # —— 设置 ——
    def on_show(self) -> None:
        self._timer.start()

    def hideEvent(self, e) -> None:
        self._timer.stop()
        super().hideEvent(e)

    def shutdown(self) -> None:
        self._timer.stop()
        self.plc.on_log = None

    def show_result(self, result: FrameResult) -> None:
        self.video.set_result(result)

    def reload(self) -> None:
        active = self.plc.config.mode != "off"
        c = self.plc.config if active else PlcConfig.from_dict(self.session.project.plc)
        self._virtual_port, self._real_port = c.virtual_port, c.port
        self.mode.blockSignals(True)
        self.mode.setCurrentIndex(max(0, self.mode.findData(c.mode)))
        self.mode.blockSignals(False)
        self.host.setText(c.host)
        self.unit.setValue(c.unit)
        self.db.setValue(c.db)
        self.slot.setValue(c.slot)
        self.timeout.setValue(c.timeout)
        self.pulse.setValue(c.pulse_ms)
        self._fill_map(c.mapping)
        self._mode_changed()
        for w in (self.mode, self.host, self.port, self.unit, self.db, self.slot, self.timeout, self.pulse, *self.map.values()):
            w.setEnabled(not active)
        if not active:
            self._mode_changed()
        self.start_b.setText("停止通信" if active else "启动通信")
        self.write.setChecked(self.plc.write_enabled)
        self.write.setEnabled(self.plc.is_real)

    def _fill_map(self, mapping: dict[str, int]) -> None:
        for key, spin in self.map.items():
            spin.setValue(mapping[key])

    def _mode_changed(self) -> None:
        mode = self.mode.currentData()
        self.port.setValue(self._virtual_port if mode == "virtual" else self._real_port)
        for w, modes in ((self.host, ("modbus", "s7")), (self.port, ("virtual", "modbus")), (self.unit, ("modbus",)),
                         (self.db, ("s7",)), (self.slot, ("s7",))):
            w.setEnabled(mode in modes)
        self.hint.setText({"virtual": "在本机启动一个真实的 Modbus TCP 服务，内含分拣逻辑，用于在没有设备时验证整条链路。",
                           "modbus": "适用于支持 Modbus TCP 服务器的 PLC、远程 IO 与仪表。连接后默认只读。",
                           "s7": "通过 snap7 访问 DB 块：前 16 字节为位信号，其后为字数据。需关闭 DB 的“优化的块访问”，并允许 PUT/GET。该接口尚未经真机验证。"}[mode])

    def _config(self) -> PlcConfig:
        mode = self.mode.currentData()
        c = PlcConfig(mode=mode, host=self.host.text().strip(), unit=self.unit.value(), timeout=self.timeout.value(),
                      pulse_ms=self.pulse.value(), db=self.db.value(), slot=self.slot.value(),
                      port=self._real_port, virtual_port=self._virtual_port, mapping={k: s.value() for k, s in self.map.items()})
        if mode == "virtual":
            c.virtual_port = self.port.value()
        elif mode == "modbus":
            c.port = self.port.value()
        return c

    def _toggle(self) -> None:
        if self.plc.config.mode != "off":
            self.session.start_plc(PlcConfig(mode="off"))
            return
        config = self._config()
        if config.mode != "virtual" and not config.host:
            info(self, "缺少地址", "请填写设备的 IP 地址。")
            return
        self.session.project.plc = config.to_dict()
        self.session.project.dirty = True
        if error := self.session.start_plc(config):
            self.plc.config = PlcConfig(mode="off")
            self.reload()
            info(self, "无法启动通信", error, True)

    def _write_clicked(self, on: bool) -> None:
        if on and not confirm(self, "允许写入真实设备", f"启用后，检测结果将写入 {self.plc.config.host}，可能驱动现场设备动作。\n\n"
                              "请确认寄存器映射正确，且设备周围没有人员。", "我已确认，启用写入"):
            self.write.setChecked(False)
            return
        self.plc.enable_write(on)

    def _test(self, verdict: Verdict) -> None:
        if self.plc.config.mode == "off":
            info(self, "通信未启动", "请先启动通信。")
        else:
            self.plc.submit(verdict)

    # —— 显示 ——
    def _append(self, level: str, text: str, when: float | None = None) -> None:
        self.log.appendPlainText(f"{time.strftime('%H:%M:%S', time.localtime(when))}  {text}")

    def _refresh(self) -> None:
        self.sorting.update()
        self._ticks += 1
        if self._ticks % 5:
            return
        plc, t = self.plc, theme.current
        self.state.setText(plc.link.value)
        color = {Link.ONLINE: t.ok, Link.LOST: t.ng, Link.CONNECTING: t.unknown, Link.OFF: t.muted}[plc.link]
        self.state.setStyleSheet(f"font-weight: 600; color: {color};")
        self.stats.setText(f"　往返 {plc.last_ms:.1f} ms　已发送 {plc.sent}　错误 {plc.errors}　重连 {plc.reconnects}　拦截 {plc.blocked}"
                           if plc.link is not Link.OFF else "")
        mapping = plc.config.mapping
        rows = []
        for item in reg.ITEMS:
            a = mapping[item.key]
            value = plc.virtual.value(item.key) if plc.virtual else None
            rows.append([item.name, "线圈" if item.area == "coil" else "保持寄存器", a, reg.label(item.key, a), value, item.note])
        fill_table(self.values, rows)
