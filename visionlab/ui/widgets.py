"""通用界面控件。参数控件通过点号路径与会话中的检测方案双向绑定。"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QEvent, QObject, QSize, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QFrame, QHBoxLayout, QHeaderView, QLabel, QLayout, QLineEdit,
    QListWidget, QListWidgetItem, QMessageBox, QPushButton, QScrollArea, QSizePolicy, QSlider, QTableWidget,
    QTableWidgetItem, QToolButton, QVBoxLayout, QWidget)

from . import icons, theme


class _WheelGuard(QObject):
    """滚动面板时不误改参数：控件没有焦点就忽略滚轮。"""

    def eventFilter(self, obj, event) -> bool:
        if event.type() == QEvent.Type.Wheel and not obj.hasFocus():
            event.ignore()
            return True
        return False


_guard = _WheelGuard()


def guard_wheel(widget: QWidget) -> QWidget:
    widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    widget.installEventFilter(_guard)
    return widget


def button(text: str, icon: str = "", slot: Callable | None = None, primary: bool = False, tip: str = "",
           checkable: bool = False) -> QPushButton:
    b = QPushButton(text)
    if icon:
        b.setIcon(icons.icon(icon, theme.current.accent_text if primary else None))
        b.setProperty("iconName", icon)
    if primary:
        b.setObjectName("primary")
    b.setCheckable(checkable)
    b.setToolTip(tip)
    if slot:
        b.clicked.connect(lambda _=False: slot())
    return b


def tool_button(icon: str, tip: str, slot: Callable | None = None, checkable: bool = False) -> QToolButton:
    b = QToolButton()
    b.setIcon(icons.icon(icon))
    b.setProperty("iconName", icon)
    b.setIconSize(QSize(18, 18))
    b.setToolTip(tip)
    b.setAccessibleName(tip)
    b.setCheckable(checkable)
    if slot:
        b.clicked.connect(lambda _=False: slot())
    return b


def muted(text: str = "", wrap: bool = True) -> QLabel:
    label = QLabel(text)
    label.setObjectName("muted")
    label.setWordWrap(wrap)
    return label


def hline() -> QFrame:
    line = QFrame()
    line.setObjectName("line")
    line.setFixedHeight(1)
    return line


def row(*items: QWidget | QLayout | int, spacing: int = 6) -> QHBoxLayout:
    """水平排列；整数表示弹性空白。"""
    box = QHBoxLayout()
    box.setContentsMargins(0, 0, 0, 0)
    box.setSpacing(spacing)
    for item in items:
        if isinstance(item, int):
            box.addStretch(item)
        elif isinstance(item, QLayout):
            box.addLayout(item, 1)
        else:
            box.addWidget(item)
    return box


class Section(QWidget):
    """可折叠的参数分组。"""

    def __init__(self, title: str, expanded: bool = True):
        super().__init__()
        self._head = QToolButton(text=title, checkable=True, checked=expanded)
        self._head.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._head.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._head.setStyleSheet("QToolButton { font-weight: 600; text-align: left; border: 0; padding: 5px 4px; background: transparent; }")
        self._head.toggled.connect(self._toggle)
        self.body = QWidget()
        self.form = QVBoxLayout(self.body)
        self.form.setContentsMargins(10, 2, 8, 10)
        self.form.setSpacing(7)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self._head)
        outer.addWidget(self.body)
        outer.addWidget(hline())
        self._toggle(expanded)

    def _toggle(self, on: bool) -> None:
        self._head.setArrowType(Qt.ArrowType.DownArrow if on else Qt.ArrowType.RightArrow)
        self.body.setVisible(on)

    def add(self, item: QWidget | QLayout) -> None:
        if isinstance(item, QLayout):
            self.form.addLayout(item)
        else:
            self.form.addWidget(item)

    def field(self, label: str, widget: QWidget, tip: str = "") -> QWidget:
        if isinstance(widget, QComboBox):  # 长选项不撑宽面板
            widget.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            widget.setMinimumContentsLength(6)
        text = QLabel(label)
        text.setFixedWidth(84)
        text.setToolTip(tip)
        widget.setToolTip(tip or widget.toolTip())
        box = QHBoxLayout()
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(text)
        box.addWidget(widget, 1)
        self.form.addLayout(box)
        return widget


class Panel(QScrollArea):
    """参数面板基类：垂直排列若干 Section。"""

    def __init__(self) -> None:
        super().__init__()
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inner = QWidget()
        inner.setObjectName("panel")
        self.box = QVBoxLayout(inner)
        self.box.setContentsMargins(4, 4, 4, 4)
        self.box.setSpacing(2)
        self.box.addStretch(1)
        self.setWidget(inner)

    def add(self, widget: QWidget) -> QWidget:
        self.box.insertWidget(self.box.count() - 1, widget)
        return widget


class NumberEdit(QWidget):
    """滑块 + 数值框。"""

    changed = Signal(float)

    def __init__(self, low: float, high: float, step: float = 1, decimals: int = 0, suffix: str = ""):
        super().__init__()
        self._scale = 10**decimals
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(round(low * self._scale), round(high * self._scale))
        self.slider.setSingleStep(max(1, round(step * self._scale)))
        self.spin = QDoubleSpinBox(minimum=low, maximum=high, singleStep=step, decimals=decimals, suffix=suffix)
        self.spin.setFixedWidth(78)
        self.spin.setKeyboardTracking(False)
        guard_wheel(self.slider)
        guard_wheel(self.spin)
        self.setLayout(row(self.slider, self.spin))
        self.layout().setStretch(0, 1)
        self.slider.valueChanged.connect(lambda v: self.spin.setValue(v / self._scale))
        self.spin.valueChanged.connect(self._spin_changed)

    def _spin_changed(self, value: float) -> None:
        self.slider.blockSignals(True)
        self.slider.setValue(round(value * self._scale))
        self.slider.blockSignals(False)
        self.changed.emit(value)

    def value(self) -> float:
        return self.spin.value()

    def setValue(self, value: float) -> None:
        self.spin.setValue(value)


class Binder:
    """把控件绑定到方案参数。reload() 时从方案刷新控件，不触发写回。"""

    def __init__(self, getter: Callable[[str], object], setter: Callable[[str, object], None]):
        self._get, self._set = getter, setter
        self._loaders: list[Callable[[], None]] = []
        self._loading = False

    def _write(self, path: str, value) -> None:
        if not self._loading:
            self._set(path, value)

    def on_reload(self, fn: Callable[[], None]) -> None:
        self._loaders.append(fn)

    def reload(self) -> None:
        self._loading = True
        try:
            for fn in self._loaders:
                fn()
        finally:
            self._loading = False

    @property
    def loading(self) -> bool:
        return self._loading

    def number(self, path: str, low: float, high: float, step: float = 1, decimals: int = 0, suffix: str = "") -> NumberEdit:
        w = NumberEdit(low, high, step, decimals, suffix)
        w.changed.connect(lambda v: self._write(path, v if decimals else int(v)))
        self.on_reload(lambda: w.setValue(float(self._get(path) or 0)))  # type: ignore[arg-type]
        return w

    def check(self, path: str, text: str) -> QCheckBox:
        w = QCheckBox(text)
        w.toggled.connect(lambda v: self._write(path, v))
        self.on_reload(lambda: w.setChecked(bool(self._get(path))))
        return w

    def combo(self, path: str, options: list[tuple[str, object]]) -> QComboBox:
        w = QComboBox()
        guard_wheel(w)
        for text, value in options:
            w.addItem(text, value)
        w.currentIndexChanged.connect(lambda i: self._write(path, w.itemData(i)))
        self.on_reload(lambda: w.setCurrentIndex(max(0, w.findData(self._get(path)))))
        return w

    def text(self, path: str, placeholder: str = "") -> QLineEdit:
        w = QLineEdit(placeholderText=placeholder)
        w.editingFinished.connect(lambda: self._write(path, w.text()))
        self.on_reload(lambda: w.setText(str(self._get(path) or "")))
        return w


def number_widget(kind: str, low: float, high: float, step: float) -> NumberEdit:
    decimals = 0 if kind == "int" else 2 if step < 0.1 else 1
    return NumberEdit(low, high, step, decimals)


class CheckList(QListWidget):
    """多选列表。全部勾选时 value() 返回 None，表示不筛选。"""

    changed = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("flat")
        self.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.itemChanged.connect(lambda _: self.changed.emit())

    def fill(self, items: dict[int, str], checked: list[int] | None) -> None:
        self.blockSignals(True)
        self.clear()
        for key, name in items.items():
            item = QListWidgetItem(name)
            item.setData(Qt.ItemDataRole.UserRole, key)
            on = checked is None or key in checked
            item.setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
            self.addItem(item)
        self.blockSignals(False)

    def set_all(self, on: bool) -> None:
        self.blockSignals(True)
        for i in range(self.count()):
            self.item(i).setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
        self.blockSignals(False)
        self.changed.emit()

    def value(self) -> list[int] | None:
        keys = [self.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.count())
                if self.item(i).checkState() == Qt.CheckState.Checked]
        return None if len(keys) == self.count() else keys


def table(headers: list[str], stretch: int = -1, editable: bool = False) -> QTableWidget:
    t = QTableWidget(0, len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.verticalHeader().hide()
    t.verticalHeader().setDefaultSectionSize(26)
    t.setAlternatingRowColors(True)
    t.setShowGrid(False)
    t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    if not editable:
        t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    head = t.horizontalHeader()
    head.setHighlightSections(False)
    head.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    head.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
    head.setSectionResizeMode(stretch if stretch >= 0 else len(headers) - 1, QHeaderView.ResizeMode.Stretch)
    return t


def fill_table(t: QTableWidget, rows: list[list], colors: dict[tuple[int, int], str] | None = None) -> None:
    """整表填充；rows 中的 None 显示为“—”。"""
    from PySide6.QtGui import QColor

    t.setUpdatesEnabled(False)
    t.blockSignals(True)
    t.setRowCount(len(rows))
    for r, values in enumerate(rows):
        for c, value in enumerate(values):
            item = QTableWidgetItem("—" if value is None else str(value))
            if colors and (color := colors.get((r, c))):
                item.setForeground(QColor(color))
            t.setItem(r, c, item)
    t.blockSignals(False)
    t.setUpdatesEnabled(True)


def confirm(parent: QWidget, title: str, text: str, yes: str = "确定") -> bool:
    box = QMessageBox(QMessageBox.Icon.Question, title, text, parent=parent)
    ok = box.addButton(yes, QMessageBox.ButtonRole.AcceptRole)
    box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
    box.exec()
    return box.clickedButton() is ok


def info(parent: QWidget, title: str, text: str, warning: bool = False) -> None:
    box = QMessageBox(QMessageBox.Icon.Warning if warning else QMessageBox.Icon.Information, title, text, parent=parent)
    box.addButton("知道了", QMessageBox.ButtonRole.AcceptRole)
    box.exec()
