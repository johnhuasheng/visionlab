"""主窗口：菜单、工具栏、停靠面板、中央视频区与各功能页。"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PySide6.QtCore import QByteArray, QSize, Qt, QTimer, QUrl
from PySide6.QtGui import QAction, QDesktopServices, QKeySequence
from PySide6.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QInputDialog, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMenu,
    QSizePolicy, QSlider, QStackedWidget, QTabWidget, QToolBar, QToolButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from .. import APP_TITLE, __version__
from ..capture.sources import CameraSource
from ..capture.worker import State
from ..core import paths
from ..core.imgio import IMAGE_SUFFIXES, VIDEO_SUFFIXES
from ..core.log import log, op_log
from ..core.settings import Settings
from ..core.types import FrameResult
from ..data.database import Database, Query
from ..pipeline.scheme import MODES
from ..project.project import Project, ProjectError
from . import icons, theme
from .dialogs import CalibrationDialog, CameraDialog, EnvDialog, RtspDialog, SettingsDialog
from .docks import Dock, LogPanel, MonitorPanel, ResultPanel
from .image_view import ImageView
from .panels import PANELS, ModePanel
from .session import Session
from .widgets import NumberEdit, Section, button, confirm, info, muted, row, tool_button

MODE_ICONS = {"detect": "detect", "defect": "defect", "measure": "measure", "track": "track", "ocr": "ocr", "flow": "flow"}
VIDEO_FILTER = "视频 (" + " ".join(f"*{s}" for s in sorted(VIDEO_SUFFIXES)) + ")"
IMAGE_FILTER = "图片 (" + " ".join(f"*{s}" for s in sorted(IMAGE_SUFFIXES)) + ")"


class LivePage(QWidget):
    """中央视频区与播放控制条。"""

    def __init__(self, win: MainWindow):
        super().__init__()
        self.win = win
        self.view = ImageView()
        self.view.placeholder = "请从工具栏打开相机、视频、图片或 RTSP 视频流"
        self.position = QLabel("—")
        self.position.setMinimumWidth(130)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setEnabled(False)
        self.slider.sliderReleased.connect(lambda: win.session.seek(self.slider.value()))
        self.slider.actionTriggered.connect(self._slider_action)
        self.speed = QComboBox()
        for v in (0.25, 0.5, 1.0, 2.0, 4.0):
            self.speed.addItem(f"{v:g}×", v)
        self.speed.setCurrentIndex(2)
        self.speed.setToolTip("播放速度")
        self.speed.currentIndexChanged.connect(self._set_speed)
        self.play = tool_button("play", "播放或暂停（空格键在手动触发模式下用于触发）", win.session.toggle_pause)
        self.step = tool_button("step", "前进一帧（→）", win.step_frame)
        self.pixel = muted("", False)
        self.pixel.setMinimumWidth(210)
        self.view.hovered.connect(lambda x, y, t: self.pixel.setText(f"({x}, {y})  {t}"))
        bar = row(self.play, self.step, self.slider, self.position, self.speed, self.pixel)
        bar.setContentsMargins(8, 4, 8, 4)
        bar.setStretch(2, 1)
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        box.addWidget(self.view, 1)
        self.bar = QWidget(objectName="panel")
        self.bar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.bar.setLayout(bar)
        box.addWidget(self.bar)

    def _slider_action(self, action: int) -> None:
        if action != QSlider.SliderAction.SliderMove.value:
            self.win.session.seek(self.slider.sliderPosition())

    def _set_speed(self) -> None:
        if self.win.session.capture:
            self.win.session.capture.speed = self.speed.currentData()

    def source_changed(self) -> None:
        source = self.win.session.source
        self.slider.setEnabled(bool(source and source.seekable))
        self.speed.setEnabled(bool(source and source.kind == "video"))
        self._set_speed()
        if source is None:
            self.view.set_result(None)
            self.view.hud = []
            self.position.setText("—")

    def show_position(self, result: FrameResult) -> None:
        source = self.win.session.source
        if source is None:
            return
        if not source.seekable:
            self.position.setText(f"帧 {result.frame.index + 1}")
            return
        if self.slider.maximum() != source.count - 1:
            self.slider.setRange(0, max(0, source.count - 1))
        if not self.slider.isSliderDown():
            self.slider.setValue(result.frame.index)
        if source.kind == "video":
            sec = result.frame.index / source.fps
            self.position.setText(f"{int(sec // 60):02d}:{sec % 60:04.1f}  {result.frame.index + 1}/{source.count}")
        else:
            self.position.setText(f"{result.frame.index + 1}/{source.count}")


class MainWindow(QMainWindow):
    def __init__(self, settings: Settings, db: Database):
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        self.resize(1520, 900)
        self.setMinimumSize(1000, 640)
        self.setDockOptions(QMainWindow.DockOption.AnimatedDocks | QMainWindow.DockOption.AllowNestedDocks | QMainWindow.DockOption.AllowTabbedDocks)
        self.session = Session(settings, db)
        self.actions_: dict[str, QAction] = {}
        self._pick_callback: Callable[[list], None] | None = None
        self._frames = 0
        self._shown_at = time.perf_counter()
        self._batch: dict | None = None
        self._last_event: dict | None = None
        self._default_state: QByteArray | None = None
        self._focus_state: QByteArray | None = None

        self.live = LivePage(self)
        self.view = self.live.view
        self.view.drawn.connect(self._picked)
        self.view.cancelled.connect(self._pick_done)
        self.stack = QStackedWidget()
        self.stack.addWidget(self.live)
        self.setCentralWidget(self.stack)
        self.pages: dict[str, QWidget] = {"live": self.live}
        self.page_factories: dict[str, tuple[str, str, Callable[[], QWidget]]] = {}
        self._register_pages()

        self._build_actions()
        self._build_docks()
        self._build_menus()
        self._build_toolbar()
        self._build_status()
        self._connect()
        self._default_state = self.saveState()
        self._restore_layout()

        self._ui_timer = QTimer(self, interval=16)
        self._ui_timer.timeout.connect(self._refresh)
        self._ui_timer.start()
        self._slow_timer = QTimer(self, interval=1000)
        self._slow_timer.timeout.connect(self._tick)
        self._slow_timer.start()
        self._autosave = QTimer(self)
        self._autosave.timeout.connect(self._auto_save)
        self.apply_settings(initial=True)
        self.session.scheme_changed.emit()

    # —— 页面 ——
    def _register_pages(self) -> None:
        """功能页首次打开时才创建，缩短启动时间。"""

        def dataset() -> QWidget:
            from .annotate import DatasetPage

            return DatasetPage(self)

        def train() -> QWidget:
            from .train_page import TrainPage

            return TrainPage(self)

        def models() -> QWidget:
            from .train_page import ModelsPage

            return ModelsPage(self)

        def flow() -> QWidget:
            from .flow_page import FlowPage

            return FlowPage(self)

        def plc() -> QWidget:
            from .plc_page import PlcPage

            return PlcPage(self)

        def stats() -> QWidget:
            from .stats_page import StatsPage

            return StatsPage(self)

        self.page_factories = {"flow": ("流程编辑", "flow", flow), "plc": ("PLC 通信", "plc", plc),
                               "dataset": ("数据标注", "label", dataset), "train": ("模型训练", "train", train),
                               "models": ("模型管理", "models", models), "stats": ("数据统计", "stats", stats)}

    def show_page(self, name: str) -> None:
        if name not in self.pages:
            _title, _icon, factory = self.page_factories[name]
            page = factory()
            self.pages[name] = page
            self.stack.addWidget(page)
        self.stack.setCurrentWidget(self.pages[name])
        live = name == "live"
        for dock in (self.param_dock, self.result_dock):
            dock.setVisible(live)
        self._select_nav(self.session.mode if live and self.session.mode != "flow" else "flow" if live else name)
        if hasattr(self.pages[name], "on_show"):
            self.pages[name].on_show()  # type: ignore[attr-defined]

    def set_mode(self, mode: str) -> None:
        self.show_page("live")
        self.session.set_mode(mode)
        self._mode_changed()

    def _mode_changed(self) -> None:
        mode = self.session.mode
        self.params.setCurrentWidget(self.panels[mode])
        self.param_title.setText(MODES[mode])
        if self.stack.currentWidget() is self.live:
            self._select_nav("flow" if mode == "flow" and "flow" in self.page_factories else mode)

    # —— 动作 ——
    def _action(self, key: str, text: str, icon: str = "", slot: Callable | None = None, shortcut: str = "",
                checkable: bool = False, tip: str = "") -> QAction:
        a = QAction(text, self)
        if icon:
            a.setIcon(icons.icon(icon))
            a.setProperty("iconName", icon)
        if shortcut:
            a.setShortcut(QKeySequence(shortcut))
        a.setToolTip((tip or text.rstrip("…")) + (f"（{shortcut}）" if shortcut else ""))
        a.setCheckable(checkable)
        if slot:
            a.triggered.connect(lambda checked=False: slot(checked) if checkable else slot())
        self.actions_[key] = a
        return a

    def _build_actions(self) -> None:
        a = self._action
        a("new", "新建项目…", "new", self.new_project, "Ctrl+N")
        a("open", "打开项目…", "open", self.open_project, "Ctrl+O")
        a("save", "保存项目", "save", self.save_project, "Ctrl+S")
        a("save_as", "项目另存为…", "", self.save_project_as, "Ctrl+Shift+S")
        a("quit", "退出", "", self.close, "Alt+F4")
        a("camera", "打开相机…", "camera", self.open_camera, "Ctrl+1")
        a("video", "打开视频…", "video", self.open_video, "Ctrl+2")
        a("image", "打开图片…", "image", self.open_images, "Ctrl+3")
        a("folder", "打开图片文件夹…", "folder", self.open_folder, "Ctrl+4")
        a("rtsp", "打开 RTSP 视频流…", "stream", self.open_rtsp, "Ctrl+5")
        a("close_source", "关闭图像来源", "", self.session.close_source)
        a("run", "开始检测", "inspect", self.toggle_analysis, "F5", True)
        a("batch", "批量检测文件夹…", "folder", self.batch_folder, "F6")
        a("trigger", "手动触发一次", "", self.session.trigger, "Space")
        a("snapshot", "拍照", "snapshot", self.take_snapshot, "F8", tip="保存当前画面")
        a("record", "录像", "record", self.toggle_record, "F9", True, "开始或停止录像")
        a("fit", "适应窗口", "fit", self.view.fit, "Ctrl+0")
        a("one", "实际大小", "one", self.view.actual_size, "Ctrl+9")
        a("compare", "原图对比", "compare", self.view.set_compare, "F7", True, "左右对比原始图像与处理结果")
        a("overlay", "显示标注", "", self._toggle_overlay, "Ctrl+H", True).setChecked(True)
        a("focus", "全屏检测", "fullscreen", self.toggle_focus, "F11", True, "隐藏所有面板，全屏显示画面")
        a("theme", "切换深浅主题", "theme", self.toggle_theme)
        a("reset_layout", "恢复默认布局", "", self.reset_layout)
        a("calibration", "相机标定…", "calib", self.open_calibration)
        a("camera_control", "相机参数…", "camera", self.open_camera_control)
        a("settings", "软件设置…", "settings", lambda: SettingsDialog(self).exec(), "Ctrl+,")
        a("env", "运行环境…", "monitor", lambda: EnvDialog(self).exec())
        a("open_logs", "打开日志文件夹", "", lambda: self._open_path(paths.logs_dir()))
        a("open_data", "打开数据文件夹", "", lambda: self._open_path(paths.home()))
        a("manual", "使用说明书", "help", self.open_manual, "F1")
        a("about", "关于", "", self.about)

    def _build_menus(self) -> None:
        def menu(title: str, items: list) -> QMenu:
            m = self.menuBar().addMenu(title)
            for item in items:
                if item is None:
                    m.addSeparator()
                elif isinstance(item, QAction):
                    m.addAction(item)
                elif isinstance(item, QMenu):
                    m.addMenu(item)
                else:
                    m.addAction(self.actions_[item])
            return m

        self.recent_menu = QMenu("最近使用的项目", self)
        self.recent_menu.aboutToShow.connect(self._fill_recent)
        self.demo_menu = QMenu("示例项目", self)
        self._fill_demos()
        menu("文件(&F)", ["new", "open", self.recent_menu, self.demo_menu, None, "save", "save_as", None, "quit"])
        menu("采集(&C)", ["camera", "video", "image", "folder", "rtsp", "close_source", None, "camera_control", None, "snapshot", "record"])
        menu("检测(&D)", ["run", "trigger", "batch", None, *self.mode_actions()])
        menu("视图(&V)", ["fit", "one", "compare", "overlay", None, *[d.toggleViewAction() for d in self.docks], None, "focus", "theme",
                          "reset_layout"])
        menu("工具(&T)", ["calibration", None, *self.page_actions(), None, "env", "settings"])
        menu("帮助(&H)", ["manual", "open_logs", "open_data", None, "about"])

    def mode_actions(self) -> list[QAction]:
        return [self._action(f"mode_{m}", name, MODE_ICONS[m], lambda m=m: self.set_mode(m)) for m, name in MODES.items() if m != "flow"]

    def page_actions(self) -> list[QAction]:
        return [self._action(f"page_{k}", t, i, lambda k=k: self.show_page(k)) for k, (t, i, _f) in self.page_factories.items()]

    def _fill_demos(self) -> None:
        from ..demos.projects import DEMOS

        for key, (title, _fn) in DEMOS.items():
            self.demo_menu.addAction(title, lambda k=key: self.open_demo(k))

    def _build_toolbar(self) -> None:
        bar = QToolBar("主工具栏", objectName="mainToolbar")
        bar.setIconSize(QSize(20, 20))
        bar.setMovable(False)
        bar.setContextMenuPolicy(Qt.ContextMenuPolicy.PreventContextMenu)
        self.addToolBar(bar)
        self.toolbar = bar
        for key in ("new", "open", "save", None, "camera", "video", "image", "folder", "rtsp", None, "run", None, "snapshot", "record",
                    None, "fit", "one", "compare", "focus"):
            if key is None:
                bar.addSeparator()
                continue
            bar.addAction(self.actions_[key])
            if key == "run":
                self.run_button = bar.widgetForAction(self.actions_[key])
                self.run_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)  # type: ignore[union-attr]
                self.run_button.setMinimumWidth(96)
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        bar.addWidget(spacer)
        bar.addWidget(QLabel("推理设备  "))
        self.device_combo = QComboBox()
        for text, value in (("自动选择", "auto"), ("GPU (CUDA)", "gpu"), ("CPU", "cpu")):
            self.device_combo.addItem(text, value)
        self.device_combo.setCurrentIndex(max(0, self.device_combo.findData(self.session.settings.get("device.prefer"))))
        self.device_combo.activated.connect(lambda i: self.session.set_device(self.device_combo.itemData(i)))
        bar.addWidget(self.device_combo)
        bar.addAction(self.actions_["theme"])

    # —— 停靠面板 ——
    def _build_docks(self) -> None:
        self.nav = QListWidget(objectName="flat")
        self.nav.setIconSize(QSize(18, 18))
        self.nav.itemClicked.connect(self._nav_clicked)
        self._fill_nav()
        self.tree = QTreeWidget(objectName="flat")
        self.tree.setHeaderHidden(True)
        self.tree.setIndentation(14)
        self.tree.setIconSize(QSize(16, 16))
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._tree_menu)
        self.tree.itemDoubleClicked.connect(self._tree_open)
        left = QTabWidget()
        left.addTab(self.nav, "功能")
        left.addTab(self.tree, "项目")
        self.left_tabs = left

        self.params = QStackedWidget()
        self.panels: dict[str, ModePanel] = {m: cls(self) for m, cls in PANELS.items()}
        for panel in self.panels.values():
            self.params.addWidget(panel)
        head = QWidget(objectName="panel")
        head.setMinimumWidth(292)
        head.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.param_title = QLabel()
        self.param_title.setStyleSheet("font-weight: 600;")
        self.scheme_combo = QComboBox()
        self.scheme_combo.setToolTip("当前检测方案")
        self.scheme_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.scheme_combo.activated.connect(self.session.use_scheme)
        self.product = QLineEdit(placeholderText="产品型号")
        self.product.setToolTip("写入检测记录的产品型号")
        self.product.editingFinished.connect(lambda: self.session.set("product", self.product.text().strip()))
        top = QVBoxLayout()
        top.setContentsMargins(10, 8, 10, 6)
        line = row(QLabel("方案"), self.scheme_combo, tool_button("add", "新建方案", self.add_scheme))
        line.setStretch(1, 1)
        top.addLayout(line)
        line = row(QLabel("型号"), self.product)
        line.setStretch(1, 1)
        top.addLayout(line)
        box = QVBoxLayout(head)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        box.addLayout(top)
        title = QVBoxLayout()
        title.setContentsMargins(10, 4, 10, 2)
        title.addWidget(self.param_title)
        box.addLayout(title)
        box.addWidget(self.params, 1)

        self.results = ResultPanel()
        self.logs = LogPanel(int(self.session.settings.get("ui.log_lines")))
        self.monitor = MonitorPanel()

        self.nav_dock = Dock("项目与功能", "navDock", left)
        self.param_dock = Dock("算法参数", "paramDock", head)
        self.result_dock = Dock("检测结果", "resultDock", self.results)
        self.log_dock = Dock("运行日志", "logDock", self.logs)
        self.monitor_dock = Dock("性能监控", "monitorDock", self.monitor)
        self.docks = [self.nav_dock, self.param_dock, self.result_dock, self.log_dock, self.monitor_dock]
        area = Qt.DockWidgetArea
        self.setCorner(Qt.Corner.BottomLeftCorner, area.LeftDockWidgetArea)
        self.setCorner(Qt.Corner.BottomRightCorner, area.RightDockWidgetArea)
        self.addDockWidget(area.LeftDockWidgetArea, self.nav_dock)
        self.addDockWidget(area.RightDockWidgetArea, self.param_dock)
        self.addDockWidget(area.RightDockWidgetArea, self.result_dock)
        self.addDockWidget(area.BottomDockWidgetArea, self.log_dock)
        self.addDockWidget(area.BottomDockWidgetArea, self.monitor_dock)
        self.splitDockWidget(self.log_dock, self.monitor_dock, Qt.Orientation.Horizontal)
        self.resizeDocks([self.nav_dock, self.param_dock], [196, 330], Qt.Orientation.Horizontal)
        self.resizeDocks([self.param_dock, self.result_dock], [500, 300], Qt.Orientation.Vertical)
        self.resizeDocks([self.log_dock], [140], Qt.Orientation.Vertical)
        self.resizeDocks([self.log_dock, self.monitor_dock], [460, 540], Qt.Orientation.Horizontal)

    def _fill_nav(self) -> None:
        self.nav.clear()

        def header(text: str) -> None:
            item = QListWidgetItem(text)
            item.setFlags(Qt.ItemFlag.NoItemFlags)
            font = item.font()
            font.setPointSizeF(font.pointSizeF() * 0.9)
            item.setFont(font)
            self.nav.addItem(item)

        def entry(key: str, text: str, icon: str) -> None:
            item = QListWidgetItem(icons.icon(icon), text)
            item.setData(Qt.ItemDataRole.UserRole, key)
            self.nav.addItem(item)

        header("在线检测")
        for mode, name in MODES.items():
            if mode != "flow":
                entry(mode, name, MODE_ICONS[mode])
        groups: dict[str, list[str]] = {"流程与通信": ["flow", "plc"], "模型": ["dataset", "train", "models"], "数据": ["stats"]}
        for title, keys in groups.items():
            have = [k for k in keys if k in self.page_factories]
            if have:
                header(title)
                for k in have:
                    entry(k, self.page_factories[k][0], self.page_factories[k][1])

    def _nav_clicked(self, item: QListWidgetItem) -> None:
        key = item.data(Qt.ItemDataRole.UserRole)
        if key in self.page_factories:
            self.show_page(key)
        elif key:
            self.set_mode(key)

    def _select_nav(self, key: str) -> None:
        for i in range(self.nav.count()):
            if self.nav.item(i).data(Qt.ItemDataRole.UserRole) == key:
                self.nav.setCurrentRow(i)
                return

    # —— 项目树 ——
    def _fill_tree(self) -> None:
        self.tree.clear()
        p = self.session.project

        def node(parent, text: str, icon: str, data: tuple | None = None) -> QTreeWidgetItem:
            item = QTreeWidgetItem(parent, [text])
            item.setIcon(0, icons.icon(icon))
            item.setData(0, Qt.ItemDataRole.UserRole, data)
            return item

        root = node(self.tree, p.name + ("（示例）" if p.is_demo else ""), "app")
        schemes = node(root, "检测方案", "inspect", ("schemes",))
        for i, s in enumerate(p.schemes):
            item = node(schemes, f"{s['name']}　{MODES[s['mode']]}", MODE_ICONS[s["mode"]], ("scheme", i))
            if i == p.active:
                font = item.font(0)
                font.setBold(True)
                item.setFont(0, font)
        cameras = node(root, "相机配置", "camera", ("cameras",))
        for i, c in enumerate(p.cameras):
            node(cameras, c["name"], "camera", ("camera", i))
        self.tree.expandAll()
        self.scheme_combo.clear()
        self.scheme_combo.addItems([s["name"] for s in p.schemes])
        self.scheme_combo.setCurrentIndex(p.active)
        self.product.setText(self.session.scheme["product"])
        self._update_title()

    def _tree_open(self, item: QTreeWidgetItem) -> None:
        data = item.data(0, Qt.ItemDataRole.UserRole)
        if data and data[0] == "scheme":
            self.session.use_scheme(data[1])
        elif data and data[0] == "camera":
            self.open_source(self.session.project.cameras[data[1]]["spec"])

    def _tree_menu(self, pos) -> None:
        item = self.tree.itemAt(pos)
        data = item.data(0, Qt.ItemDataRole.UserRole) if item else None
        if not data:
            return
        p, m = self.session.project, QMenu(self)
        if data[0] == "schemes":
            m.addAction("新建方案…", self.add_scheme)
        elif data[0] == "scheme":
            i = data[1]
            m.addAction("使用此方案", lambda: self.session.use_scheme(i))
            m.addAction("重命名…", lambda: self._rename_scheme(i))
            m.addAction("复制", lambda: (p.clone_scheme(i), self._fill_tree()))
            m.addSeparator()
            m.addAction("删除…", lambda: self._delete_scheme(i))
        elif data[0] == "cameras":
            m.addAction("保存当前来源为配置…", self._save_camera)
        elif data[0] == "camera":
            i = data[1]
            m.addAction("打开", lambda: self.open_source(p.cameras[i]["spec"]))
            m.addAction("删除", lambda: (p.cameras.pop(i), setattr(p, "dirty", True), self._fill_tree()))
        m.exec(self.tree.viewport().mapToGlobal(pos))

    def add_scheme(self) -> None:
        name, ok = QInputDialog.getText(self, "新建方案", "方案名称：", text="新方案")
        if ok and name.strip():
            index = self.session.project.add_scheme(name.strip(), {"mode": self.session.mode})
            self.session.use_scheme(index)

    def _rename_scheme(self, i: int) -> None:
        p = self.session.project
        name, ok = QInputDialog.getText(self, "重命名方案", "方案名称：", text=p.schemes[i]["name"])
        if ok and name.strip():
            p.schemes[i]["name"] = name.strip()
            p.dirty = True
            self._fill_tree()

    def _delete_scheme(self, i: int) -> None:
        p = self.session.project
        if confirm(self, "删除方案", f"确定删除方案“{p.schemes[i]['name']}”？", "删除"):
            try:
                p.remove_scheme(i)
            except ProjectError as exc:
                info(self, "无法删除", str(exc))
            else:
                self.session.use_scheme(p.active)

    def _save_camera(self) -> None:
        source = self.session.source
        if source is None or not source.live:
            info(self, "没有相机", "请先打开相机或 RTSP 视频流。")
            return
        name, ok = QInputDialog.getText(self, "保存相机配置", "配置名称：", text=source.name)
        if ok and name.strip():
            self.session.project.cameras.append({"name": name.strip(), "spec": source.spec()})
            self.session.project.dirty = True
            self._fill_tree()

    # —— 状态栏 ——
    def _build_status(self) -> None:
        bar = self.statusBar()
        self.status: dict[str, QLabel] = {}
        for key, text in (("source", "来源：未打开"), ("fps", "采集 —"), ("infer", "推理 —"), ("device", ""), ("plc", ""), ("today", "")):
            label = QLabel(text)
            label.setContentsMargins(8, 0, 8, 0)
            self.status[key] = label
            bar.addPermanentWidget(label) if key != "source" else bar.addWidget(label)

    def toast(self, text: str) -> None:
        self.statusBar().showMessage(text, 6000)
        log.info("%s", text)

    # —— 信号 ——
    def _connect(self) -> None:
        s = self.session
        s.capture_state.connect(self._capture_state)
        s.source_changed.connect(self._source_changed)
        s.project_changed.connect(self._fill_tree)
        s.scheme_changed.connect(self._fill_tree)
        s.scheme_changed.connect(self._mode_changed)
        s.param_changed.connect(lambda path: self._fill_tree() if path == "mode" else self._update_title())
        s.model_failed.connect(lambda text: info(self, "模型错误", text, True))
        s.model_loaded.connect(lambda i: self.toast(f"模型已加载：{Path(i.path).name}"))
        s.analysis_changed.connect(self._analysis_changed)
        s.notice.connect(self.toast)
        s.device_changed.connect(lambda _: self._show_device())
        s.record_added.connect(self._record_added)
        s.verdict_event.connect(self._verdict_event)

    def _capture_state(self, state: State, message: str) -> None:
        name = self.session.source.name if self.session.source else ""
        self.status["source"].setText(f"来源：{name}　{state.value}" if name else "来源：未打开")
        running = state in (State.RUNNING, State.RECONNECTING, State.OPENING)
        self.live.play.setIcon(icons.icon("pause" if running else "play"))
        self.live.play.setProperty("iconName", "pause" if running else "play")
        if state is State.ERROR:
            self.view.placeholder = message
            self.view.update()
            info(self, "图像来源错误", message, True)
            self.session.close_source()
        elif state is State.RECONNECTING:
            self.toast(message + "，正在自动重连")
        elif state is State.FINISHED and self._batch:
            self._finish_batch()

    def _source_changed(self) -> None:
        self.live.source_changed()
        live = bool(self.session.source and self.session.source.kind == "camera")
        self.actions_["camera_control"].setEnabled(live)
        self.actions_["record"].setChecked(self.session.video is not None)

    def _analysis_changed(self, on: bool) -> None:
        self._last_event = None
        a = self.actions_["run"]
        a.setChecked(on)
        a.setText("停止检测" if on else "开始检测")
        a.setIcon(icons.icon("stop" if on else "inspect"))
        a.setProperty("iconName", "stop" if on else "inspect")
        if not on:
            self.view.hud = []
            self.results.show_result(None, False)

    def _verdict_event(self, _verdict, event: dict) -> None:
        self._last_event = event if event["type"] == "line" else None

    def _record_added(self, _record) -> None:
        self._show_today()

    def _show_today(self) -> None:
        s = self.session.db.summary(Query.today())
        rate = "—" if s["rate"] is None else f"{s['rate']:.1%}"
        self.status["today"].setText(f"今日 {s['total']}　OK {s['ok']}　NG {s['ng']}　合格率 {rate}")

    def _show_device(self) -> None:
        device = self.session.device
        self.status["device"].setText("设备：检测中…" if device is None else "设备：GPU" if device.startswith("cuda") else "设备：CPU")

    def _update_title(self) -> None:
        p = self.session.project
        self.setWindowTitle(f"{'*' if p.dirty else ''}{p.name}{'（示例）' if p.is_demo else ''} - {APP_TITLE}")

    # —— 刷新 ——
    def _refresh(self) -> None:
        result = self.session.take_latest()
        if result is None or self.session.capture is None:
            return
        self._frames += 1
        analyzing = self.session.analyzing
        if analyzing:
            fps = self.session.infer_fps
            live = self.session.capture.state is State.RUNNING
            self.view.hud = [f"FPS {fps:.1f}" if live else "FPS —", f"推理 {result.inference_ms:.1f} ms  总计 {result.total_ms:.1f} ms",
                             f"目标 {len(result.detections)}"]
        self.view.set_result(result)
        self.live.show_position(result)
        page = self.stack.currentWidget()
        if page is not self.live and hasattr(page, "show_result"):
            page.show_result(result)
        now = time.perf_counter()
        # 表格刷新限制在每秒 8 次，避免占用界面线程
        if analyzing and (now - self._shown_at > 0.12 or self.session.capture.state is not State.RUNNING):
            self._shown_at = now
            self.results.show_result(result, True, self._last_event)
            self._pending_result = None
        elif analyzing:
            self._pending_result = result
            QTimer.singleShot(150, self._flush_result)

    def _flush_result(self) -> None:
        result, self._pending_result = getattr(self, "_pending_result", None), None
        if result is not None and self.session.analyzing:
            self._shown_at = time.perf_counter()
            self.results.show_result(result, True, self._last_event)

    def _tick(self) -> None:
        cap = self.session.capture
        running = cap is not None and cap.state is State.RUNNING
        analyzing = self.session.analyzing and running
        self.status["fps"].setText(f"采集 {cap.measured_fps:.1f} FPS" if running else "采集 —")
        self.status["infer"].setText(f"推理 {self.session.infer_fps:.1f} FPS" if analyzing else "推理 —")
        plc = self.session.plc
        self.status["plc"].setText("" if plc.config.mode == "off" else
                                   f"{'虚拟 PLC' if plc.config.mode == 'virtual' else 'PLC'}：{plc.link.value}")
        self.monitor.tick(self.session.infer_fps if analyzing else None)
        if self.session.video:
            self.status["fps"].setText(self.status["fps"].text() + f"　录像 {self.session.video.frames} 帧")

    # —— 图上取点 ——
    def pick(self, tool: str, hint: str, callback: Callable[[list], None]) -> None:
        if not self.view.has_image:
            info(self, "没有图像", "请先打开相机、视频或图片。")
            return
        self._pick_callback = callback
        self._resume = bool(self.session.capture and not self.session.capture.paused and self.session.source.seekable)
        if self._resume:
            self.session.capture.pause(True)  # 绘制期间暂停视频，相机保持实时
        self.view.start_tool(tool, hint)

    def _picked(self, _tool: str, points: list) -> None:
        callback, self._pick_callback = self._pick_callback, None
        if callback:
            callback(points)
        self._pick_done()

    def _pick_done(self) -> None:
        self._pick_callback = None
        if getattr(self, "_resume", False) and self.session.capture:
            self._resume = False
            self.session.capture.pause(False)

    def raw_image(self) -> np.ndarray | None:
        """未做畸变校正的当前帧，用于标定。"""
        frame = self.session._last_frame
        return frame.image if frame is not None else None

    # —— 采集 ——
    def open_source(self, spec: dict) -> None:
        self.view.placeholder = "正在打开…"
        self.show_page("live")
        self.session.open_source(spec)

    def open_camera(self) -> None:
        dialog = CameraDialog(self)
        if dialog.exec():
            spec = dialog.spec()
            for key in ("width", "height", "fps"):
                self.session.settings.set(f"capture.{key}", spec[key])
            self.open_source(spec)

    def open_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "打开视频", str(paths.demo_dir()), VIDEO_FILTER)
        if path:
            self.open_source({"kind": "video", "path": path, "loop": False})

    def open_images(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(self, "打开图片", str(paths.demo_dir()), IMAGE_FILTER)
        if files:
            self.open_source({"kind": "images", "paths": files})

    def open_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "打开图片文件夹", str(paths.demo_dir()))
        if folder:
            self.open_source({"kind": "folder", "path": folder})

    def open_rtsp(self) -> None:
        source = self.session.project.source
        dialog = RtspDialog(self, source.get("url", "") if source.get("kind") == "rtsp" else "")
        if dialog.exec() and dialog.url.text().strip():
            self.open_source({"kind": "rtsp", "url": dialog.url.text().strip()})

    def open_camera_control(self) -> None:
        """曝光、亮度、对比度。初始值取自驱动，是否生效取决于相机。"""
        source = self.session.source
        if not isinstance(source, CameraSource):
            return
        from PySide6.QtWidgets import QDialog

        dialog = QDialog(self, windowTitle="相机参数")
        dialog.setMinimumWidth(380)
        box = QVBoxLayout(dialog)
        section = Section("图像参数")
        for key, name, low, high in (("exposure", "曝光", -13, 0), ("brightness", "亮度", -64, 255), ("contrast", "对比度", 0, 255)):
            edit = NumberEdit(low, high)
            value = source.get_control(key)
            if value is not None:
                edit.setValue(value)
            edit.changed.connect(lambda v, k=key: self.session.capture and self.session.capture.set_control(k, v))
            section.field(name, edit)
        section.add(row(button("恢复自动曝光", "refresh", lambda: self.session.capture and self.session.capture.set_control("exposure", None)), 1))
        section.add(muted("数值含义由相机驱动决定，部分相机不支持其中某些参数。曝光值为以 2 为底的对数，例如 −6 约为 1/64 秒。"))
        box.addWidget(section)
        dialog.show()

    def step_frame(self) -> None:
        if self.session.capture:
            self.session.capture.step()

    def take_snapshot(self) -> None:
        result = self.view.result
        if result is None:
            self.toast("没有可保存的画面")
            return
        path = self.session.snapshot(result, annotated=self.session.analyzing)
        self.toast(f"已保存：{path}")

    def toggle_record(self, on: bool) -> None:
        if on:
            path = self.session.start_recording()
            if path is None:
                self.actions_["record"].setChecked(False)
                self.toast("请先打开图像来源")
            else:
                self.toast(f"正在录像：{path.name}")
        else:
            video = self.session.stop_recording()
            if video:
                self.toast(video.error or f"录像已保存：{video.path}（{video.frames} 帧）")

    # —— 检测 ——
    def toggle_analysis(self, on: bool) -> None:
        if not on:
            self.session.stop_analysis()
            return
        if self.session.capture is None:
            self.actions_["run"].setChecked(False)
            info(self, "没有图像来源", "请先打开相机、视频或图片。")
            return
        s = self.session
        needs_model = s.mode == "detect" or (s.mode == "track" and s.get("track.source") == "model")
        if needs_model and not s.detector.loaded and not s._loading:
            self.actions_["run"].setChecked(False)
            info(self, "没有模型", "请先在右侧“目标检测”参数中选择模型。")
            return
        s.start_analysis()

    def batch_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择要批量检测的图片文件夹", str(paths.demo_dir()))
        if folder:
            self.run_batch(folder)

    def run_batch(self, folder: str) -> None:
        """以最快速度逐张处理，结束后给出统计。"""
        self.session.close_source()  # 先关闭原来源，避免其当前图片计入本批
        self._batch = {"start": time.perf_counter(), "since": self.session.db.count(Query()), "folder": folder}
        self.show_page("live")
        self.session.start_analysis()
        self.session.open_source({"kind": "folder", "path": folder}, start_paused=False)
        assert self.session.capture is not None
        self.session.capture.speed = 1e6

    def _finish_batch(self) -> None:
        batch, self._batch = self._batch, None
        assert batch is not None
        source = self.session.source
        total = source.count if source else 0
        skipped = len(getattr(source, "skipped", []))

        def report() -> None:
            if self.session.source is not source:  # 等待期间已更换来源
                return
            if not self.session.slot.idle:  # 最后几张图可能仍在推理，全部处理完再统计
                QTimer.singleShot(50, report)
                return
            n = self.session.db.count(Query()) - batch["since"]
            text = f"批量检测完成：{total} 张图片，{skipped} 张无法读取，写入 {n} 条记录，用时 {time.perf_counter() - batch['start']:.1f} 秒"
            self.batch_summary = text
            self.session.stop_analysis()
            self.toast(text)

        report()

    def open_calibration(self) -> None:
        dialog = CalibrationDialog(self)
        if dialog.exec():
            self.session.set_calibration(dialog.calib)
            self.toast("标定已应用")

    # —— 视图 ——
    def _toggle_overlay(self, on: bool) -> None:
        self.view.show_overlay = on
        self.view.update()

    def toggle_focus(self, on: bool) -> None:
        if on:
            self.show_page("live")
            self._focus_state = self.saveState()
            for d in self.docks:
                d.hide()
            for w in (self.menuBar(), self.toolbar, self.statusBar(), self.live.bar):
                w.hide()
            self.addActions(list(self.actions_.values()))  # 菜单隐藏后快捷键仍需可用
            self.showFullScreen()
            self.toast("按 F11 退出全屏")
        else:
            for w in (self.menuBar(), self.toolbar, self.statusBar(), self.live.bar):
                w.show()
            self.showNormal()
            if self._focus_state:
                self.restoreState(self._focus_state)
        self.view.fit()

    def reset_layout(self) -> None:
        if self._default_state:
            self.restoreState(self._default_state)
            self.show_page("live")

    def _restore_layout(self) -> None:
        get = self.session.settings.get
        if get("ui.geometry"):
            self.restoreGeometry(QByteArray.fromBase64(get("ui.geometry").encode()))
        if get("ui.layout"):
            self.restoreState(QByteArray.fromBase64(get("ui.layout").encode()))

    def toggle_theme(self) -> None:
        self.session.settings.set("ui.theme", "light" if theme.current is theme.DARK else "dark")
        self.apply_settings()

    def apply_settings(self, initial: bool = False) -> None:
        s = self.session.settings
        self.session.apply_save_settings()
        self.session.ocr.set_choice(s.get("ocr.engine"))
        self.session.detector.half = s.get("device.half")
        self._autosave.setInterval(int(s.get("autosave.interval_s")) * 1000)
        self._autosave.start() if s.get("autosave.enabled") else self._autosave.stop()
        if not initial:
            theme.apply(QApplication.instance(), s.get("ui.theme"), s.get("ui.font_size"))  # type: ignore[arg-type]
            self._recolor()
        self._show_device()
        self._show_today()

    def _recolor(self) -> None:
        """主题切换后重新着色全部图标与图表。"""
        for a in self.actions_.values():
            if name := a.property("iconName"):
                a.setIcon(icons.icon(name))
        for cls in (QToolButton,):
            for w in self.findChildren(cls):
                if name := w.property("iconName"):
                    w.setIcon(icons.icon(name))
        from PySide6.QtWidgets import QPushButton

        for w in self.findChildren(QPushButton):
            if name := w.property("iconName"):
                w.setIcon(icons.icon(name, theme.current.accent_text if w.objectName() == "primary" else None))
        self.monitor.restyle()
        self.logs._rebuild()
        self._fill_nav()
        self._fill_tree()
        self._mode_changed()
        for page in self.pages.values():
            if hasattr(page, "restyle"):
                page.restyle()
        self.results.show_result(self.view.result, self.session.analyzing)

    # —— 项目 ——
    def startup(self) -> None:
        s = self.session.settings
        if s.load_error:
            info(self, "设置已恢复默认", s.load_error, True)
        last = s.get("last_project")
        if last and Path(last).exists():
            self.load_project(last)
        else:
            self.open_demo("camera")

    def _confirm_leave(self) -> bool:
        p = self.session.project
        if not p.dirty or p.folder is None:
            return True
        self.save_project()
        return True

    def new_project(self) -> None:
        name, ok = QInputDialog.getText(self, "新建项目", "项目名称：")
        if ok and name.strip() and self._confirm_leave():
            try:
                project = Project.create(name.strip())
            except (ProjectError, OSError) as exc:
                info(self, "无法创建项目", str(exc), True)
                return
            self._use_project(project)

    def open_project(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "打开项目", str(paths.projects_dir()), "VisionLab 项目 (project.json)")
        if path:
            self.load_project(path)

    def load_project(self, path: str) -> None:
        if not self._confirm_leave():
            return
        try:
            project = Project.load(path)
        except ProjectError as exc:
            info(self, "无法打开项目", str(exc), True)
            return
        self._use_project(project)

    def _use_project(self, project: Project) -> None:
        self.session.set_project(project)
        if project.file:
            self.session.settings.add_recent(str(project.file))
        project.dirty = False
        self._update_title()

    def open_demo(self, key: str) -> None:
        from ..demos.projects import build_demo

        if not self._confirm_leave():
            return
        self.toast("正在准备示例数据…")
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            project = build_demo(key)
        finally:
            QApplication.restoreOverrideCursor()
        self._use_project(project)

    def _fill_recent(self) -> None:
        self.recent_menu.clear()
        for path in self.session.settings.get("recent_projects"):
            if Path(path).exists():
                self.recent_menu.addAction(f"{Path(path).parent.name}　{Path(path).parent.parent}", lambda p=path: self.load_project(p))
        if self.recent_menu.isEmpty():
            self.recent_menu.addAction("没有记录").setEnabled(False)

    def save_project(self) -> bool:
        p = self.session.project
        if p.folder is None:
            return self.save_project_as()
        try:
            p.save()
        except OSError as exc:
            info(self, "保存失败", str(exc), True)
            return False
        op_log.info("保存项目：%s", p.file)
        self.statusBar().showMessage("项目已保存", 3000)
        self._update_title()
        return True

    def save_project_as(self) -> bool:
        parent = QFileDialog.getExistingDirectory(self, "选择保存位置", str(paths.projects_dir()))
        if not parent:
            return False
        name, ok = QInputDialog.getText(self, "项目另存为", "项目名称：", text=self.session.project.name)
        if not ok or not name.strip():
            return False
        from ..project.project import safe_name

        p = self.session.project
        folder = Path(parent) / safe_name(name.strip())
        if (folder / "project.json").exists():
            info(self, "名称已存在", f"该位置已有同名项目：{folder}", True)
            return False
        p.name, p.folder, p.is_demo = name.strip(), folder, False
        if self.save_project():
            self.session.settings.add_recent(str(p.file))
            self._fill_tree()
        return True

    def _auto_save(self) -> None:
        p = self.session.project
        if p.dirty and p.folder is not None:
            try:
                p.save()
                self._update_title()
            except OSError as exc:
                log.error("自动保存失败：%s", exc)

    # —— 其他 ——
    @staticmethod
    def _open_path(path: Path) -> None:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def open_manual(self) -> None:
        """在软件内显示说明书，不依赖系统是否装有 Markdown 阅读器。"""
        from .dialogs import DocDialog

        dialog = getattr(self, "_manual", None)
        if dialog is None:
            dialog = self._manual = DocDialog(self, "使用说明书", paths.app_root() / "docs")
        dialog.show()
        dialog.raise_()

    def about(self) -> None:
        info(self, "关于 VisionLab", f"{APP_TITLE}\n版本 {__version__}\n\n目标检测基于 Ultralytics YOLO（AGPL-3.0 许可）。"
             "如需闭源或商业分发，请先向 Ultralytics 取得商业许可。")

    def closeEvent(self, event) -> None:
        self._confirm_leave()
        s = self.session.settings
        if not self.isFullScreen():
            if self.stack.currentWidget() is not self.live:
                self.show_page("live")
            s.set("ui.geometry", bytes(self.saveGeometry().toBase64()).decode(), save=False)
            s.set("ui.layout", bytes(self.saveState().toBase64()).decode(), save=False)
        s.save()
        for t in (self._ui_timer, self._slow_timer, self._autosave):
            t.stop()
        for page in self.pages.values():
            if hasattr(page, "shutdown"):
                page.shutdown()
        self.logs.close_bridge()
        self.session.close()
        event.accept()


