"""流程编辑页：节点库、画布、参数、预览与运行控制。"""

from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import QMimeData, QPointF, Qt, QTimer, Signal
from PySide6.QtGui import QDrag
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QMenu, QSplitter, QToolButton, QTreeWidget, QTreeWidgetItem,
    QVBoxLayout, QWidget)

from ..core import paths
from ..core.imgio import imread, imwrite
from ..core.log import log, op_log
from ..core.types import Frame, FrameResult
from ..flow.engine import FlowEngine, FlowError, Status, load_flow, save_flow, signature, validate
from ..flow.nodes import REGISTRY, Param
from ..flow.samples import SAMPLES
from ..project.project import safe_name
from ..vision import ops
from . import icons
from .flow_canvas import MIME, FlowScene, FlowView, NodeItem
from .image_view import ImageView
from .panels import IMAGE_FILTER, ModelPicker
from .widgets import Panel, Section, button, confirm, guard_wheel, info, muted, number_widget, row

if TYPE_CHECKING:
    from .main_window import MainWindow

FLOW_FILTER = "VisionLab 流程 (*.json)"


class Palette(QTreeWidget):
    """节点库：拖动到画布，或双击添加。"""

    def __init__(self) -> None:
        super().__init__(objectName="flat")
        self.setHeaderHidden(True)
        self.setIndentation(10)
        self.setDragEnabled(True)
        self.fill()

    def fill(self) -> None:
        self.clear()
        groups: dict[str, QTreeWidgetItem] = {}
        for kind, cls in REGISTRY.items():
            if cls.group not in groups:
                head = QTreeWidgetItem(self, [cls.group])
                head.setFlags(Qt.ItemFlag.ItemIsEnabled)
                groups[cls.group] = head
            item = QTreeWidgetItem(groups[cls.group], [cls.title])
            item.setIcon(0, icons.icon(cls.icon))
            item.setData(0, Qt.ItemDataRole.UserRole, kind)
            item.setToolTip(0, cls.help)
        self.expandAll()

    def startDrag(self, _actions) -> None:
        item = self.currentItem()
        kind = item.data(0, Qt.ItemDataRole.UserRole) if item else None
        if kind:
            mime = QMimeData()
            mime.setData(MIME, kind.encode())
            drag = QDrag(self)
            drag.setMimeData(mime)
            drag.setPixmap(item.icon(0).pixmap(24, 24))
            drag.exec(Qt.DropAction.CopyAction)


class ParamForm(Panel):
    """根据节点的参数声明生成表单。"""

    changed = Signal(str, object)
    pick = Signal(str, str, str)  # 参数名, 工具, 提示

    def __init__(self) -> None:
        super().__init__()
        self._section: Section | None = None
        self.node: NodeItem | None = None

    def show_node(self, node: NodeItem | None) -> None:
        self.node = node
        if self._section is not None:
            self.box.removeWidget(self._section)
            self._section.deleteLater()
            self._section = None
        if node is None or node.cls is None:
            self._section = Section("节点参数")
            self._section.add(muted("在画布上选择一个节点。\n\n从左侧拖入节点，用鼠标从输出端口拖到输入端口完成连线。滚轮缩放，按住右键或中键平移，Delete 删除，Ctrl+Z 撤销。"))
            self.add(self._section)
            return
        cls = node.cls
        s = self._section = Section(cls.title)
        s.add(muted(cls.help))
        name = QLineEdit(node.data_.get("name", ""), placeholderText=cls.title)
        name.editingFinished.connect(lambda: self.changed.emit("", name.text().strip()))
        s.field("显示名称", name)
        values = {q.key: q.default for q in cls.params} | node.data_["params"]
        for q in cls.params:
            if q.when is None or (values.get(q.when[0]) in q.when[1] and self._shown(cls.params, q.when[0], values)):
                self._field(s, q, values[q.key])
        self.add(s)

    @staticmethod
    def _shown(params: tuple[Param, ...], key: str, values: dict) -> bool:
        parent = next(q for q in params if q.key == key)
        return parent.when is None or values.get(parent.when[0]) in parent.when[1]

    def _field(self, s: Section, q: Param, value) -> None:
        emit = lambda v, k=q.key: self.changed.emit(k, v)  # noqa: E731
        if q.kind in ("int", "float"):
            if q.high - q.low > 5000:  # 范围很大时滑块无法精确控制，只用数值框
                w = number_widget(q.kind, q.low, q.high, q.step).spin
                w.setParent(None)
                w.setMinimumWidth(110)
                w.setMaximumWidth(16777215)
                w.setDecimals(0 if q.kind == "int" else 3)
                w.setValue(value)
                w.valueChanged.connect(lambda v: emit(int(v) if q.kind == "int" else round(v, 3)))
            else:
                w = number_widget(q.kind, q.low, q.high, q.step)
                w.setValue(value)
                w.changed.connect(lambda v: emit(int(v) if q.kind == "int" else round(v, 4)))
            s.field(q.name, w, q.tip)
        elif q.kind == "bool":
            box = QCheckBox(q.name)
            box.setChecked(bool(value))
            box.setToolTip(q.tip)
            box.toggled.connect(emit)
            s.add(box)
        elif q.kind == "choice":
            combo = QComboBox()
            guard_wheel(combo)
            for text, data in q.options:
                combo.addItem(text, data)
            combo.setCurrentIndex(max(0, combo.findData(value)))
            combo.activated.connect(lambda i: emit(combo.itemData(i)))
            s.field(q.name, combo, q.tip)
        elif q.kind == "text":
            edit = QLineEdit(str(value))
            edit.editingFinished.connect(lambda: emit(edit.text()))
            s.field(q.name, edit, q.tip)
        elif q.kind == "model":
            picker = ModelPicker(lambda p: (emit(p), picker.refresh(p)))
            picker.refresh(value)
            s.field(q.name, picker, q.tip)
        elif q.kind in ("file", "folder"):
            edit = QLineEdit(str(value), placeholderText=q.tip)
            edit.editingFinished.connect(lambda: emit(edit.text()))
            s.field(q.name, edit, q.tip)
            s.add(row(1, button("浏览…", "folder", lambda: self._browse(q.kind, edit, emit))))
        elif q.kind == "roi":
            s.field(q.name, QLabel("整幅图像" if not value else f"({value[0]}, {value[1]})  {value[2]}×{value[3]}"), q.tip)
            s.add(row(button("在预览图框选", "rect", lambda: self.pick.emit(q.key, "rect", "按住左键框选检测区域")), button("清除", "", lambda: emit(None)), 1))
        elif q.kind == "line":
            text = "未设置" if not value else f"({value[0][0]:.0f}, {value[0][1]:.0f}) – ({value[1][0]:.0f}, {value[1][1]:.0f})"
            s.field(q.name, QLabel(text), q.tip)
            s.add(row(button("在预览图画线", "caliper", lambda: self.pick.emit(q.key, "line", "按住左键画一条横跨两条边缘的线")), 1))
        elif q.kind == "template":
            s.field(q.name, QLabel(Path(value).name if value else "未设置"), q.tip)
            s.add(row(button("框选模板", "rect", lambda: self.pick.emit(q.key, "rect", "框选要查找的图案")), button("选择文件…", "folder", lambda: self._file(emit)), 1))
        elif q.kind == "hsv":
            s.add(row(button("在预览图取色", "wand", lambda: self.pick.emit(q.key, "rect", "在目标上框选一小块纯色区域")), 1))
            for i, (name, top) in enumerate((("色相 H", 179), ("饱和度 S", 255), ("明度 V", 255))):
                spins = []
                for side in (0, 1):
                    spin = number_widget("int", 0, top, 1).spin
                    spin.setParent(None)
                    spin.setValue(value[side][i])
                    spins.append(spin)

                    def edited(v, side=side, i=i) -> None:
                        new = copy.deepcopy(self.node.data_["params"].get(q.key, value))
                        new[side][i] = int(v)
                        emit(new)

                    spin.valueChanged.connect(edited)
                holder = QWidget()
                holder.setLayout(row(spins[0], QLabel("至"), spins[1], 1))
                s.field(name, holder, "色相下限大于上限表示跨越红色" if i == 0 else "")

    def _browse(self, kind: str, edit: QLineEdit, emit) -> None:
        path = QFileDialog.getExistingDirectory(self, "选择文件夹", edit.text()) if kind == "folder" else \
            QFileDialog.getOpenFileName(self, "选择图片", edit.text(), IMAGE_FILTER)[0]
        if path:
            edit.setText(path)
            emit(path)

    def _file(self, emit) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择模板图片", "", IMAGE_FILTER)
        if path:
            emit(path)


class FlowPage(QWidget):
    done = Signal()

    def __init__(self, win: MainWindow):
        super().__init__(objectName="page")
        self.win, self.session = win, win.session
        self.scene = FlowScene()
        self.view = FlowView(self.scene)
        self.view.menu = self._menu
        self.view.dropped.connect(self.scene.add_node)
        self.scene.changed_.connect(self._edited)
        self.scene.selectionChanged.connect(self._selected)
        self.scene.message.connect(win.toast)
        self.engine: FlowEngine | None = None
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="flow-debug")
        self._busy = False
        self._loading = False
        self._picking = ""
        self._shown = None
        self.done.connect(self._run_done)

        self.palette_ = Palette()
        self.palette_.itemDoubleClicked.connect(self._add_from_palette)
        self.form = ParamForm()
        self.form.changed.connect(self._param_changed)
        self.form.pick.connect(self._pick)
        self.preview = ImageView()
        self.preview.placeholder = "运行后显示所选节点的结果"
        self.preview.show_coords = False
        self.preview.drawn.connect(self._picked)
        self.preview.cancelled.connect(lambda: setattr(self, "_picking", ""))
        self.output = muted("")

        right = QSplitter(Qt.Orientation.Vertical)
        holder = QWidget(objectName="panel")
        holder.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        box = QVBoxLayout(holder)
        box.setContentsMargins(0, 0, 0, 6)
        head = QLabel("结果预览")
        head.setContentsMargins(10, 6, 0, 0)
        box.addWidget(head)
        box.addWidget(self.preview, 1)
        self.output.setContentsMargins(10, 0, 10, 0)
        box.addWidget(self.output)
        right.addWidget(self.form)
        right.addWidget(holder)
        right.setSizes([380, 340])
        split = QSplitter()
        split.addWidget(self.palette_)
        split.addWidget(self.view)
        split.addWidget(right)
        split.setSizes([150, 800, 330])
        split.setStretchFactor(1, 1)

        self.once = button("运行一次", "play", self.run_once, tip="对当前画面执行整个流程，会真实写库、存图与通信")
        self.step_b = button("单步", "step", self.run_step, tip="每次执行一个节点")
        self.loop = button("连续运行", "inspect", self.toggle_loop, primary=True, tip="对图像来源的每一帧执行流程")
        file_b = QToolButton(text="流程文件", icon=icons.icon("folder"), toolButtonStyle=Qt.ToolButtonStyle.ToolButtonTextBesideIcon,
                             popupMode=QToolButton.ToolButtonPopupMode.InstantPopup)
        file_b.setProperty("iconName", "folder")
        menu = QMenu(file_b)
        menu.addAction("导入流程…", self.import_flow)
        menu.addAction("导出流程…", self.export_flow)
        menu.addSeparator()
        for name, fn in SAMPLES.items():
            menu.addAction(f"示例：{name}", lambda f=fn: self._replace(f()))
        menu.addSeparator()
        menu.addAction("清空画布…", self._clear)
        file_b.setMenu(menu)
        self.total = muted("", False)
        bar = QWidget(objectName="panel")
        bar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        line = row(self.loop, self.once, self.step_b, file_b, button("整理布局", "", self._arrange), button("适应窗口", "fit", self.view.fit),
                   self.total, 1)
        line.setContentsMargins(8, 6, 8, 6)
        bar.setLayout(line)
        page = QVBoxLayout(self)
        page.setContentsMargins(0, 0, 0, 0)
        page.setSpacing(0)
        page.addWidget(bar)
        body = QHBoxLayout()
        body.addWidget(split)
        page.addLayout(body, 1)

        self._timer = QTimer(self, interval=120)
        self._timer.timeout.connect(self._poll)
        self.session.scheme_changed.connect(self.reload)
        self.session.analysis_changed.connect(self._analysis_changed)
        self.reload()

    # —— 数据 ——
    def on_show(self) -> None:
        self._timer.start()
        if self.scene.graph != self.session.get("flow"):
            self.reload()
        QTimer.singleShot(0, self.view.fit)

    def hideEvent(self, e) -> None:
        self._timer.stop()
        super().hideEvent(e)

    def shutdown(self) -> None:
        self._timer.stop()
        self._pool.shutdown(wait=True)

    def restyle(self) -> None:
        self.palette_.fill()
        self.scene.load(self.scene.graph, keep_history=True)
        self._apply_status()

    def reload(self) -> None:
        self._loading = True
        self.scene.load(self.session.get("flow"))
        self._loading = False
        self.engine = None
        self._selected()
        self._apply_status()

    def _edited(self) -> None:
        if self._loading:
            return
        graph = copy.deepcopy(self.scene.graph)
        structural = signature(graph) != signature(self.session.get("flow"))
        self.session.set("flow", graph)
        if structural:
            self.engine = None
        self._selected()
        self._apply_status()

    def _replace(self, graph: dict) -> None:
        if self.scene.graph["nodes"] and not confirm(self, "替换流程", "当前画布上的流程将被替换（可用 Ctrl+Z 撤销）。", "替换"):
            return
        self.scene.edit()
        self.scene.load(graph, keep_history=True)
        self._edited()
        self.view.fit()

    def _clear(self) -> None:
        self._replace({"nodes": [], "links": []})

    def _arrange(self) -> None:
        if self.scene.items_:
            self.scene.arrange()
            self.view.fit()

    def import_flow(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "导入流程", str(paths.projects_dir()), FLOW_FILTER)
        if path:
            try:
                graph = load_flow(Path(path))
            except FlowError as exc:
                info(self, "无法导入", str(exc), True)
                return
            self._replace(graph)

    def export_flow(self) -> None:
        default = paths.projects_dir() / f"{safe_name(self.session.scheme['name'])}_流程.json"
        path, _ = QFileDialog.getSaveFileName(self, "导出流程", str(default), FLOW_FILTER)
        if path:
            save_flow(Path(path), self.scene.graph)
            self.win.toast(f"流程已导出：{path}")

    # —— 编辑 ——
    def _current(self) -> NodeItem | None:
        nodes = [i for i in self.scene.selectedItems() if isinstance(i, NodeItem)]
        return nodes[0] if len(nodes) == 1 else None

    def _selected(self) -> None:
        try:
            node = self._current()
        except RuntimeError:  # 场景已销毁
            return
        if self.preview.tool:
            self.preview.cancel_tool()
        if node is not self.form.node or node is None:
            self.form.show_node(node)
        self._shown = None
        self._show_preview()

    def _add_from_palette(self, item: QTreeWidgetItem) -> None:
        if kind := item.data(0, Qt.ItemDataRole.UserRole):
            center = self.view.mapToScene(self.view.viewport().rect().center())
            shift = 24 * (len(self.scene.items_) % 6)
            self.scene.add_node(kind, center + QPointF(shift - 84, shift - 50))

    def _menu(self, pos, scene_pos: QPointF) -> None:
        menu = QMenu(self)
        if self.scene.selectedItems():
            menu.addAction("复制", self.scene.copy)
            menu.addAction("删除", self.scene.delete_selected)
            menu.addSeparator()
        menu.addAction("粘贴", self.scene.paste).setEnabled(self.scene._clip is not None)
        groups: dict[str, QMenu] = {}
        for kind, cls in REGISTRY.items():
            sub = groups.setdefault(cls.group, None) or menu.addMenu(cls.group)
            groups[cls.group] = sub
            sub.addAction(icons.icon(cls.icon), cls.title, lambda k=kind: self.scene.add_node(k, scene_pos))
        menu.exec(pos)

    def _param_changed(self, key: str, value) -> None:
        node = self.form.node
        if node is None:
            return
        old = node.data_.get("name", "") if not key else node.data_["params"].get(key, next(q.default for q in node.cls.params if q.key == key))
        if old == value:
            return
        self.scene.edit()
        if key:
            node.data_["params"][key] = value
        else:
            node.data_["name"] = value
        node.update()
        self._edited()
        param = next((q for q in node.cls.params if q.key == key), None)
        if param and param.kind in ("choice", "roi", "line", "template"):  # 相关字段的显示随之变化
            QTimer.singleShot(0, lambda: self.form.show_node(self.form.node))

    def _pick(self, key: str, tool: str, hint: str) -> None:
        node = self.form.node
        engine = self._engine()
        image = engine.image_before(node.id) if engine and engine.last else None
        if image is None:
            frame = self._frame()
            image = frame.image if frame else None
        if image is None:
            info(self, "没有图像", "请先打开相机、视频或图片。")
            return
        self._picking = key
        self.preview.set_image(image.copy())
        self.preview.start_tool(tool, hint)

    def _picked(self, _tool: str, points: list) -> None:
        key, self._picking = self._picking, ""
        node = self.form.node
        if not key or node is None:
            return
        param = next(q for q in node.cls.params if q.key == key)
        if param.kind == "line":
            value: object = [list(points[0]), list(points[1])]
        else:
            (x1, y1), (x2, y2) = [(int(x), int(y)) for x, y in points]
            region = self.preview.array[y1:y2, x1:x2].copy()  # type: ignore[index]
            if param.kind == "roi":
                value = [x1, y1, x2 - x1, y2 - y1]
            elif param.kind == "hsv":
                if region.ndim == 2:
                    info(self, "无法取色", "该节点的输入是灰度图，请连接彩色图像。")
                    return
                value = [list(v) for v in ops.sample_hsv(region)]
                QTimer.singleShot(0, lambda: self.form.show_node(self.form.node))
            else:
                value = str(self._save_template(region))
        self._param_changed(key, value)

    def _save_template(self, image: np.ndarray) -> Path:
        folder = Path(self.session.project.folder or paths.sub("templates")) / "templates"
        n = 1
        while (folder / f"匹配模板{n}.png").exists():
            n += 1
        path = folder / f"匹配模板{n}.png"
        imwrite(path, image)
        return path

    # —— 执行 ——
    def _frame(self) -> Frame | None:
        """调试使用的画面：当前来源的最近一帧；没有来源时用采集节点指定的图片。"""
        if self.session._last_frame is not None:
            f = self.session._last_frame
            return Frame(self.session.calibration.undistort(f.image), f.index, f.timestamp, f.source)
        for n in self.scene.graph["nodes"]:
            if n["type"] == "capture" and n["params"].get("source") == "file" and n["params"].get("path"):
                image = imread(n["params"]["path"])
                if image is not None:
                    return Frame(image, source=Path(n["params"]["path"]).name)
        return None

    @property
    def running(self) -> bool:
        return self.session.analyzing and self.session.mode == "flow"

    def _engine(self) -> FlowEngine | None:
        return self.session.runner.flow if self.running else self.engine

    def _prepare(self) -> bool:
        if self._busy or self.running:
            return False
        if not self.scene.graph["nodes"]:
            info(self, "流程为空", "请先从左侧拖入节点，或在“流程文件”中打开示例。")
            return False
        if self.engine is None:
            try:
                self.engine = FlowEngine(self.scene.graph, self.session.runner.services)
            except FlowError as exc:
                info(self, "无法执行", str(exc), True)
                return False
        return True

    def _begin(self) -> bool:
        frame = self._frame()
        if frame is None:
            info(self, "没有图像", "请先打开相机、视频或图片。")
            return False
        self.engine.begin(FrameResult(frame))  # type: ignore[union-attr]
        return True

    def _submit(self, fn) -> None:
        self._busy = True
        self._buttons()

        def work() -> None:
            try:
                fn()
            except Exception:
                log.exception("流程执行失败")
            self.done.emit()

        self._pool.submit(work)

    def run_once(self) -> None:
        if self._prepare() and self._begin():
            engine = self.engine
            result = engine.result

            self._submit(lambda: engine.run_frame(result))

    def run_step(self) -> None:
        if self._prepare() and (not self.engine.finished or self._begin()):  # type: ignore[union-attr]
            self._submit(self.engine.step)  # type: ignore[union-attr]

    def toggle_loop(self) -> None:
        if self.running:
            self.session.stop_analysis()
            return
        if self.session.capture is None:
            info(self, "没有图像来源", "请先打开相机、视频或图片。")
            return
        if not self.scene.graph["nodes"]:
            info(self, "流程为空", "请先从左侧拖入节点，或在“流程文件”中打开示例。")
            return
        if problems := validate(self.scene.graph):
            node = self.scene.items_[next(iter(problems))]
            info(self, "流程不完整", f"“{node.cls.title if node.cls else node.data_['type']}”：{next(iter(problems.values()))}", True)
            return
        self.session.stop_analysis()
        self.session.set_mode("flow")
        self.session.start_analysis()
        if self.session.capture.paused and self.session.source.kind != "images":
            self.session.capture.pause(False)
        op_log.info("连续运行流程")

    def _analysis_changed(self, _on: bool) -> None:
        self._buttons()

    def _buttons(self) -> None:
        self.loop.setText("停止运行" if self.running else "连续运行")
        for b in (self.once, self.step_b):
            b.setEnabled(not self._busy and not self.running)

    def _run_done(self) -> None:
        self._busy = False
        self._buttons()
        self._apply_status()
        engine = self.engine
        if engine and engine.last and engine.last.outputs and not self.scene.selectedItems():
            last = list(engine.last.outputs)[-1]
            if last in self.scene.items_:
                self.scene.items_[last].setSelected(True)
        self._shown = None
        self._show_preview()

    # —— 显示 ——
    def _poll(self) -> None:
        if self.running:
            self._apply_status()
            if not self.preview.tool:
                self._show_preview()

    def _apply_status(self) -> None:
        engine = self._engine()
        last = engine.last if engine else None
        problems = validate(self.scene.graph)
        upcoming = engine.next_node if engine and not self.running and last and not engine.finished else None
        for i, item in self.scene.items_.items():
            item.set_status(last.status.get(i, Status()) if last else Status(), problems.get(i, ""), i == upcoming)
        if last:
            ms = sum(s.ms for s in last.status.values())
            worst = max(last.status.items(), key=lambda kv: kv[1].ms, default=None)
            name = engine.names.get(worst[0], "") if worst else ""  # type: ignore[union-attr]
            verdict = f"　结果 {last.result.verdict.value}" if last.result.verdict and not upcoming else ""
            self.total.setText(f"　总耗时 {ms:.1f} ms，最慢：{name} {worst[1].ms:.1f} ms{verdict}" if worst else "")
        else:
            self.total.setText("")

    def _show_preview(self) -> None:
        node, engine = self._current(), self._engine()
        if node is None or engine is None or engine.last is None:
            if not self.running:
                self.preview.set_result(None)
                self.output.setText("")
            return
        key = (id(engine.last), node.id)
        if key == self._shown:
            return
        self._shown = key
        image, extra = engine.preview(node.id)
        if image is None:
            self.preview.set_result(None)
        else:
            self.preview.set_result(FrameResult(Frame(image), detections=extra.get("objects", []), measurements=extra.get("values", []),
                                                texts=extra.get("texts", [])))
        status = engine.last.status.get(node.id, Status())
        self.output.setText(status.text or {"idle": "尚未执行", "skipped": "已跳过"}.get(status.state, "完成"))
