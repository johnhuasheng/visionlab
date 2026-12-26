"""流程画布：节点与连线的显示和编辑。数据始终以 graph 字典为准。"""

from __future__ import annotations

import copy

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPainterPathStroker, QPen
from PySide6.QtWidgets import QGraphicsItem, QGraphicsPathItem, QGraphicsScene, QGraphicsView

from ..flow.engine import Status, link_problem, port_of
from ..flow.nodes import REGISTRY, TYPE_NAMES, Port
from . import icons, theme

MIME = "application/x-visionlab-node"
WIDTH, HEAD, ROW, FOOT = 168, 26, 20, 22
TYPE_COLORS = {"image": "#4a90e2", "objects": "#e08a3c", "values": "#3fb8b0", "texts": "#c86dd7", "verdict": "#9bb84a"}


def port_color(port: Port) -> QColor:
    return QColor(TYPE_COLORS[port.types[0]] if len(port.types) == 1 else theme.current.muted)


class NodeItem(QGraphicsItem):
    def __init__(self, data: dict):
        super().__init__()
        self.data_, self.cls = data, REGISTRY.get(data["type"])
        self.status = Status()
        self.problem = ""
        self.next = False
        self.setPos(data["x"], data["y"])
        flags = QGraphicsItem.GraphicsItemFlag
        self.setFlags(flags.ItemIsMovable | flags.ItemIsSelectable | flags.ItemSendsGeometryChanges)
        self.setZValue(1)
        inputs = self.cls.inputs if self.cls else ()
        outputs = self.cls.outputs if self.cls else ()
        self.rows = max(len(inputs), len(outputs), 1)
        self.height = HEAD + self.rows * ROW + 6 + FOOT

    @property
    def id(self) -> str:
        return self.data_["id"]

    def boundingRect(self) -> QRectF:
        return QRectF(-8, -4, WIDTH + 16, self.height + 8)

    def shape(self) -> QPainterPath:
        path = QPainterPath()
        path.addRect(QRectF(0, 0, WIDTH, self.height))
        return path

    def port_pos(self, key: str, output: bool) -> QPointF:
        ports = (self.cls.outputs if output else self.cls.inputs) if self.cls else ()
        i = next((i for i, p in enumerate(ports) if p.key == key), 0)
        return QPointF(WIDTH if output else 0, HEAD + 3 + (i + 0.5) * ROW)

    def port_at(self, pos: QPointF) -> tuple[Port, bool] | None:
        if self.cls is None:
            return None
        for output, ports in ((True, self.cls.outputs), (False, self.cls.inputs)):
            for p in ports:
                d = self.port_pos(p.key, output) - pos
                if abs(d.x()) <= 14 and abs(d.y()) <= ROW / 2:
                    return p, output
        return None

    def set_status(self, status: Status, problem: str = "", is_next: bool = False) -> None:
        if (status, problem, is_next) != (self.status, self.problem, self.next):
            self.status, self.problem, self.next = status, problem, is_next
            self.setToolTip(problem or status.text or (self.cls.help if self.cls else ""))
            self.update()

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged:
            self.data_["x"], self.data_["y"] = round(self.x(), 1), round(self.y(), 1)
            if self.scene():
                self.scene().update_links()  # type: ignore[attr-defined]
        return super().itemChange(change, value)

    def paint(self, p: QPainter, _option, _widget=None) -> None:
        t = theme.current
        error = bool(self.problem) or self.status.state == "error"
        border = t.ng if error else t.accent if self.isSelected() or self.next else t.border
        body = QRectF(0, 0, WIDTH, self.height)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor(border), 2 if error or self.isSelected() or self.next else 1,
                      Qt.PenStyle.DashLine if self.next and not error else Qt.PenStyle.SolidLine))
        p.setBrush(QColor(t.panel))
        p.drawRoundedRect(body, 4, 4)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(t.raised))
        p.drawRect(QRectF(1.5, 1.5, WIDTH - 3, HEAD - 1.5))
        font = QFont(p.font())
        font.setPixelSize(12)
        small = QFont(font)
        small.setPixelSize(11)
        left = Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft
        right = Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight
        icons.icon(self.cls.icon if self.cls else "help").paint(p, 7, 5, 16, 16)
        p.setPen(QColor(t.text))
        font.setBold(True)
        p.setFont(font)
        title = self.data_.get("name") or self.data_["params"].get("title") or (self.cls.title if self.cls else self.data_["type"])
        time_text = f"{self.status.ms:.1f} ms" if self.status.state in ("ok", "error") else ""
        p.setFont(small)
        used = p.fontMetrics().horizontalAdvance(time_text)
        p.setPen(QColor(t.muted))
        p.drawText(QRectF(0, 0, WIDTH - 7, HEAD), right, time_text)
        p.setFont(font)
        p.setPen(QColor(t.text))
        p.drawText(QRectF(28, 0, WIDTH - 40 - used, HEAD), left, p.fontMetrics().elidedText(title, Qt.TextElideMode.ElideRight, int(WIDTH - 42 - used)))
        p.setFont(small)
        for output, ports in ((False, self.cls.inputs), (True, self.cls.outputs)) if self.cls else ():
            for port in ports:
                c = self.port_pos(port.key, output)
                p.setPen(QPen(QColor(t.panel), 1.5))
                p.setBrush(port_color(port))
                p.drawEllipse(c, 5, 5)
                p.setPen(QColor(t.muted if not output and not port.required else t.text))
                box = QRectF(10, c.y() - ROW / 2, WIDTH - 20, ROW)
                p.drawText(box, right if output else left, port.name)
        y = self.height - FOOT
        p.setPen(QPen(QColor(t.border), 1))
        p.drawLine(QPointF(1, y), QPointF(WIDTH - 1, y))
        if error:
            text, color = self.problem or self.status.text, t.ng
        elif self.status.state == "skipped":
            text, color = self.status.text, t.unknown
        else:
            text = self.status.text or ("等待执行" if self.next else "")
            color = t.ok if text.startswith("OK") else t.ng if text.startswith("NG") else t.muted
        p.setPen(QColor(color))
        p.drawText(QRectF(8, y, WIDTH - 16, FOOT), left, p.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, WIDTH - 16))


class LinkItem(QGraphicsPathItem):
    def __init__(self, data: dict | None, color: QColor):
        super().__init__()
        self.data_, self.color = data, color
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, data is not None)

    def route(self, a: QPointF, b: QPointF) -> None:
        d = max(36.0, abs(b.x() - a.x()) / 2)
        path = QPainterPath(a)
        path.cubicTo(a + QPointF(d, 0), b - QPointF(d, 0), b)
        self.setPath(path)

    def shape(self) -> QPainterPath:
        s = QPainterPathStroker()
        s.setWidth(12)
        return s.createStroke(self.path())

    def paint(self, p: QPainter, _option, _widget=None) -> None:
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        color = QColor(theme.current.text) if self.isSelected() else self.color
        p.setPen(QPen(color, 3 if self.isSelected() else 2, Qt.PenStyle.SolidLine if self.data_ else Qt.PenStyle.DashLine))
        p.drawPath(self.path())


class FlowScene(QGraphicsScene):
    changed_ = Signal()  # 结构或位置发生变化
    message = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.graph: dict = {"nodes": [], "links": []}
        self.items_: dict[str, NodeItem] = {}
        self.links_: list[LinkItem] = []
        self._undo: list[dict] = []
        self._redo: list[dict] = []
        self._drag: tuple[NodeItem, Port, bool, LinkItem] | None = None
        self._before: dict | None = None
        self._clip: dict | None = None

    # —— 数据 ——
    def load(self, graph: dict, keep_history: bool = False) -> None:
        self.clear()
        self.items_, self.links_ = {}, []
        self.graph = copy.deepcopy(graph)
        if not keep_history:
            self._undo, self._redo = [], []
        for n in self.graph["nodes"]:
            self._show_node(n)
        for k in self.graph["links"]:
            self._show_link(k)
        self.update_links()

    def _show_node(self, n: dict) -> NodeItem:
        item = NodeItem(n)
        self.items_[n["id"]] = item
        self.addItem(item)
        return item

    def _show_link(self, k: dict) -> None:
        source = REGISTRY.get(self.items_[k["from"]].data_["type"])
        port = port_of(source, k["out"], True) if source else None
        item = LinkItem(k, port_color(port) if port else QColor(theme.current.muted))
        self.links_.append(item)
        self.addItem(item)

    def update_links(self) -> None:
        for item in self.links_:
            k = item.data_
            a, b = self.items_.get(k["from"]), self.items_.get(k["to"])
            if a and b:
                item.route(a.mapToScene(a.port_pos(k["out"], True)), b.mapToScene(b.port_pos(k["in"], False)))

    def edit(self) -> None:
        """在修改之前调用，保存撤销点。"""
        self._undo.append(copy.deepcopy(self.graph))
        del self._undo[:-100]
        self._redo.clear()

    def undo(self, redo: bool = False) -> None:
        source, target = (self._redo, self._undo) if redo else (self._undo, self._redo)
        if source:
            target.append(copy.deepcopy(self.graph))
            self.load(source.pop(), keep_history=True)
            self.changed_.emit()

    def add_node(self, kind: str, pos: QPointF) -> NodeItem:
        self.edit()
        n = 1
        while f"{kind}{n}" in self.items_:
            n += 1
        item = self._show_node({"id": f"{kind}{n}", "type": kind, "x": round(pos.x()), "y": round(pos.y()), "name": "", "params": {}})
        self.graph["nodes"].append(item.data_)
        self.clearSelection()
        item.setSelected(True)
        self.changed_.emit()
        return item

    def add_link(self, link: dict) -> str:
        if problem := link_problem(self.graph, link):
            return problem
        if link in self.graph["links"]:
            return ""
        self.edit()
        cls = self.items_[link["to"]].cls
        port = port_of(cls, link["in"], False) if cls else None
        if port and not port.multi:  # 单路输入：新连线替换旧连线
            self.graph["links"] = [k for k in self.graph["links"] if not (k["to"] == link["to"] and k["in"] == link["in"])]
        self.graph["links"].append(link)
        self._rebuild_links()
        self.changed_.emit()
        return ""

    def _rebuild_links(self) -> None:
        for item in self.links_:
            self.removeItem(item)
        self.links_ = []
        for k in self.graph["links"]:
            self._show_link(k)
        self.update_links()

    def delete_selected(self) -> None:
        nodes = {i.id for i in self.selectedItems() if isinstance(i, NodeItem)}
        links = [i.data_ for i in self.selectedItems() if isinstance(i, LinkItem)]
        if not nodes and not links:
            return
        self.edit()
        self.graph["nodes"] = [n for n in self.graph["nodes"] if n["id"] not in nodes]
        self.graph["links"] = [k for k in self.graph["links"] if k not in links and k["from"] not in nodes and k["to"] not in nodes]
        self.load(self.graph, keep_history=True)
        self.changed_.emit()

    def copy(self) -> None:
        ids = {i.id for i in self.selectedItems() if isinstance(i, NodeItem)}
        if ids:
            self._clip = copy.deepcopy({"nodes": [n for n in self.graph["nodes"] if n["id"] in ids],
                                        "links": [k for k in self.graph["links"] if k["from"] in ids and k["to"] in ids]})

    def paste(self) -> None:
        if not self._clip:
            return
        self.edit()
        names: dict[str, str] = {}
        for n in copy.deepcopy(self._clip["nodes"]):
            i = 1
            while f"{n['type']}{i}" in self.items_:
                i += 1
            names[n["id"]] = f"{n['type']}{i}"
            n.update(id=names[n["id"]], x=n["x"] + 30, y=n["y"] + 30)
            self.graph["nodes"].append(n)
            self._show_node(n)
        self.graph["links"] += [{**k, "from": names[k["from"]], "to": names[k["to"]]} for k in self._clip["links"]]
        self._rebuild_links()
        self.clearSelection()
        for i in names.values():
            self.items_[i].setSelected(True)
        self.changed_.emit()

    def arrange(self) -> None:
        """按依赖深度分列，消除重叠。"""
        self.edit()
        depth = {n["id"]: 0 for n in self.graph["nodes"]}
        for _ in depth:
            for k in self.graph["links"]:
                depth[k["to"]] = max(depth[k["to"]], depth[k["from"]] + 1)
        columns: dict[int, list[NodeItem]] = {}
        for i, d in depth.items():
            columns.setdefault(d, []).append(self.items_[i])
        tallest = max((sum(i.height + 28 for i in c) for c in columns.values()), default=0)
        for d, column in columns.items():
            y = (tallest - sum(i.height + 28 for i in column)) / 2
            for item in sorted(column, key=lambda i: i.y()):
                item.setPos(d * (WIDTH + 60), y)
                y += item.height + 28
        self.changed_.emit()

    # —— 连线操作 ——
    def _port(self, pos: QPointF) -> tuple[NodeItem, Port, bool] | None:
        for item in self.items_.values():
            if item.sceneBoundingRect().adjusted(-8, 0, 8, 0).contains(pos) and (hit := item.port_at(item.mapFromScene(pos))):
                return item, *hit
        return None

    def mousePressEvent(self, e) -> None:
        self._before = copy.deepcopy(self.graph)
        if e.button() == Qt.MouseButton.LeftButton and (hit := self._port(e.scenePos())):
            node, port, output = hit
            if not output:  # 从已连接的输入端拖出，相当于改接
                old = next((k for k in reversed(self.graph["links"]) if k["to"] == node.id and k["in"] == port.key), None)
                if old:
                    self.edit()
                    self.graph["links"].remove(old)
                    self._rebuild_links()
                    self.changed_.emit()
                    node = self.items_[old["from"]]
                    port, output = port_of(node.cls, old["out"], True), True  # type: ignore[arg-type,assignment]
            line = LinkItem(None, port_color(port))
            self.addItem(line)
            self._drag = (node, port, output, line)
            self._route_drag(e.scenePos())
            return
        super().mousePressEvent(e)

    def _route_drag(self, pos: QPointF) -> None:
        node, port, output, line = self._drag  # type: ignore[misc]
        a = node.mapToScene(node.port_pos(port.key, output))
        line.route(a, pos) if output else line.route(pos, a)

    def mouseMoveEvent(self, e) -> None:
        if self._drag:
            self._route_drag(e.scenePos())
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e) -> None:
        if self._drag:
            node, port, output, line = self._drag
            self._drag = None
            self.removeItem(line)
            hit = self._port(e.scenePos())
            if hit and hit[0] is not node:
                other, other_port, other_out = hit
                if other_out == output:
                    self.message.emit("请从输出端口连接到输入端口")
                    return
                (a, pa), (b, pb) = ((node, port), (other, other_port)) if output else ((other, other_port), (node, port))
                if problem := self.add_link({"from": a.id, "out": pa.key, "to": b.id, "in": pb.key}):
                    self.message.emit(problem)
            return
        super().mouseReleaseEvent(e)
        if self._before is not None and self._before != self.graph:  # 拖动节点后记入撤销
            self._undo.append(self._before)
            self._redo.clear()
            self.changed_.emit()
        self._before = None

    def drawBackground(self, p: QPainter, rect: QRectF) -> None:
        p.fillRect(rect, QColor(theme.current.canvas))
        p.setPen(QPen(QColor(theme.current.border), 1.4))
        step = 26 if p.worldTransform().m11() > 0.5 else 104
        x0, y0 = int(rect.left() // step) * step, int(rect.top() // step) * step
        p.drawPoints([QPointF(x, y) for x in range(x0, int(rect.right()) + step, step) for y in range(y0, int(rect.bottom()) + step, step)])


class FlowView(QGraphicsView):
    dropped = Signal(str, QPointF)

    def __init__(self, scene: FlowScene):
        super().__init__(scene)
        self.setAcceptDrops(True)
        self.setFrameShape(QGraphicsView.Shape.NoFrame)
        self.setDragMode(QGraphicsView.DragMode.RubberBandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.SmartViewportUpdate)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSceneRect(-5000, -5000, 12000, 12000)
        self._pan: QPointF | None = None
        self.menu = None  # 右键菜单回调，由页面设置

    @property
    def flow(self) -> FlowScene:
        return self.scene()  # type: ignore[return-value]

    def fit(self) -> None:
        if not self.flow.items_:
            self.resetTransform()
            self.centerOn(300, 150)
            return
        rect = self.flow.itemsBoundingRect().adjusted(-40, -40, 40, 40)
        self.fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)
        if self.transform().m11() > 1.1:
            self.resetTransform()
            self.centerOn(rect.center())

    def wheelEvent(self, e) -> None:
        k = 1.15 if e.angleDelta().y() > 0 else 1 / 1.15
        if 0.2 < self.transform().m11() * k < 3:
            self.scale(k, k)

    def mousePressEvent(self, e) -> None:
        if e.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            self._pan = self._press = e.position()
            return
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e) -> None:
        if self._pan is not None:
            d = e.position() - self._pan
            self._pan = e.position()
            for bar, v in ((self.horizontalScrollBar(), d.x()), (self.verticalScrollBar(), d.y())):
                bar.setValue(bar.value() - round(v))
            return
        hit = self.flow._port(self.mapToScene(e.position().toPoint()))
        self.viewport().setCursor(Qt.CursorShape.CrossCursor if hit else Qt.CursorShape.ArrowCursor)
        if hit:
            self.viewport().setToolTip(f"{hit[1].name}（{'、'.join(TYPE_NAMES[t] for t in hit[1].types)}）")
        else:
            self.viewport().setToolTip("")
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e) -> None:
        if self._pan is not None:
            moved = (e.position() - self._press).manhattanLength() > 4
            self._pan = None
            if e.button() == Qt.MouseButton.RightButton and not moved and self.menu:
                self.menu(e.globalPosition().toPoint(), self.mapToScene(e.position().toPoint()))
            return
        super().mouseReleaseEvent(e)

    def contextMenuEvent(self, e) -> None:
        e.accept()  # 右键单击在 mouseReleaseEvent 中处理，拖动时用于平移

    def keyPressEvent(self, e) -> None:
        ctrl = bool(e.modifiers() & Qt.KeyboardModifier.ControlModifier)
        key = e.key()
        if key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.flow.delete_selected()
        elif ctrl and key == Qt.Key.Key_Z:
            self.flow.undo(bool(e.modifiers() & Qt.KeyboardModifier.ShiftModifier))
        elif ctrl and key == Qt.Key.Key_Y:
            self.flow.undo(True)
        elif ctrl and key == Qt.Key.Key_C:
            self.flow.copy()
        elif ctrl and key == Qt.Key.Key_V:
            self.flow.paste()
        elif ctrl and key == Qt.Key.Key_A:
            for i in self.flow.items_.values():
                i.setSelected(True)
        else:
            super().keyPressEvent(e)
            return
        e.accept()

    def dragEnterEvent(self, e) -> None:
        if e.mimeData().hasFormat(MIME):
            e.acceptProposedAction()

    dragMoveEvent = dragEnterEvent

    def dropEvent(self, e) -> None:
        kind = bytes(e.mimeData().data(MIME)).decode()
        self.dropped.emit(kind, self.mapToScene(e.position().toPoint()))
        e.acceptProposedAction()


