"""标注画布与数据集标注页。"""

from __future__ import annotations

import copy
import threading
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QImage, QImageReader, QKeySequence, QPainter, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFormLayout, QInputDialog, QLabel, QListWidget, QListWidgetItem,
    QMenu, QProgressDialog, QSpinBox, QSplitter, QVBoxLayout, QWidget)

from ..ai.detector import Detector, DetectParams, ModelError
from ..core.imgio import imread
from ..core.log import log, op_log
from ..training.dataset import SPLITS, Box, Dataset, DatasetError, make_demo_dataset
from . import theme
from .dialogs import buttons
from .image_view import ImageView
from .overlay import OverlayPainter, class_color
from .panels import ModelPicker
from .widgets import button, confirm, fill_table, info, muted, row, table

if TYPE_CHECKING:
    from .main_window import MainWindow

HANDLE = 5


class AnnotateView(ImageView):
    """左键在空白处拖动画框；点击选中，拖动移动，拖角点缩放；中键/右键平移。"""

    changed = Signal()
    selected = Signal(int)

    def __init__(self) -> None:
        super().__init__()
        self.boxes: list[list[float]] = []  # [类别, x1, y1, x2, y2] 像素
        self.names: list[str] = []
        self.current = -1
        self.draw_class = 0
        self._drag: tuple[str, QPointF, list[float]] | None = None
        self._undo: list[list[list[float]]] = []
        self.placeholder = "请选择或导入图片"

    def load(self, image, boxes: list[list[float]]) -> None:
        self.set_image(image)
        self.fit()
        self.boxes, self.current = boxes, -1
        self._undo.clear()
        self._drag = None
        self.update()

    def push_undo(self) -> None:
        self._undo.append(copy.deepcopy(self.boxes))
        del self._undo[:-100]

    def undo(self) -> None:
        if self._undo:
            self.boxes = self._undo.pop()
            self.select(-1)
            self.changed.emit()

    def select(self, index: int) -> None:
        self.current = index
        self.selected.emit(index)
        self.update()

    def delete_current(self) -> None:
        if 0 <= self.current < len(self.boxes):
            self.push_undo()
            del self.boxes[self.current]
            self.select(-1)
            self.changed.emit()

    def set_class(self, cls: int) -> None:
        self.draw_class = cls
        if 0 <= self.current < len(self.boxes) and self.boxes[self.current][0] != cls:
            self.push_undo()
            self.boxes[self.current][0] = cls
            self.changed.emit()
        self.update()

    def nudge(self, dx: int, dy: int) -> None:
        if 0 <= self.current < len(self.boxes) and self._image is not None:
            self.push_undo()
            b = self.boxes[self.current]
            dx = min(max(dx, -b[1]), self._image.width() - b[3])
            dy = min(max(dy, -b[2]), self._image.height() - b[4])
            b[1], b[3], b[2], b[4] = b[1] + dx, b[3] + dx, b[2] + dy, b[4] + dy
            self.changed.emit()
            self.update()

    def _hit(self, pos: QPointF) -> tuple[int, str]:
        """返回命中的框与部位：角点优先，其次面积最小的框。"""
        if 0 <= self.current < len(self.boxes):
            _c, x1, y1, x2, y2 = self.boxes[self.current]
            for name, x, y in (("tl", x1, y1), ("tr", x2, y1), ("bl", x1, y2), ("br", x2, y2)):
                p = self.to_widget(x, y)
                if abs(p.x() - pos.x()) <= HANDLE + 2 and abs(p.y() - pos.y()) <= HANDLE + 2:
                    return self.current, name
        x, y = self.to_image(pos)
        inside = [(abs((b[3] - b[1]) * (b[4] - b[2])), i) for i, b in enumerate(self.boxes) if b[1] <= x <= b[3] and b[2] <= y <= b[4]]
        return (min(inside)[1], "move") if inside else (-1, "")

    def mousePressEvent(self, e) -> None:
        if self._image is None or e.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(e)
            return
        index, part = self._hit(e.position())
        if index >= 0 and not e.modifiers() & Qt.KeyboardModifier.ShiftModifier:  # 按住 Shift 可在已有框内画新框
            self.select(index)
            self.push_undo()
            self._drag = (part, e.position(), list(self.boxes[index]))
        elif not self.names:
            info(self, "没有类别", "请先在右侧添加至少一个类别。")
        else:
            x, y = self._clamped(e.position())
            self.push_undo()
            self.boxes.append([self.draw_class, x, y, x, y])
            self.select(len(self.boxes) - 1)
            self._drag = ("new", e.position(), [self.draw_class, x, y, x, y])

    def mouseMoveEvent(self, e) -> None:
        if self._drag is None:
            super().mouseMoveEvent(e)
            if self._image is not None and self._pan_from is None:
                part = self._hit(e.position())[1]
                self.setCursor({"": Qt.CursorShape.CrossCursor, "move": Qt.CursorShape.SizeAllCursor, "tl": Qt.CursorShape.SizeFDiagCursor,
                                "br": Qt.CursorShape.SizeFDiagCursor}.get(part, Qt.CursorShape.SizeBDiagCursor))
            return
        part, start, origin = self._drag
        box = self.boxes[self.current]
        x, y = self._clamped(e.position())
        if part == "move":
            assert self._image is not None
            dx, dy = (e.position().x() - start.x()) / self._zoom, (e.position().y() - start.y()) / self._zoom
            dx = min(max(dx, -origin[1]), self._image.width() - origin[3])
            dy = min(max(dy, -origin[2]), self._image.height() - origin[4])
            box[1:] = [origin[1] + dx, origin[2] + dy, origin[3] + dx, origin[4] + dy]
        else:
            if part in ("tl", "bl"):
                box[1] = x
            if part in ("tl", "tr"):
                box[2] = y
            if part in ("tr", "br", "new"):
                box[3] = x
            if part in ("bl", "br", "new"):
                box[4] = y
        self.update()

    def mouseReleaseEvent(self, e) -> None:
        if self._drag is None:
            super().mouseReleaseEvent(e)
            return
        part, _start, origin = self._drag
        self._drag = None
        b = self.boxes[self.current]
        b[1:] = [min(b[1], b[3]), min(b[2], b[4]), max(b[1], b[3]), max(b[2], b[4])]
        if min(b[3] - b[1], b[4] - b[2]) < 3:  # 误触产生的极小框
            self.boxes = self._undo.pop()
            self.select(-1)
        elif b != origin or part == "new":
            self.changed.emit()
        else:
            self._undo.pop()
        self.update()

    def mouseDoubleClickEvent(self, e) -> None:
        self.mousePressEvent(e)

    def paint_overlay(self, p: QPainter) -> None:
        painter = OverlayPainter(p, self.to_widget, self._zoom, self.font())
        for i, (c, x1, y1, x2, y2) in enumerate(self.boxes):
            color = class_color(int(c))
            rect = painter.rect(x1, y1, x2, y2)
            if i == self.current:
                fill = QColor(color)
                fill.setAlpha(45)
                p.fillRect(rect, fill)
            p.setPen(QPen(color, 2 if i == self.current else 1.4))
            p.drawRect(rect)
            painter.tag(rect.topLeft(), self.names[int(c)] if int(c) < len(self.names) else f"类别 {int(c)}", color)
            if i == self.current:
                for corner in (rect.topLeft(), rect.topRight(), rect.bottomLeft(), rect.bottomRight()):
                    p.fillRect(QRectF(corner.x() - HANDLE, corner.y() - HANDLE, 2 * HANDLE, 2 * HANDLE), QColor("#fff"))


class SplitDialog(QDialog):
    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setWindowTitle("划分数据集")
        self.train, self.val = QSpinBox(minimum=40, maximum=95, value=80, suffix=" %"), QSpinBox(minimum=5, maximum=50, value=15, suffix=" %")
        self.test = QLabel()
        for w in (self.train, self.val):
            w.valueChanged.connect(self._update)
        form = QFormLayout()
        form.addRow("训练集", self.train)
        form.addRow("验证集", self.val)
        form.addRow("测试集", self.test)
        box = QVBoxLayout(self)
        box.addLayout(form)
        box.addWidget(muted("按类别分层随机划分已标注的图片。重新划分会覆盖原有划分。"))
        self.ok = buttons(self, "划分")
        box.addWidget(self.ok)
        self._update()

    def _update(self) -> None:
        rest = 100 - self.train.value() - self.val.value()
        self.test.setText(f"{rest} %" if rest >= 0 else "比例之和超过 100%")
        self.ok.buttons()[0].setEnabled(rest >= 0) if hasattr(self, "ok") else None


class AutoLabelDialog(QDialog):
    """AI 辅助标注：用已有模型预标，结果需人工确认。"""

    def __init__(self, parent: QWidget, dataset: Dataset):
        super().__init__(parent)
        self.setWindowTitle("AI 辅助标注")
        self.setMinimumWidth(430)
        self.dataset = dataset
        self.model = ""
        self.picker = ModelPicker(self._pick)
        self.picker.refresh("")
        self.conf = QDoubleSpinBox(minimum=0.05, maximum=0.95, value=0.4, singleStep=0.05)
        self.scope = QComboBox()
        self.scope.addItem("仅未标注的图片", "unlabeled")
        self.scope.addItem("全部图片（覆盖已有标注）", "all")
        self.missing = QComboBox()
        self.missing.addItem("忽略模型中的新类别", "ignore")
        self.missing.addItem("自动添加模型中的新类别", "add")
        form = QFormLayout()
        form.addRow("模型", self.picker)
        form.addRow("置信度", self.conf)
        form.addRow("范围", self.scope)
        form.addRow("类别", self.missing)
        box = QVBoxLayout(self)
        box.addLayout(form)
        box.addWidget(muted("按类别名称对应。没有识别到目标的图片保持“未标注”。自动标注可能有误，训练前请逐张核对。"))
        box.addWidget(buttons(self, "开始标注"))

    def _pick(self, path: str) -> None:
        self.model = path
        self.picker.refresh(path)

    def accept(self) -> None:
        if not self.model:
            info(self, "没有模型", "请选择用于预标注的模型。")
            return
        super().accept()


class DatasetPage(QWidget):
    progress = Signal(int, int)
    task_done = Signal(str, str)

    def __init__(self, win: MainWindow):
        super().__init__(objectName="page")
        self.win = win
        self.data: Dataset | None = None
        self.image: Path | None = None
        self._cancel = threading.Event()

        self.combo = QComboBox()
        self.combo.setMinimumWidth(200)
        self.combo.activated.connect(lambda i: self.open(Path(self.combo.itemData(i))))
        more = button("更多", "")
        menu = QMenu(self)
        menu.addAction("打开合成缺陷示例数据集", self._demo)
        menu.addAction("清除当前图片的标注", self._clear_label)
        menu.addAction("打开数据集文件夹", lambda: self.data and win._open_path(self.data.folder))
        more.setMenu(menu)
        top = row(QLabel("数据集"), self.combo, button("新建", "add", self._create), button("导入图片", "import", self._import),
                  button("采集当前画面", "snapshot", self._capture), 1, button("AI 辅助标注", "wand", self._auto),
                  button("检查", "check", self._check), button("划分", "link", self._split), button("去训练", "train", self._train, primary=True), more)
        top.setContentsMargins(10, 8, 10, 8)

        self.filter = QComboBox()
        for text, key in (("全部图片", ""), ("未标注", "unlabeled"), ("已标注", "labeled"), *((v, k) for k, v in SPLITS.items())):
            self.filter.addItem(text, key)
        self.filter.currentIndexChanged.connect(lambda _: self._fill_images())
        self.list = QListWidget(objectName="flat")
        self.list.setIconSize(QSize(64, 48))
        self.list.setUniformItemSizes(True)
        self.list.currentItemChanged.connect(self._select_image)
        self._thumb_timer = QTimer(self, singleShot=True, interval=60)
        self._thumb_timer.timeout.connect(self._load_thumbs)
        self.list.verticalScrollBar().valueChanged.connect(lambda _: self._thumb_timer.start())
        self.list.verticalScrollBar().rangeChanged.connect(lambda *_: self._thumb_timer.start())
        self.stat = muted("", True)
        left = QWidget(objectName="panel")
        left.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        box = QVBoxLayout(left)
        box.setContentsMargins(6, 6, 6, 6)
        box.addWidget(self.filter)
        box.addWidget(self.list, 1)
        box.addWidget(self.stat)

        self.view = AnnotateView()
        self.view.changed.connect(self._save)
        self.view.selected.connect(self._box_selected)

        self.classes = QListWidget(objectName="flat")
        self.classes.currentRowChanged.connect(self._class_selected)
        self.classes.itemDoubleClicked.connect(lambda _: self._rename_class())
        self.boxes = table(["类别", "位置与大小"], 1)
        self.boxes.itemSelectionChanged.connect(self._table_selected)
        right = QWidget(objectName="panel")
        right.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        box = QVBoxLayout(right)
        box.setContentsMargins(8, 8, 8, 8)
        box.addWidget(QLabel("类别（数字键 1～9 切换）"))
        box.addWidget(self.classes, 2)
        box.addLayout(row(button("添加", "add", self._add_class), button("重命名", "", self._rename_class), button("删除", "", self._del_class), 1))
        box.addWidget(QLabel("当前图片的标注"))
        box.addWidget(self.boxes, 2)
        box.addLayout(row(button("删除选中框", "delete", self.view.delete_current), 1))
        self.confirm_empty = button("确认图中没有目标", "check", self._confirm_empty, tip="写入空标注，作为负样本参与训练")
        box.addWidget(self.confirm_empty)
        box.addWidget(muted("拖动画框　Shift＋拖动：在框内再画\nA / D：上一张 / 下一张　Delete：删除框\nCtrl+Z：撤销　方向键：微移选中框\n滚轮：缩放　右键拖动：平移"))

        split = QSplitter()
        for w in (left, self.view, right):
            split.addWidget(w)
        split.setSizes([230, 900, 260])
        split.setStretchFactor(1, 1)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addLayout(top)
        outer.addWidget(split, 1)

        for key, fn in (("A", lambda: self._go(-1)), ("D", lambda: self._go(1)), ("Delete", self.view.delete_current),
                        ("Ctrl+Z", self.view.undo), ("Left", lambda: self.view.nudge(-1, 0)), ("Right", lambda: self.view.nudge(1, 0)),
                        ("Up", lambda: self.view.nudge(0, -1)), ("Down", lambda: self.view.nudge(0, 1)),
                        *((str(n), lambda n=n: self.classes.setCurrentRow(n - 1) if n <= self.classes.count() else None) for n in range(1, 10))):
            context = self.view if key in ("Left", "Right", "Up", "Down") else self
            QShortcut(QKeySequence(key), context, fn, context=Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.task_done.connect(self._task_finished)
        self._fill_combo()

    # —— 数据集 ——
    def on_show(self) -> None:
        self._fill_combo()
        if self.data is None and self.combo.count():
            self.open(Path(self.combo.itemData(0)))

    def _fill_combo(self) -> None:
        self.combo.clear()
        for folder in Dataset.list_all():
            self.combo.addItem(folder.name, str(folder))
        if self.data:
            self.combo.setCurrentIndex(self.combo.findData(str(self.data.folder)))

    def open(self, folder: Path) -> None:
        try:
            self.data = Dataset.load(folder)
        except DatasetError as exc:
            info(self, "无法打开", str(exc), True)
            return
        self.view.names = self.data.classes
        self._fill_combo()
        self._fill_classes()
        self._fill_images()

    def _need(self) -> bool:
        if self.data is None:
            info(self, "没有数据集", "请先新建或选择数据集。")
        return self.data is not None

    def _create(self) -> None:
        name, ok = QInputDialog.getText(self, "新建数据集", "数据集名称：")
        if ok and name.strip():
            try:
                data = Dataset.create(name.strip())
            except (DatasetError, OSError) as exc:
                info(self, "无法创建", str(exc), True)
                return
            op_log.info("新建数据集：%s", data.name)
            self.open(data.folder)

    def _demo(self) -> None:
        self.win.toast("正在生成合成示例数据…")
        self.open(make_demo_dataset().folder)

    # —— 图片列表 ——
    def _fill_images(self) -> None:
        self.list.blockSignals(True)
        self.list.clear()
        assert self.data is not None
        key = self.filter.currentData()
        images = self.data.images()
        labeled = 0
        for p in images:
            done = self.data.is_labeled(p)
            labeled += done
            split = self.data.splits.get(p.name, "")
            if (key == "labeled" and not done) or (key == "unlabeled" and done) or (key in SPLITS and split != key):
                continue
            item = QListWidgetItem(p.name)
            item.setData(Qt.ItemDataRole.UserRole, str(p))
            self._style_item(item, done, split)
            self.list.addItem(item)
        self.list.blockSignals(False)
        count = {k: sum(v == k for v in self.data.splits.values()) for k in SPLITS}
        self.stat.setText(f"共 {len(images)} 张，已标注 {labeled} 张\n训练 {count['train']}　验证 {count['val']}　测试 {count['test']}"
                          + ("\n合成示例数据，不是真实工业数据" if self.data.synthetic else ""))
        if self.list.count():
            self.list.setCurrentRow(0)
        else:
            self.image = None
            self.view.load(None, [])
            self._fill_boxes()

    @staticmethod
    def _style_item(item: QListWidgetItem, done: bool, split: str) -> None:
        item.setForeground(QColor(theme.current.text if done else theme.current.muted))
        item.setToolTip(("已标注" if done else "未标注") + (f"，{SPLITS[split]}" if split else ""))

    def _select_image(self, item: QListWidgetItem | None) -> None:
        if item is None or self.data is None:
            return
        self.image = Path(item.data(Qt.ItemDataRole.UserRole))
        image = imread(self.image)
        if image is None:
            self.view.load(None, [])
            self.view.placeholder = "图片损坏，无法读取"
            return
        h, w = image.shape[:2]
        self.view.load(image, [[b.cls, *b.pixels(w, h)] for b in self.data.read(self.image)])
        self._fill_boxes()
        self._thumb_timer.start()

    def _load_thumbs(self) -> None:
        """只为可见的行读取缩略图。"""
        area = self.list.viewport().rect()
        top = self.list.itemAt(4, 4)
        for i in range(self.list.row(top) if top else 0, self.list.count()):
            it = self.list.item(i)
            if self.list.visualItemRect(it).top() > area.bottom():
                break
            if it.icon().isNull():
                it.setIcon(self._thumb(it.data(Qt.ItemDataRole.UserRole)))

    @staticmethod
    def _thumb(path: str) -> QIcon:
        reader = QImageReader(path)
        reader.setAutoTransform(False)
        reader.setScaledSize(reader.size().scaled(64, 48, Qt.AspectRatioMode.KeepAspectRatio))
        image: QImage = reader.read()
        return QIcon(QPixmap.fromImage(image))

    def _go(self, step: int) -> None:
        r = self.list.currentRow() + step
        if 0 <= r < self.list.count():
            self.list.setCurrentRow(r)

    def _import(self) -> None:
        if not self._need():
            return
        files, _ = QFileDialog.getOpenFileNames(self, "导入图片", "", "图片 (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)")
        if not files:
            return
        dialog = self._progress("正在导入图片", len(files))
        assert self.data is not None
        added, duplicate, broken = self.data.import_images(files, lambda i, _n: self._step(dialog, i))  # type: ignore[arg-type]
        dialog.close()
        self._fill_images()
        self.win.toast(f"导入 {added} 张，跳过重复 {duplicate} 张、损坏 {broken} 张")

    def _progress(self, title: str, total: int) -> QProgressDialog:
        d = QProgressDialog(title, "取消", 0, total, self, windowTitle=title)
        d.setWindowModality(Qt.WindowModality.WindowModal)
        d.setMinimumDuration(400)
        return d

    @staticmethod
    def _step(dialog: QProgressDialog, value: int) -> None:
        dialog.setValue(value)

    def _capture(self) -> None:
        if not self._need():
            return
        image = self.win.raw_image()
        if image is None:
            info(self, "没有画面", "请先在检测页打开相机或视频，再回到这里采集。")
            return
        assert self.data is not None
        path = self.data.add_capture(image)
        self._fill_images()
        for i in range(self.list.count()):
            if self.list.item(i).text() == path.name:
                self.list.setCurrentRow(i)
        self.win.toast(f"已采集：{path.name}")

    # —— 标注 ——
    def _save(self) -> None:
        if self.data is None or self.image is None or self.view.array is None:
            return
        h, w = self.view.array.shape[:2]
        self.data.write(self.image, [Box.from_pixels(int(b[0]), *b[1:], w, h) for b in self.view.boxes])
        self._mark_labeled()
        self._fill_boxes()

    def _mark_labeled(self) -> None:
        item = self.list.currentItem()
        if item and self.data and self.image:
            self._style_item(item, self.data.is_labeled(self.image), self.data.splits.get(self.image.name, ""))

    def _confirm_empty(self) -> None:
        if self.data is None or self.image is None:
            return
        if self.view.boxes and not confirm(self, "清除标注框", "当前图片已有标注框，确定清除并标为没有目标？"):
            return
        self.view.push_undo()
        self.view.boxes = []
        self.view.select(-1)
        self._save()
        self._go(1)

    def _clear_label(self) -> None:
        if self.data and self.image and confirm(self, "清除标注", f"清除 {self.image.name} 的标注，并恢复为“未标注”？"):
            self.data.clear_label(self.image)
            self.view.boxes = []
            self.view.select(-1)
            self._mark_labeled()
            self._fill_boxes()

    def _fill_boxes(self) -> None:
        names = self.data.classes if self.data else []
        fill_table(self.boxes, [[names[int(b[0])] if int(b[0]) < len(names) else "？", f"({b[1]:.0f}, {b[2]:.0f})  {b[3] - b[1]:.0f}×{b[4] - b[2]:.0f}"]
                                for b in self.view.boxes])

    def _table_selected(self) -> None:
        r = self.boxes.currentRow()
        if r >= 0 and r != self.view.current:
            self.view.select(r)

    def _box_selected(self, i: int) -> None:
        self.boxes.blockSignals(True)
        self.boxes.selectRow(i) if i >= 0 else self.boxes.clearSelection()
        self.boxes.blockSignals(False)
        if i >= 0:
            self.classes.blockSignals(True)
            self.classes.setCurrentRow(int(self.view.boxes[i][0]))
            self.classes.blockSignals(False)
            self.view.draw_class = int(self.view.boxes[i][0])

    # —— 类别 ——
    def _fill_classes(self) -> None:
        assert self.data is not None
        self.classes.blockSignals(True)
        self.classes.clear()
        for i, name in enumerate(self.data.classes):
            swatch = QPixmap(12, 12)
            swatch.fill(class_color(i))
            self.classes.addItem(QListWidgetItem(QIcon(swatch), f"{i + 1}  {name}"))
        self.classes.blockSignals(False)
        self.view.names = self.data.classes
        if self.data.classes:
            self.classes.setCurrentRow(min(self.view.draw_class, len(self.data.classes) - 1))
        self.view.update()

    def _class_selected(self, r: int) -> None:
        if r >= 0:
            self.view.set_class(r)

    def _class_action(self, fn) -> None:
        try:
            fn()
        except DatasetError as exc:
            info(self, "无法修改类别", str(exc), True)
        self._fill_classes()
        self._fill_boxes()

    def _add_class(self) -> None:
        if self._need():
            name, ok = QInputDialog.getText(self, "添加类别", "类别名称：")
            if ok:
                self._class_action(lambda: self.data.add_class(name))  # type: ignore[union-attr]

    def _rename_class(self) -> None:
        r = self.classes.currentRow()
        if self.data and r >= 0:
            name, ok = QInputDialog.getText(self, "重命名类别", "类别名称：", text=self.data.classes[r])
            if ok:
                self._class_action(lambda: self.data.rename_class(r, name))  # type: ignore[union-attr]

    def _del_class(self) -> None:
        r = self.classes.currentRow()
        if self.data and r >= 0:
            n = self.data.class_usage()[r]
            if confirm(self, "删除类别", f"删除类别“{self.data.classes[r]}”及其 {n} 个标注框？此操作不能撤销。", "删除"):
                self._class_action(lambda: self.data.remove_class(r))  # type: ignore[union-attr]
                self._select_image(self.list.currentItem())

    # —— 工具 ——
    def _check(self) -> None:
        if not self._need():
            return
        assert self.data is not None
        issues = self.data.check()
        dialog = QDialog(self, windowTitle="数据集检查")
        dialog.resize(680, 420)
        t = table(["级别", "图片", "问题"], 2)
        t.setColumnWidth(1, 180)
        p = theme.current
        fill_table(t, [["错误" if i.level == "error" else "提醒", i.image or None, i.text] for i in issues],
                   {(r, 0): p.ng if i.level == "error" else p.unknown for r, i in enumerate(issues)})
        errors = sum(i.level == "error" for i in issues)
        box = QVBoxLayout(dialog)
        box.addWidget(QLabel(f"{errors} 个错误，{len(issues) - errors} 个提醒。" + ("错误必须处理后才能训练。" if errors else "可以开始训练。")
                             if issues else "没有发现问题，可以开始训练。"))
        box.addWidget(t, 1)
        box.addWidget(buttons(dialog, "关闭", ""))
        dialog.exec()

    def _split(self) -> None:
        if not self._need():
            return
        dialog = SplitDialog(self)
        if dialog.exec():
            try:
                counts = self.data.split(dialog.train.value() / 100, dialog.val.value() / 100)  # type: ignore[union-attr]
            except DatasetError as exc:
                info(self, "无法划分", str(exc), True)
                return
            self._fill_images()
            self.win.toast("划分完成：" + "，".join(f"{SPLITS[k]} {counts.get(k, 0)} 张" for k in SPLITS))

    def _train(self) -> None:
        self.win.show_page("train")
        if self.data:
            self.win.pages["train"].select_dataset(self.data.folder)  # type: ignore[attr-defined]

    def _auto(self) -> None:
        if not self._need():
            return
        assert self.data is not None
        dialog = AutoLabelDialog(self, self.data)
        if not dialog.exec():
            return
        targets = [p for p in self.data.images() if dialog.scope.currentData() == "all" or not self.data.is_labeled(p)]
        if not targets:
            info(self, "无需标注", "没有符合条件的图片。")
            return
        bar = self._progress("AI 辅助标注", len(targets))
        bar.canceled.connect(self._cancel.set)
        self.progress.connect(lambda i, _n: bar.setValue(i))
        self._bar = bar
        self._cancel.clear()
        args = (self.data, targets, dialog.model, dialog.conf.value(), dialog.missing.currentData() == "add", self.win.session.settings.get("device.prefer"))
        threading.Thread(target=self._auto_work, args=args, daemon=True).start()

    def _auto_work(self, data: Dataset, targets: list[Path], model: str, conf: float, add: bool, prefer: str) -> None:
        try:
            labeled, boxes = auto_label(data, targets, model, conf, add, prefer, self._cancel, self.progress.emit)
            self.task_done.emit(f"已自动标注 {labeled} 张图片，共 {boxes} 个框，请逐张核对", "")
        except (ModelError, OSError) as exc:
            self.task_done.emit("", str(exc))

    def _task_finished(self, message: str, error: str) -> None:
        self._bar.close()
        self.progress.disconnect()
        assert self.data is not None
        self.open(self.data.folder)
        if error:
            info(self, "自动标注失败", error, True)
        else:
            self.win.toast(message)

    def restyle(self) -> None:
        if self.data:
            self._fill_images()


def auto_label(data: Dataset, targets: list[Path], model: str, conf: float, add: bool, prefer: str = "auto",
               cancel: threading.Event | None = None, progress=lambda i, n: None) -> tuple[int, int]:
    """用模型预标注。返回（标注图片数, 框数）。"""
    detector = Detector(prefer)
    detector.load(model)
    labeled = total = 0
    for i, path in enumerate(targets, 1):
        if cancel is not None and cancel.is_set():
            break
        image = imread(path)
        if image is None:
            continue
        h, w = image.shape[:2]
        boxes = []
        for d in detector.predict(image, DetectParams(conf=conf)):
            if d.label not in data.classes:
                if not add:
                    continue
                data.add_class(d.label)
            boxes.append(Box.from_pixels(data.classes.index(d.label), *d.box, w, h))
        if boxes:
            data.write(path, boxes)
            labeled += 1
            total += len(boxes)
        progress(i, len(targets))
    log.info("AI 辅助标注：%d 张图片，%d 个框", labeled, total)
    return labeled, total
