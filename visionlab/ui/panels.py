"""右侧参数面板：每种检测模式一个面板，全部绑定到当前检测方案。"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QDialog, QFileDialog, QInputDialog, QLabel, QLineEdit, QPlainTextEdit, QTableWidgetItem, QVBoxLayout, QWidget)

from ..ai.detector import COCO_ZH, TASK_NAMES
from ..ai.ocr import REGEX_PRESETS
from ..core import paths
from ..core.imgio import imread, imwrite
from ..core.types import FrameResult
from ..project.project import safe_name
from ..vision import ops
from .widgets import (Binder, CheckList, Panel, Section, button, fill_table, guard_wheel, info, muted, row, table, tool_button)

if TYPE_CHECKING:
    from .main_window import MainWindow

MODEL_FILTER = "模型文件 (*.pt *.onnx)"
IMAGE_FILTER = "图片 (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)"


def list_models() -> list[Path]:
    """预训练模型目录与用户模型目录中的全部模型。"""
    out: list[Path] = []
    for folder in (paths.bundled_models_dir(), paths.models_dir()):
        if folder.exists():
            out += sorted(p for p in folder.rglob("*") if p.suffix.lower() in (".pt", ".onnx"))
    return out


class ModelPicker(QWidget):
    """模型选择：下拉列表 + 浏览。"""

    def __init__(self, on_pick: Callable[[str], None]):
        super().__init__()
        self._on_pick = on_pick
        self.combo = QComboBox()
        self.combo.setMinimumWidth(80)
        self.combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        guard_wheel(self.combo)
        self.combo.activated.connect(lambda i: self._on_pick(self.combo.itemData(i) or ""))
        box = row(self.combo, tool_button("folder", "浏览模型文件", self._browse), spacing=2)
        box.setStretch(0, 1)
        self.setLayout(box)

    def refresh(self, current: str) -> None:
        self.combo.blockSignals(True)
        self.combo.clear()
        self.combo.addItem("（未选择）", "")
        files = list_models()
        if current and Path(current) not in files:
            files.append(Path(current))
        for f in files:
            missing = "" if f.exists() else "（文件不存在）"
            self.combo.addItem(f.name + missing, str(f))
            self.combo.setItemData(self.combo.count() - 1, str(f), Qt.ItemDataRole.ToolTipRole)
        self.combo.setCurrentIndex(max(0, self.combo.findData(current)))
        self.combo.blockSignals(False)

    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择模型", str(paths.models_dir()), MODEL_FILTER)
        if path:
            self._on_pick(str(Path(path)))


class ModePanel(Panel):
    def __init__(self, win: MainWindow):
        super().__init__()
        self.win, self.session = win, win.session
        self.bind = Binder(self.session.get, self.session.set)
        self.build()
        self.session.scheme_changed.connect(self.bind.reload)

    def build(self) -> None:
        raise NotImplementedError

    def section(self, title: str, expanded: bool = True) -> Section:
        return self.add(Section(title, expanded))  # type: ignore[return-value]

    def roi_row(self, section: Section, path: str) -> None:
        """检测区域的框选、清除与当前值显示。"""
        text = QLabel()

        def show() -> None:
            roi = self.session.get(path)
            text.setText(f"{roi[2]}×{roi[3]}，起点 ({roi[0]}, {roi[1]})" if roi else "整幅图像")

        def picked(points: list) -> None:
            (x1, y1), (x2, y2) = points
            self.session.set(path, [int(x1), int(y1), int(x2 - x1), int(y2 - y1)])
            show()

        def clear() -> None:
            self.session.set(path, None)
            show()

        section.field("检测区域", text)
        section.add(row(button("框选区域", "rect", lambda: self.win.pick("rect", "拖动鼠标框选检测区域", picked)),
                        button("清除", "", clear), 1))
        self.bind.on_reload(show)


class DetectPanel(ModePanel):
    def build(self) -> None:
        s = self.section("模型")
        self.picker = ModelPicker(self._pick_model)
        s.field("模型文件", self.picker)
        self.model_info = muted()
        s.add(self.model_info)
        s = self.section("检测参数")
        s.field("置信度", self.bind.number("detect.conf", 0.01, 1.0, 0.01, 2), "低于该值的目标不显示")
        self.iou = s.field("IoU 阈值", self.bind.number("detect.iou", 0.05, 0.95, 0.01, 2), "重叠框合并阈值，数值越小合并越多")
        s.field("输入尺寸", self.bind.combo("detect.imgsz", [(str(v), v) for v in (320, 480, 640, 800, 960, 1280)]),
                "尺寸越大对小目标越有利，速度越慢")
        self.roi_row(s, "detect.roi")
        s = self.section("类别筛选")
        self.filter = QLineEdit(placeholderText="搜索类别")
        self.filter.textChanged.connect(self._filter)
        self.classes = CheckList()
        self.classes.setMinimumHeight(170)
        self.classes.changed.connect(self._classes_changed)
        s.add(self.filter)
        s.add(self.classes)
        s.add(row(button("全选", "", lambda: self.classes.set_all(True)),
                  button("全不选", "", lambda: self.classes.set_all(False)), 1))
        s = self.section("合格标准", False)
        s.add(muted("按目标数量判定。不设置规则时只显示检测结果，不产生合格判定，也不写入检测记录。"))
        self.rules = table(["类别", "最少", "最多"], 0, editable=True)
        self.rules.setFixedHeight(118)
        self.rules.itemChanged.connect(self._rules_edited)
        s.add(self.rules)
        s.add(row(button("添加规则", "add", self._add_rule), button("删除", "", self._del_rule), 1))
        self.bind.on_reload(self._reload)
        self.session.model_loaded.connect(lambda _: self._reload())
        self.session.model_failed.connect(lambda _: self._reload())

    def _reload(self) -> None:
        current = self.session.get("detect.model")
        self.picker.refresh(current)
        det = self.session.detector
        loaded = det.info if det.info and det.info.path == current else None
        if loaded is None:
            self.model_info.setText("模型尚未加载" if current else "请选择模型")
            self.classes.fill({}, None)
        else:
            kind = "通用预训练模型，只能识别 COCO 日常物体，不能用于缺陷判定" if loaded.is_generic else "自定义模型"
            text = f"{TASK_NAMES[loaded.task]}，{len(loaded.names)} 个类别\n{kind}"
            if loaded.end2end:
                text += "\n该模型不使用 NMS，IoU 阈值不起作用"
            self.model_info.setText(text)
            self.classes.fill(det.display_names(), self.session.get("detect.classes"))
        self.iou.setEnabled(not (loaded and loaded.end2end))
        self._show_rules()

    def _pick_model(self, path: str) -> None:
        if not path:
            return
        self.session.set("detect.classes", None)
        self.session.set("detect.model", path)
        self.model_info.setText("正在加载模型…")
        self.session.load_model(path)

    def _filter(self, text: str) -> None:
        for i in range(self.classes.count()):
            self.classes.item(i).setHidden(text.strip() not in self.classes.item(i).text())

    def _classes_changed(self) -> None:
        self.session.set("detect.classes", self.classes.value())

    def _show_rules(self) -> None:
        self.rules.blockSignals(True)
        rules = self.session.get("detect.rules")
        self.rules.setRowCount(len(rules))
        for r, rule in enumerate(rules):
            for c, value in enumerate((rule["label"], rule.get("min", 0), "不限" if rule.get("max") is None else rule["max"])):
                self.rules.setItem(r, c, QTableWidgetItem(str(value)))
        self.rules.blockSignals(False)

    def _rules_edited(self) -> None:
        rules = []
        for r in range(self.rules.rowCount()):
            texts = [self.rules.item(r, c).text().strip() if self.rules.item(r, c) else "" for c in range(3)]
            rules.append({"label": texts[0], "min": int(texts[1]) if texts[1].isdigit() else 0,
                          "max": int(texts[2]) if texts[2].isdigit() else None})
        self.session.set("detect.rules", rules)
        self._show_rules()

    def _add_rule(self) -> None:
        names = list(self.session.detector.display_names().values()) or list(COCO_ZH.values())
        name, ok = QInputDialog.getItem(self, "添加规则", "目标类别：", names, 0, False)
        if ok:
            self.session.set("detect.rules", [*self.session.get("detect.rules"), {"label": name, "min": 1, "max": None}])
            self._show_rules()

    def _del_rule(self) -> None:
        r = self.rules.currentRow()
        if r >= 0:
            rules = list(self.session.get("detect.rules"))
            del rules[r]
            self.session.set("detect.rules", rules)
            self._show_rules()


class DefectPanel(ModePanel):
    def build(self) -> None:
        s = self.section("合格品模板")
        s.add(muted("传统算法以一张合格品图片为基准进行对比。"))
        self.preview = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
        self.preview.setFixedHeight(120)
        s.add(self.preview)
        s.add(row(button("用当前画面", "snapshot", self._from_view), button("选择图片", "image", self._from_file), 1))
        s = self.section("产品定位", False)
        s.field("分割方法", self.bind.combo("defect.segment.method", [("自动阈值", "otsu"), ("固定阈值", "fixed"), ("自适应", "adaptive")]))
        s.field("固定阈值", self.bind.number("defect.segment.value", 0, 255))
        s.add(self.bind.check("defect.segment.invert", "产品比背景暗"))
        s.field("最小面积", self.bind.number("defect.segment.min_area", 100, 500000, 100, 0, " px²"))
        s.field("清晰度下限", self.bind.number("defect.quality.min_sharpness", 0, 200, 1, 1), "低于该值判为“无法可靠判断”")
        s = self.section("表面缺陷（划痕、裂纹、污渍）")
        s.add(self.bind.check("defect.surface.enabled", "启用图像差分"))
        s.field("灰度差阈值", self.bind.number("defect.surface.threshold", 5, 120), "与模板的灰度差超过该值视为异常")
        s.field("最小面积", self.bind.number("defect.surface.min_area", 1, 2000, 1, 0, " px²"))
        s.field("边缘余量", self.bind.number("defect.surface.edge_margin", 0, 40, 1, 0, " px"), "忽略轮廓附近的像素，避免对齐误差造成误报")
        s = self.section("外形（缺角、破损、装配）")
        s.add(self.bind.check("defect.contour.enabled", "启用轮廓对比"))
        s.field("最小面积", self.bind.number("defect.contour.min_area", 20, 5000, 10, 0, " px²"))
        s = self.section("零件缺失与装配")
        s.add(self.bind.check("defect.parts.enabled", "启用部件匹配"))
        s.field("匹配得分", self.bind.number("defect.parts.min_score", 0.3, 0.99, 0.01, 2))
        self.parts = table(["部件", "区域"], 1)
        self.parts.setFixedHeight(96)
        s.add(self.parts)
        s.add(row(button("在模板上框选", "rect", self._add_part), button("删除", "", self._del_part), 1))
        s = self.section("颜色")
        s.add(self.bind.check("defect.color.enabled", "启用颜色对比"))
        s.field("允许色差", self.bind.number("defect.color.max_delta_e", 0.5, 40, 0.5, 1, " ΔE"), "CIEDE2000 色差，2～3 为肉眼可察觉")
        s = self.section("尺寸")
        s.add(self.bind.check("defect.size.enabled", "启用尺寸公差检查"))
        self.tolerance = ToleranceTable(self, "defect.size.tolerances")
        s.add(self.tolerance)
        s = self.section("深度学习")
        s.add(self.bind.check("defect.deep.enabled", "启用缺陷检测模型"))
        self.picker = ModelPicker(self._pick_model)
        s.field("缺陷模型", self.picker)
        s.field("置信度", self.bind.number("defect.deep.conf", 0.05, 0.95, 0.01, 2))
        s.add(muted("必须使用针对本产品训练的模型。通用预训练模型会被判为“无法可靠判断”。"))
        self.bind.on_reload(self._reload)

    def _reload(self) -> None:
        self.picker.refresh(self.session.get("defect.model"))
        items = self.session.get("defect.parts.items")
        fill_table(self.parts, [[i["name"], "{2}×{3} @ ({0}, {1})".format(*i["roi"])] for i in items])
        path = self.session.get("defect.template")
        image = imread(path) if path else None
        if image is None:
            self.preview.setText("模板图片不存在" if path else "尚未设置模板")
        else:
            from PySide6.QtGui import QPixmap

            from .overlay import to_qimage

            self.preview.setPixmap(QPixmap.fromImage(to_qimage(image)).scaled(
                300, 116, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        self.tolerance.reload()

    def _pick_model(self, path: str) -> None:
        self.session.set("defect.model", path)

    def _set_template(self, image: np.ndarray) -> None:
        folder = self.session.project.folder or paths.sub("templates")
        path = Path(folder) / "templates" / f"{safe_name(self.session.scheme['name'])}_模板.png"
        n = 2
        while path.exists():  # 不覆盖旧模板，其他方案可能仍在使用
            path = path.with_name(f"{safe_name(self.session.scheme['name'])}_模板{n}.png")
            n += 1
        imwrite(path, image)
        self.session.set("defect.color.ref_lab", None)
        self.session.set("defect.template", str(path))
        self._reload()

    def _from_view(self) -> None:
        if self.win.view.array is None:
            info(self, "没有图像", "请先打开相机或图片。")
        else:
            self._set_template(self.win.view.array.copy())

    def _from_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择合格品图片", "", IMAGE_FILTER)
        if path:
            image = imread(path)
            if image is None:
                info(self, "无法读取", "图片损坏或格式不受支持。", True)
            else:
                self._set_template(image)

    def _add_part(self) -> None:
        image = imread(self.session.get("defect.template")) if self.session.get("defect.template") else None
        if image is None:
            info(self, "没有模板", "请先设置合格品模板。")
            return
        from .dialogs import PickDialog

        dialog = PickDialog(self, image, "rect", "在模板上框选一个部件")
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        (x1, y1), (x2, y2) = dialog.points
        name, ok = QInputDialog.getText(self, "部件名称", "名称：", text=f"部件{len(self.session.get('defect.parts.items')) + 1}")
        if ok and name.strip():
            item = {"name": name.strip(), "roi": [int(x1), int(y1), int(x2 - x1), int(y2 - y1)]}
            self.session.set("defect.parts.items", [*self.session.get("defect.parts.items"), item])
            self._reload()

    def _del_part(self) -> None:
        r = self.parts.currentRow()
        if r >= 0:
            items = list(self.session.get("defect.parts.items"))
            del items[r]
            self.session.set("defect.parts.items", items)
            self._reload()


class ToleranceTable(QWidget):
    """公差表：标称值、下偏差、上偏差与单位。"""

    def __init__(self, panel: ModePanel, path: str):
        super().__init__()
        self.panel, self.path = panel, path
        self.table = table(["项目", "标称", "−", "+", "单位"], 0, editable=True)
        for c, w in ((1, 58), (2, 44), (3, 44), (4, 42)):
            self.table.setColumnWidth(c, w)
        self.table.setFixedHeight(140)
        self.table.itemChanged.connect(self._edited)
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(self.table)
        box.addLayout(row(button("由当前结果添加", "add", self._add), button("删除", "", self._delete), 1))

    def reload(self) -> None:
        self.table.blockSignals(True)
        data = self.panel.session.get(self.path)
        self.table.setRowCount(len(data))
        for r, (name, t) in enumerate(data.items()):
            for c, value in enumerate((name, f"{t['nominal']:g}", f"{t['minus']:g}", f"{t['plus']:g}", t["unit"])):
                item = QTableWidgetItem(value)
                if c in (0, 4):
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.table.setItem(r, c, item)
        self.table.blockSignals(False)

    def _edited(self) -> None:
        old = self.panel.session.get(self.path)
        data = {}
        for r in range(self.table.rowCount()):
            name, unit = self.table.item(r, 0).text(), self.table.item(r, 4).text()
            values = {}
            for c, key in ((1, "nominal"), (2, "minus"), (3, "plus")):
                try:
                    values[key] = float(self.table.item(r, c).text())
                except ValueError:
                    values[key] = old[name][key]
            data[name] = {**values, "unit": unit}
        self.panel.session.set(self.path, data)
        self.reload()

    def _add(self) -> None:
        from .dialogs import ToleranceDialog

        result = self.panel.win.view.result
        items = list(result.measurements) if result else []
        if not items:
            info(self, "没有测量结果", "请先启用测量并开始检测，得到测量结果后再添加公差。")
            return
        dialog = ToleranceDialog(self, items)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            name, tol = dialog.value()
            self.panel.session.set(self.path, {**self.panel.session.get(self.path), name: tol})
            self.reload()

    def _delete(self) -> None:
        r = self.table.currentRow()
        if r >= 0:
            data = dict(self.panel.session.get(self.path))
            data.pop(self.table.item(r, 0).text(), None)
            self.panel.session.set(self.path, data)
            self.reload()


class MeasurePanel(ModePanel):
    TOOLS = [("line", "distance", "两点距离", "line", "按住左键从起点拖到终点"),
             ("caliper", "caliper", "边缘卡尺", "line", "画一条穿过工件两侧边缘的线，自动定位边缘"),
             ("angle", "angle", "角度", "point3", "依次点击：边上一点、顶点、另一边上一点"),
             ("circle", "circle", "三点圆", "point3", "在圆周上点击三个点"),
             ("polygon", "polygon", "面积周长", "polygon", "依次点击各顶点，双击结束")]

    def build(self) -> None:
        s = self.section("标定")
        self.calib = QLabel(wordWrap=True)
        s.add(self.calib)
        s.add(row(button("相机标定…", "calib", self.win.open_calibration), button("适用条件", "help", self._limits), 1))
        s = self.section("手动测量")
        s.add(muted("测量项保存在方案中，对每一帧重复执行。"))
        for icon, kind, name, tool, hint in self.TOOLS:
            b = button(name, icon, lambda k=kind, n=name, t=tool, h=hint: self._draw(k, n, t, h), tip=hint)
            b.setStyleSheet("text-align: left;")
            s.add(b)
        self.items = table(["名称", "类型"], 0)
        self.items.setFixedHeight(120)
        s.add(self.items)
        s.add(row(button("删除", "delete", self._delete), button("全部清除", "", self._clear), 1))
        s = self.section("自动测量")
        s.add(self.bind.check("measure.auto", "自动测量最大目标的长宽、面积、周长与孔径"))
        s.field("分割方法", self.bind.combo("measure.segment.method", [("自动阈值", "otsu"), ("固定阈值", "fixed"), ("自适应", "adaptive")]))
        s.field("固定阈值", self.bind.number("measure.segment.value", 0, 255))
        s.add(self.bind.check("measure.segment.invert", "工件比背景暗"))
        s = self.section("尺寸公差")
        self.tolerance = ToleranceTable(self, "measure.tolerances")
        s.add(self.tolerance)
        self.bind.on_reload(self._reload)
        self.session.calibration_changed.connect(self._show_calibration)

    def _show_calibration(self) -> None:
        self.calib.setText(self.session.calibration.describe())
        self.calib.setObjectName("" if self.session.calibration.has_scale else "warn")
        self.calib.style().polish(self.calib)

    def _reload(self) -> None:
        names = {k: n for _i, k, n, _t, _h in self.TOOLS}
        fill_table(self.items, [[i["name"], names[i["type"]]] for i in self.session.get("measure.items")])
        self.tolerance.reload()
        self._show_calibration()

    def _limits(self) -> None:
        from ..vision.calibration import LIMITS_TEXT

        info(self, "单目平面测量说明", LIMITS_TEXT)

    def _draw(self, kind: str, name: str, tool: str, hint: str) -> None:
        def done(points: list) -> None:
            items = list(self.session.get("measure.items"))
            used = {i["name"] for i in items}
            n = 1
            while f"{name}{n}" in used:
                n += 1
            items.append({"name": f"{name}{n}", "type": kind, "points": [list(p) for p in points]})
            self.session.set("measure.items", items)
            self._reload()
            if not self.session.analyzing:
                self.session.start_analysis()

        self.win.pick(tool, hint, done)

    def _delete(self) -> None:
        r = self.items.currentRow()
        if r >= 0:
            items = list(self.session.get("measure.items"))
            del items[r]
            self.session.set("measure.items", items)
            self._reload()

    def _clear(self) -> None:
        self.session.set("measure.items", [])
        self._reload()


class TrackPanel(ModePanel):
    def build(self) -> None:
        s = self.section("目标来源")
        s.field("检测方式", self.bind.combo("track.source", [("YOLO 模型", "model"), ("颜色分割（传统算法）", "color")]))
        s.add(muted("使用 YOLO 时，模型、置信度与类别沿用“目标检测”的设置。"))
        self.roi_row(s, "track.roi")
        s = self.section("颜色类别")
        self.colors = table(["名称", "HSV 范围"], 1)
        self.colors.setFixedHeight(104)
        s.add(self.colors)
        s.add(row(button("从画面取色", "wand", self._pick_color), button("删除", "", self._del_color), 1))
        s.field("最小面积", self.bind.number("track.min_area", 50, 20000, 50, 0, " px²"))
        s.field("实心度下限", self.bind.number("track.min_fill", 0, 1, 0.01, 2),
                "目标内部颜色填充比例低于该值判为 NG；0 表示不判定")
        s = self.section("计数线与计数区域")
        self.counters = table(["名称", "类型"], 0)
        self.counters.setFixedHeight(104)
        s.add(self.counters)
        s.add(row(button("画计数线", "line", self._add_line), button("画区域", "polygon", self._add_zone), 1))
        s.add(row(button("删除", "delete", self._delete), button("计数清零", "refresh", self._reset), 1))
        s.field("防抖距离", self.bind.number("track.margin", 0, 60, 1, 0, " px"), "目标须越过线两侧该距离才计数，抑制来回抖动")
        s = self.section("追踪")
        s.field("丢失保留", self.bind.number("track.buffer", 5, 150, 1, 0, " 帧"), "目标被遮挡后保留编号的帧数")
        s.add(self.bind.check("track.trail", "显示运动轨迹"))
        s.add(self.bind.check("track.record", "过线时写入检测记录（需要有 OK/NG 判定）"))
        self.bind.on_reload(self._reload)

    def _reload(self) -> None:
        fill_table(self.colors, [[c["name"], f"H {c['low'][0]}–{c['high'][0]}  S {c['low'][1]}–{c['high'][1]}  V {c['low'][2]}–{c['high'][2]}"]
                                 for c in self.session.get("track.colors")])
        self._counters = [("lines", i) for i in range(len(self.session.get("track.lines")))] + \
            [("zones", i) for i in range(len(self.session.get("track.zones")))]
        names = {"lines": "计数线", "zones": "计数区域"}
        fill_table(self.counters, [[self.session.get(f"track.{k}")[i]["name"], names[k]] for k, i in self._counters])

    def _name(self, kind: str, base: str) -> str:
        used = {x["name"] for x in self.session.get(f"track.{kind}")}
        n = 1
        while f"{base}{n}" in used:
            n += 1
        return f"{base}{n}"

    def _add_line(self) -> None:
        def done(points: list) -> None:
            line = {"name": self._name("lines", "计数线"), "p1": list(points[0]), "p2": list(points[1])}
            self.session.set("track.lines", [*self.session.get("track.lines"), line])
            self._reload()

        self.win.pick("line", "按住左键画计数线，箭头一侧为“正向”", done)

    def _add_zone(self) -> None:
        def done(points: list) -> None:
            zone = {"name": self._name("zones", "区域"), "points": [list(p) for p in points]}
            self.session.set("track.zones", [*self.session.get("track.zones"), zone])
            self._reload()

        self.win.pick("polygon", "依次点击各顶点，双击结束", done)

    def _delete(self) -> None:
        r = self.counters.currentRow()
        if r >= 0:
            kind, i = self._counters[r]
            items = list(self.session.get(f"track.{kind}"))
            del items[i]
            self.session.set(f"track.{kind}", items)
            self._reload()

    def _reset(self) -> None:
        self.session.runner.reset()

    def _pick_color(self) -> None:
        def done(points: list) -> None:
            image = self.win.view.array
            if image is None:
                return
            (x1, y1), (x2, y2) = points
            low, high = ops.sample_hsv(image[int(y1):int(y2), int(x1):int(x2)])
            name, ok = QInputDialog.getText(self, "颜色类别", "类别名称：", text=self._name("colors", "颜色"))
            if ok and name.strip():
                color = {"name": name.strip(), "low": low, "high": high}
                self.session.set("track.colors", [*self.session.get("track.colors"), color])
                self._reload()

        self.win.pick("rect", "在目标表面框选一小块纯色区域", done)

    def _del_color(self) -> None:
        r = self.colors.currentRow()
        if r >= 0:
            items = list(self.session.get("track.colors"))
            del items[r]
            self.session.set("track.colors", items)
            self._reload()


class OcrPanel(ModePanel):
    def build(self) -> None:
        s = self.section("识别内容")
        s.add(self.bind.check("ocr.read_text", "文字（中文、英文、数字）"))
        s.add(self.bind.check("ocr.read_code", "条形码与二维码"))
        s.field("最低置信度", self.bind.number("ocr.min_score", 0, 1, 0.01, 2))
        self.roi_row(s, "ocr.roi")
        self.engine = muted()
        s.add(self.engine)
        s = self.section("内容过滤")
        self.preset = QComboBox()
        guard_wheel(self.preset)
        self.preset.addItems(REGEX_PRESETS)
        self.preset.activated.connect(lambda _: self._apply_regex(REGEX_PRESETS[self.preset.currentText()]))
        s.field("常用规则", self.preset)
        self.regex = QLineEdit(placeholderText="正则表达式，留空不过滤")
        self.regex.editingFinished.connect(lambda: self._apply_regex(self.regex.text()))
        s.field("正则表达式", self.regex)
        self.regex_error = QLabel(objectName="error", wordWrap=True)
        self.regex_error.hide()
        s.add(self.regex_error)
        s = self.section("编号比对")
        s.add(muted("每行一个预设产品编号。识别到其中之一判为 OK，识别到其他内容判为 NG，什么都没识别到判为 UNKNOWN。"))
        self.expected = QPlainTextEdit()
        self.expected.setFixedHeight(96)
        self.expected.textChanged.connect(self._expected_changed)
        s.add(self.expected)
        s = self.section("导出")
        s.add(row(button("导出当前结果到 Excel", "export", self._export), 1))
        self.bind.on_reload(self._reload)

    def _reload(self) -> None:
        self.regex.setText(self.session.get("ocr.regex"))
        text = "\n".join(self.session.get("ocr.expected"))
        if text != self.expected.toPlainText():
            self.expected.setPlainText(text)
        self.update_engine()

    def update_engine(self) -> None:
        self.engine.setText(f"识别引擎：{self.session.ocr.engine_name}")
        self.engine.setToolTip(self.session.ocr.fallback_reason)

    def _apply_regex(self, text: str) -> None:
        self.regex.setText(text)
        try:
            re.compile(text)
        except re.error as exc:
            self.regex_error.setText(f"正则表达式有误：{exc}")
            self.regex_error.show()
            return
        self.regex_error.hide()
        self.session.set("ocr.regex", text)

    def _expected_changed(self) -> None:
        if not self.bind.loading:
            self.session.set("ocr.expected", [t.strip() for t in self.expected.toPlainText().splitlines() if t.strip()])

    def _export(self) -> None:
        result: FrameResult | None = self.win.view.result
        if result is None or not result.texts:
            info(self, "没有识别结果", "请先开始检测并识别到内容。")
            return
        path, _ = QFileDialog.getSaveFileName(self, "导出识别结果", str(paths.exports_dir() / "识别结果.xlsx"), "Excel (*.xlsx)")
        if path:
            from ..data.export import export_texts

            export_texts(Path(path), result.texts, result.frame.source)
            self.win.toast(f"已导出：{path}")


class FlowPanel(ModePanel):
    """流程模式的参数在流程编辑器中设置，这里只给出入口。"""

    def build(self) -> None:
        s = self.section("检测流程")
        self.summary = QLabel(wordWrap=True)
        s.add(self.summary)
        s.add(row(button("打开流程编辑器", "flow", lambda: self.win.show_page("flow")), 1))
        self.bind.on_reload(self._reload)

    def _reload(self) -> None:
        flow = self.session.get("flow")
        n = len(flow["nodes"])
        self.summary.setText(f"当前流程包含 {n} 个节点、{len(flow['links'])} 条连线。" if n else "当前方案还没有流程，请先在流程编辑器中搭建。")


PANELS: dict[str, type[ModePanel]] = {"detect": DetectPanel, "defect": DefectPanel, "measure": MeasurePanel,
                                      "track": TrackPanel, "ocr": OcrPanel, "flow": FlowPanel}
