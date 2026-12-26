"""对话框：图上取点、公差、相机、标定、设置、关于。"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QSpinBox, QTabWidget, QTextBrowser, QVBoxLayout, QWidget)

from ..capture.sources import discover_cameras
from ..core import env, paths
from ..core.imgio import imread, list_images
from ..core.types import Measurement
from ..vision import calibration as cal
from .image_view import ImageView
from .widgets import button, fill_table, info, muted, row, table

if TYPE_CHECKING:
    from .main_window import MainWindow


def buttons(dialog: QDialog, ok: str = "确定", cancel: str = "取消") -> QDialogButtonBox:
    box = QDialogButtonBox()
    yes = QPushButton(ok)
    yes.setObjectName("primary")
    yes.setDefault(True)
    box.addButton(yes, QDialogButtonBox.ButtonRole.AcceptRole)
    if cancel:
        box.addButton(QPushButton(cancel), QDialogButtonBox.ButtonRole.RejectRole)
    box.accepted.connect(dialog.accept)
    box.rejected.connect(dialog.reject)
    return box


class PickDialog(QDialog):
    """在一张静态图片上绘制一次。"""

    def __init__(self, parent: QWidget, image: np.ndarray, tool: str, hint: str):
        super().__init__(parent)
        self.setWindowTitle(hint)
        self.resize(900, 680)
        self.points: list = []
        self.view = ImageView()
        self.view.set_image(image)
        self.view.drawn.connect(self._done)
        self.view.cancelled.connect(self.reject)
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(self.view)
        self.view.start_tool(tool, hint)

    def _done(self, _tool: str, points: list) -> None:
        self.points = points
        self.accept()


class ToleranceDialog(QDialog):
    def __init__(self, parent: QWidget, items: list[Measurement]):
        super().__init__(parent)
        self.setWindowTitle("添加公差")
        self.items = items
        self.combo = QComboBox()
        self.combo.addItems([f"{m.name}（{m.text}）" for m in items])
        self.nominal = QDoubleSpinBox(maximum=1e9, decimals=3)
        self.minus = QDoubleSpinBox(maximum=1e6, decimals=3)
        self.plus = QDoubleSpinBox(maximum=1e6, decimals=3)
        self.unit = QLabel()
        form = QFormLayout()
        form.addRow("测量项", self.combo)
        form.addRow("标称值", self.nominal)
        form.addRow("下偏差（−）", self.minus)
        form.addRow("上偏差（+）", self.plus)
        form.addRow("单位", self.unit)
        box = QVBoxLayout(self)
        box.addLayout(form)
        box.addWidget(buttons(self))
        self.combo.currentIndexChanged.connect(self._select)
        self._select(0)

    def _select(self, i: int) -> None:
        m = self.items[i]
        self.nominal.setValue(round(m.value, 2))
        for spin in (self.minus, self.plus):
            spin.setValue(max(0.01, round(m.value * 0.005, 2)))
        self.unit.setText(m.unit + ("（未标定，仅为像素）" if m.unit.startswith("px") else ""))

    def value(self) -> tuple[str, dict]:
        m = self.items[self.combo.currentIndex()]
        return m.name, {"nominal": self.nominal.value(), "minus": self.minus.value(), "plus": self.plus.value(), "unit": m.unit}


class CameraDialog(QDialog):
    """搜索相机，设置分辨率与帧率。"""

    found = Signal(list)
    SIZES = [(640, 480), (1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)]

    def __init__(self, win: MainWindow):
        super().__init__(win)
        self.setWindowTitle("打开相机")
        self.setMinimumWidth(420)
        self.win = win
        self.combo = QComboBox()
        self.size = QComboBox()
        for w, h in self.SIZES:
            self.size.addItem(f"{w} × {h}", (w, h))
        get = win.session.settings.get
        self.size.setCurrentIndex(max(0, self.size.findText(f"{get('capture.width')} × {get('capture.height')}")))
        self.fps = QSpinBox(minimum=1, maximum=240, value=int(get("capture.fps")), suffix=" FPS")
        self.status = muted()
        self.scan = button("重新搜索", "refresh", self._scan)
        form = QFormLayout()
        form.addRow("相机", row(self.combo, self.scan))
        form.addRow("分辨率", self.size)
        form.addRow("帧率", self.fps)
        self.box = buttons(self, "打开")
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.status)
        layout.addWidget(self.box)
        self.found.connect(self._show)
        self._scan()

    def _scan(self) -> None:
        self.combo.clear()
        self.combo.setEnabled(False)
        self.scan.setEnabled(False)
        self.box.buttons()[0].setEnabled(False)
        self.status.setText("正在搜索相机…")
        threading.Thread(target=lambda: self.found.emit(discover_cameras()), daemon=True).start()

    def _show(self, cameras: list) -> None:
        self.scan.setEnabled(True)
        # 正在使用的相机会被占用而搜索不到，补进列表
        spec = self.win.session.project.source
        if self.win.session.capture and spec.get("kind") == "camera" and spec["index"] not in [c["index"] for c in cameras]:
            cameras = [{"index": spec["index"], "width": spec["width"], "height": spec["height"]}, *cameras]
        names = self._names()
        for c in cameras:
            name = names[c["index"]] if c["index"] < len(names) else f"相机 {c['index']}"
            self.combo.addItem(f"{c['index']}：{name}", c["index"])
        ok = bool(cameras)
        self.combo.setEnabled(ok)
        self.box.buttons()[0].setEnabled(ok)
        self.status.setText(f"找到 {len(cameras)} 个相机。实际分辨率与帧率以相机支持为准。" if ok else
                            "没有找到可用的相机。请检查连接、占用情况，以及“Windows 设置 > 隐私和安全性 > 相机”中的权限。")

    @staticmethod
    def _names() -> list[str]:
        """设备名称仅作参考：Qt 与 DirectShow 的枚举顺序通常一致，但系统不作保证。"""
        try:
            from PySide6.QtMultimedia import QMediaDevices

            return [d.description() for d in QMediaDevices.videoInputs()]
        except (ImportError, RuntimeError):
            return []

    def spec(self) -> dict:
        w, h = self.size.currentData()
        return {"kind": "camera", "index": self.combo.currentData(), "width": w, "height": h, "fps": self.fps.value(),
                "controls": {}}


class CalibrationDialog(QDialog):
    """镜头标定与平面标定。"""

    done_lens = Signal(object, object, str)

    def __init__(self, win: MainWindow):
        super().__init__(win)
        self.setWindowTitle("相机标定")
        self.resize(1080, 720)
        self.win = win
        self.calib = cal.Calibration.from_dict(win.session.calibration.to_dict())
        self.images: list[tuple[str, np.ndarray]] = []
        self.view = ImageView()
        self.view.placeholder = "请在右侧添加标定图片或获取当前画面"
        self.view.drawn.connect(self._drawn)
        self._callback = None
        tabs = QTabWidget()
        tabs.addTab(self._lens_tab(), "镜头标定")
        tabs.addTab(self._plane_tab(), "平面标定")
        tabs.setFixedWidth(380)
        self.summary = QLabel(wordWrap=True)
        side = QVBoxLayout()
        side.addWidget(tabs, 1)
        side.addWidget(self.summary)
        side.addWidget(button("清除全部标定", "delete", self._clear))
        side.addWidget(buttons(self, "应用标定"))
        box = QHBoxLayout(self)
        box.addWidget(self.view, 1)
        box.addLayout(side)
        self.done_lens.connect(self._lens_done)
        self._refresh()
        self._grab()

    # —— 镜头标定 ——
    def _board_fields(self) -> tuple[QWidget, QSpinBox, QSpinBox, QDoubleSpinBox]:
        w = QWidget()
        form = QFormLayout(w)
        form.setContentsMargins(0, 0, 0, 0)
        cols, rows = QSpinBox(minimum=3, maximum=30, value=9), QSpinBox(minimum=3, maximum=30, value=6)
        square = QDoubleSpinBox(minimum=0.1, maximum=500, value=25, decimals=3, suffix=" mm")
        form.addRow("横向内角点", cols)
        form.addRow("纵向内角点", rows)
        form.addRow("方格边长", square)
        return w, cols, rows, square

    def _lens_tab(self) -> QWidget:
        w = QWidget()
        box = QVBoxLayout(w)
        box.addWidget(muted("用棋盘格从 10～20 个不同角度和位置拍摄，计算镜头参数并校正畸变。内角点是黑白格相交的点，"
                            "例如 10×7 格的棋盘为 9×6。"))
        fields, self.cols, self.rows, self.square = self._board_fields()
        box.addWidget(fields)
        self.list = table(["图片", "误差 (px)"], 0)
        self.list.itemSelectionChanged.connect(self._preview)
        box.addWidget(self.list, 1)
        box.addLayout(row(button("采集当前画面", "snapshot", self._capture), button("添加图片", "import", self._add_files),
                          button("清空", "", self._clear_images)))
        self.run = button("开始标定", "calib", self._calibrate, primary=True)
        box.addWidget(self.run)
        return w

    def _capture(self) -> None:
        image = self.win.raw_image()
        if image is None:
            info(self, "没有画面", "请先打开相机。")
            return
        self.images.append((f"画面 {len(self.images) + 1}", image.copy()))
        found = cal.find_corners(image, self.cols.value(), self.rows.value()) is not None
        self._list_images({len(self.images) - 1: "已找到角点" if found else "未找到角点"})

    def _add_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(self, "选择标定图片", str(paths.demo_dir() / "checkerboard"), "图片 (*.png *.jpg *.jpeg *.bmp)")
        self.add_images([Path(f) for f in files])

    def add_images(self, files: list[Path]) -> None:
        for f in files:
            image = imread(f)
            if image is not None:
                self.images.append((f.name, image))
        self._list_images()

    def add_folder(self, folder: Path) -> None:
        self.add_images(list_images(folder))

    def _clear_images(self) -> None:
        self.images.clear()
        self._list_images()

    def _list_images(self, notes: dict[int, str] | None = None) -> None:
        fill_table(self.list, [[name, (notes or {}).get(i, "")] for i, (name, _) in enumerate(self.images)])

    def _preview(self) -> None:
        r = self.list.currentRow()
        if 0 <= r < len(self.images):
            self.view.set_image(self.images[r][1])

    def _calibrate(self) -> None:
        self.run.setEnabled(False)
        self.run.setText("正在计算…")
        args = ([im for _, im in self.images], self.cols.value(), self.rows.value(), self.square.value())

        def work() -> None:
            try:
                calib, errors = cal.calibrate_lens(*args)
                self.done_lens.emit(calib, errors, "")
            except cal.CalibrationError as exc:
                self.done_lens.emit(None, None, str(exc))

        threading.Thread(target=work, daemon=True).start()

    def _lens_done(self, calib, errors, message: str) -> None:
        self.run.setEnabled(True)
        self.run.setText("开始标定")
        if calib is None:
            info(self, "标定失败", message, True)
            return
        self.calib = calib  # 镜头参数变化后，旧的平面标定不再有效
        self._list_images({i: "未找到角点" if e is None else f"{e:.3f}" for i, e in enumerate(errors)})
        self._refresh()
        quality = "良好" if calib.rms < 0.5 else "一般" if calib.rms < 1 else "较差，建议重新拍摄"
        info(self, "镜头标定完成", f"重投影误差 {calib.rms:.3f} px（{quality}）。\n如需输出毫米值，请继续完成“平面标定”。")

    # —— 平面标定 ——
    def _plane_tab(self) -> QWidget:
        w = QWidget()
        box = QVBoxLayout(w)
        box.addWidget(muted("建立像素与毫米的对应关系。标定物必须平放在被测平面上。"))
        box.addLayout(row(button("获取当前画面", "snapshot", self._grab), button("打开图片", "image", self._open_plane_image), 1))
        box.addWidget(QLabel("方法一：参考物（相机须垂直于平面）"))
        self.length = QDoubleSpinBox(minimum=0.001, maximum=1e5, value=100, decimals=3, suffix=" mm")
        box.addLayout(row(QLabel("实际长度"), self.length, button("在图上画线", "line", self._scale)))
        box.addWidget(QLabel("方法二：已知长宽的矩形（可校正倾斜）"))
        self.rect_w = QDoubleSpinBox(minimum=0.001, maximum=1e5, value=120, decimals=3, suffix=" mm")
        self.rect_h = QDoubleSpinBox(minimum=0.001, maximum=1e5, value=80, decimals=3, suffix=" mm")
        box.addLayout(row(QLabel("宽"), self.rect_w, QLabel("高"), self.rect_h))
        box.addLayout(row(button("依次点击四个角", "polygon", self._four), 1))
        box.addWidget(QLabel("方法三：平放的棋盘格（可校正倾斜，精度最高）"))
        fields, self.p_cols, self.p_rows, self.p_square = self._board_fields()
        box.addWidget(fields)
        box.addLayout(row(button("自动识别棋盘格", "calib", self._board), 1))
        box.addStretch(1)
        box.addWidget(button("查看适用条件与误差来源", "help", lambda: info(self, "单目平面测量说明", cal.LIMITS_TEXT)))
        return w

    def _grab(self) -> None:
        image = self.win.raw_image()
        if image is not None:
            self.view.set_image(self.calib.undistort(image))

    def _open_plane_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择图片", str(paths.demo_dir()), "图片 (*.png *.jpg *.jpeg *.bmp)")
        image = imread(path) if path else None
        if image is not None:
            self.view.set_image(self.calib.undistort(image))

    def _need_image(self) -> bool:
        if self.view.array is None:
            info(self, "没有图像", "请先获取当前画面或打开图片。")
            return False
        return True

    def _start(self, tool: str, hint: str, callback) -> None:
        if self._need_image():
            self._callback = callback
            self.view.start_tool(tool, hint)

    def _drawn(self, _tool: str, points: list) -> None:
        try:
            self._callback(points)
        except cal.CalibrationError as exc:
            info(self, "标定失败", str(exc), True)
        self._refresh()

    def _scale(self) -> None:
        def done(p: list) -> None:
            value = cal.calibrate_scale(self.calib, self.view.array, p[0], p[1], self.length.value())
            info(self, "参考物标定完成", f"比例 {value:.5f} 毫米/像素。")

        self._start("line", "沿参考物已知长度的方向画线", done)

    def _four(self) -> None:
        def done(p: list) -> None:
            cal.calibrate_four_points(self.calib, self.view.array, p, self.rect_w.value(), self.rect_h.value())
            info(self, "透视标定完成", "已建立平面映射，请测量一个已知尺寸进行核对。")

        self._start("point4", "依次点击矩形的左上、右上、右下、左下角", done)

    def _board(self) -> None:
        if not self._need_image():
            return
        try:
            rms = cal.calibrate_plane(self.calib, self.view.array, self.p_cols.value(), self.p_rows.value(), self.p_square.value())
        except cal.CalibrationError as exc:
            info(self, "标定失败", str(exc), True)
        else:
            info(self, "棋盘格平面标定完成", f"平面残差 {rms:.3f} mm。")
        self._refresh()

    def _clear(self) -> None:
        self.calib = cal.Calibration()
        self._refresh()

    def _refresh(self) -> None:
        self.summary.setText(self.calib.describe())


class SettingsDialog(QDialog):
    def __init__(self, win: MainWindow):
        super().__init__(win)
        self.setWindowTitle("软件设置")
        self.setMinimumSize(QSize(560, 420))
        self.win = win
        s = win.session.settings
        get = s.get
        tabs = QTabWidget()

        ui = QWidget()
        form = QFormLayout(ui)
        self.theme = QComboBox()
        self.theme.addItem("深灰", "dark")
        self.theme.addItem("浅色", "light")
        self.theme.setCurrentIndex(self.theme.findData(get("ui.theme")))
        self.font_size = QSpinBox(minimum=8, maximum=14, value=int(get("ui.font_size")), suffix=" pt")
        form.addRow("主题", self.theme)
        form.addRow("字号", self.font_size)
        self.autosave = QCheckBox("自动保存项目", checked=get("autosave.enabled"))
        self.autosave_s = QSpinBox(minimum=10, maximum=3600, value=int(get("autosave.interval_s")), suffix=" 秒")
        form.addRow(self.autosave)
        form.addRow("保存间隔", self.autosave_s)
        tabs.addTab(ui, "界面")

        cap = QWidget()
        form = QFormLayout(cap)
        self.drop = QCheckBox("分析跟不上时丢弃旧帧（播放视频时；相机始终丢弃旧帧以保证实时）", checked=get("capture.drop_frames"))
        self.reconnect = QCheckBox("相机或视频流断开后自动重连", checked=get("capture.reconnect"))
        form.addRow(self.drop)
        form.addRow(self.reconnect)
        tabs.addTab(cap, "采集")

        ins = QWidget()
        form = QFormLayout(ins)
        self.trigger = QComboBox()
        self.trigger.addItem("按固定间隔", "interval")
        self.trigger.addItem("仅手动触发（空格键）", "manual")
        self.trigger.setCurrentIndex(self.trigger.findData(get("inspection.trigger")))
        self.interval = QDoubleSpinBox(minimum=0.05, maximum=3600, value=float(get("inspection.interval_s")), decimals=2, suffix=" 秒")
        self.save_ok = QCheckBox("保存 OK 图片", checked=get("inspection.save_ok"))
        self.save_ng = QCheckBox("保存 NG 图片", checked=get("inspection.save_ng"))
        self.save_unknown = QCheckBox("保存 UNKNOWN 图片", checked=get("inspection.save_unknown"))
        form.addRow("视频流记录方式", self.trigger)
        form.addRow("记录间隔", self.interval)
        form.addRow(self.save_ng)
        form.addRow(self.save_unknown)
        form.addRow(self.save_ok)
        form.addRow(muted("图片来源每张记录一次；追踪计数在目标过线时记录。"))
        tabs.addTab(ins, "检测记录")

        eng = QWidget()
        form = QFormLayout(eng)
        self.half = QCheckBox("GPU 使用半精度推理（更快，精度基本不变）", checked=get("device.half"))
        self.ocr = QComboBox()
        for text, value in (("自动（优先 PaddleOCR）", "auto"), ("PaddleOCR", "paddle"), ("RapidOCR（内置模型，离线可用）", "rapid")):
            self.ocr.addItem(text, value)
        self.ocr.setCurrentIndex(self.ocr.findData(get("ocr.engine")))
        form.addRow(self.half)
        form.addRow("OCR 引擎", self.ocr)
        form.addRow(muted("PaddleOCR 首次使用需要联网下载模型，并在独立进程中运行。"))
        tabs.addTab(eng, "推理")

        box = QVBoxLayout(self)
        box.addWidget(tabs, 1)
        box.addWidget(muted(f"数据目录：{paths.home()}"))
        box.addLayout(row(button("恢复默认设置", "refresh", self._reset), 1, buttons(self, "保存")))

    def _reset(self) -> None:
        self.win.session.settings.reset()
        self.win.apply_settings()
        self.reject()

    def accept(self) -> None:
        s = self.win.session.settings
        for key, value in (("ui.theme", self.theme.currentData()), ("ui.font_size", self.font_size.value()),
                           ("autosave.enabled", self.autosave.isChecked()), ("autosave.interval_s", self.autosave_s.value()),
                           ("capture.drop_frames", self.drop.isChecked()), ("capture.reconnect", self.reconnect.isChecked()),
                           ("inspection.trigger", self.trigger.currentData()), ("inspection.interval_s", self.interval.value()),
                           ("inspection.save_ok", self.save_ok.isChecked()), ("inspection.save_ng", self.save_ng.isChecked()),
                           ("inspection.save_unknown", self.save_unknown.isChecked()), ("device.half", self.half.isChecked()),
                           ("ocr.engine", self.ocr.currentData())):
            s.set(key, value, save=False)
        s.save()
        self.win.apply_settings()
        super().accept()


class EnvDialog(QDialog):
    """运行环境信息。"""

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setWindowTitle("运行环境")
        self.setMinimumWidth(480)
        e = env.detect()
        form = QFormLayout()
        for name, value in (("操作系统", e.os), ("Python", e.python), ("显卡", e.gpu_name or "未检测到 NVIDIA 显卡"),
                            ("显卡驱动", e.driver or "—"), ("PyTorch", e.torch or "—"),
                            ("CUDA", f"可用（{e.cuda_version}）" if e.cuda_available else "不可用"),
                            ("显存", f"{e.gpu_memory_gb:.1f} GB" if e.gpu_memory_gb else "—"),
                            ("ONNX Runtime", "、".join(e.onnx_providers) or "—")):
            label = QLabel(value, wordWrap=True)
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            form.addRow(name, label)
        box = QVBoxLayout(self)
        box.addLayout(form)
        for note in e.notes:
            box.addWidget(QLabel(note, wordWrap=True, objectName="warn"))
        box.addWidget(buttons(self, "关闭", ""))


class RtspDialog(QDialog):
    def __init__(self, parent: QWidget, url: str = ""):
        super().__init__(parent)
        self.setWindowTitle("打开视频流")
        self.setMinimumWidth(460)
        self.url = QLineEdit(url, placeholderText="rtsp://用户名:密码@192.168.1.64:554/stream1")
        box = QVBoxLayout(self)
        box.addWidget(QLabel("RTSP 地址"))
        box.addWidget(self.url)
        box.addWidget(muted("地址（含账号密码）会以明文保存在项目文件中，请勿随意分享项目文件。"))
        box.addWidget(buttons(self, "连接"))



class DocDialog(QDialog):
    """软件内的文档阅读窗口。"""

    def __init__(self, parent: QWidget, name: str, folder: Path):
        super().__init__(parent)
        self.setWindowTitle("帮助文档")
        self.resize(900, 680)
        self.folder = folder
        self.pick = QComboBox()
        self.pick.addItems(sorted((f.stem for f in folder.glob("*.md")), key=lambda n: (n != name, n)))
        self.view = QTextBrowser(openExternalLinks=True)
        self.pick.currentTextChanged.connect(self._load)
        box = QVBoxLayout(self)
        box.addLayout(row(QLabel("文档"), self.pick, 1))
        box.addWidget(self.view, 1)
        self._load(self.pick.currentText())

    def _load(self, name: str) -> None:
        file = self.folder / f"{name}.md"
        self.view.setMarkdown(file.read_text(encoding="utf-8") if file.exists() else "没有找到文档")
