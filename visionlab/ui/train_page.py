"""模型训练页与模型管理页。"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QGridLayout, QInputDialog, QLabel, QPlainTextEdit, QProgressBar, QSpinBox,
    QSplitter, QTabWidget, QVBoxLayout, QWidget)

from ..core import env, paths
from ..core.log import op_log
from ..training import jobs
from ..training.dataset import Dataset, DatasetError
from . import theme
from .docks import style_plot
from .panels import MODEL_FILTER, list_models
from .widgets import Panel, Section, button, confirm, fill_table, guard_wheel, info, muted, row, table

if TYPE_CHECKING:
    from .main_window import MainWindow

LOSS_NAMES = {"box_loss": "定位损失", "cls_loss": "分类损失", "dfl_loss": "分布损失", "l1_loss": "定位 L1 损失"}
AUGMENT = [("hsv_h", "色相扰动", 0, 0.1, 0.005, 3), ("hsv_s", "饱和度扰动", 0, 1, 0.05, 2), ("hsv_v", "亮度扰动", 0, 1, 0.05, 2),
           ("degrees", "旋转角度", 0, 180, 5, 0), ("translate", "平移比例", 0, 0.5, 0.05, 2), ("scale", "缩放比例", 0, 0.9, 0.05, 2),
           ("fliplr", "左右翻转概率", 0, 1, 0.1, 1), ("flipud", "上下翻转概率", 0, 1, 0.1, 1), ("mosaic", "马赛克拼接概率", 0, 1, 0.1, 1)]


def pct(v: float | None) -> str:
    return "—" if v is None else f"{v:.1%}"


class TrainPage(QWidget):
    event = Signal(dict)

    def __init__(self, win: MainWindow):
        super().__init__(objectName="page")
        self.win = win
        self.job: jobs.Job | None = None
        self.run: Path | None = None
        self.history: list[dict] = []
        self.event.connect(self._on_event)
        split = QSplitter()
        split.addWidget(self._build_options())
        split.addWidget(self._build_monitor())
        split.setSizes([340, 1000])
        split.setStretchFactor(1, 1)
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(split)
        self._fill()

    # —— 界面 ——
    def _build_options(self) -> QWidget:
        side = QWidget(objectName="panel")
        side.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        panel = Panel()
        spin = lambda lo, hi, v, step=1, suffix="": guard_wheel(QSpinBox(minimum=lo, maximum=hi, value=v, singleStep=step, suffix=suffix))  # noqa: E731
        s = panel.add(Section("数据与模型"))
        self.dataset = QComboBox()
        self.dataset.currentIndexChanged.connect(lambda _: self._describe())
        s.field("数据集", self.dataset)
        self.dataset_info = muted()
        s.add(self.dataset_info)
        self.base = QComboBox()
        guard_wheel(self.base)
        s.field("预训练模型", self.base)
        s.add(muted("本机没有的预训练模型会在开始训练时联网下载。"))
        s = panel.add(Section("训练参数"))
        self.epochs = s.field("训练轮数", spin(1, 3000, 100))
        self.imgsz = QComboBox()
        for v in (320, 416, 512, 640, 800, 960, 1280):
            self.imgsz.addItem(str(v), v)
        self.imgsz.setCurrentText("640")
        self.imgsz.currentIndexChanged.connect(lambda _: self._suggest())
        s.field("图片尺寸", self.imgsz)
        self.auto_batch = QCheckBox("按显存自动选择 Batch Size", checked=True)
        self.auto_batch.toggled.connect(lambda _: self._suggest())
        s.add(self.auto_batch)
        self.batch = s.field("Batch Size", spin(1, 256, 8))
        self.lr = s.field("初始学习率", guard_wheel(QDoubleSpinBox(minimum=0.00001, maximum=0.1, value=0.01, decimals=5, singleStep=0.001)))
        self.patience = s.field("提前停止", spin(0, 1000, 50, suffix=" 轮"), "连续多少轮没有提升就停止；0 表示不提前停止")
        self.workers = s.field("加载进程数", spin(0, 16, 2), "内存不足或启动很慢时可设为 0")
        self.device = QComboBox()
        self.device.addItem("自动（优先 GPU）", "auto")
        self.device.addItem("CPU", "cpu")
        s.field("训练设备", self.device)
        self.device_info = muted()
        s.add(self.device_info)
        s = panel.add(Section("数据增强", False))
        self.augment = {}
        for key, name, lo, hi, step, digits in AUGMENT:
            w = guard_wheel(QDoubleSpinBox(minimum=lo, maximum=hi, singleStep=step, decimals=digits, value=jobs.AUGMENT_DEFAULTS[key]))
            self.augment[key] = s.field(name, w)
        s.add(muted("缺陷有方向性或产品不会倒置时，请减小旋转与翻转。检查颜色缺陷时，请减小色相与饱和度扰动。"))
        self.start_button = button("开始训练", "play", self.start, primary=True)
        self.stop_button = button("停止并保留断点", "stop", self.stop)
        self.stop_button.setEnabled(False)
        box = QVBoxLayout(side)
        box.setContentsMargins(0, 0, 0, 8)
        box.addWidget(panel, 1)
        line = row(self.start_button, self.stop_button)
        line.setContentsMargins(10, 0, 10, 0)
        box.addLayout(line)
        return side

    def _build_monitor(self) -> QWidget:
        w = QWidget()
        self.runs = QComboBox()
        self.runs.setMinimumWidth(260)
        self.runs.activated.connect(lambda i: self._show_run(Path(self.runs.itemData(i))))
        self.resume_button = button("断点续训", "refresh", self.resume)
        self.state = QLabel("尚未开始训练")
        self.bar = QProgressBar()
        self.bar.setFormat("%v / %m 轮")
        self.plots: dict[str, pg.PlotWidget] = {}
        self.curves: dict[str, pg.PlotDataItem] = {}
        grid = QGridLayout()
        grid.setSpacing(6)
        for i, (key, title) in enumerate((("loss", "训练损失"), ("pr", "精确率与召回率"), ("map", "mAP"), ("lr", "学习率"), ("gpu", "GPU 显存 (GB)"))):
            plot = pg.PlotWidget(title=title)
            plot.setMinimumHeight(150)
            plot.getPlotItem().setLabel("bottom", "轮次")
            self.plots[key] = plot
            grid.addWidget(plot, i // 3, i % 3)
        self.classes = table(["类别", "精确率", "召回率", "mAP50", "mAP50-95"], 0)
        for c in range(1, 5):
            self.classes.setColumnWidth(c, 68 if c < 4 else 80)
        result = QWidget()
        rbox = QVBoxLayout(result)
        rbox.setContentsMargins(0, 0, 0, 0)
        self.result_text = QLabel("最终评估结果会显示在这里", wordWrap=True)
        rbox.addWidget(self.result_text)
        rbox.addWidget(self.classes, 1)
        grid.addWidget(result, 1, 2)
        self.log = QPlainTextEdit(readOnly=True, maximumBlockCount=3000)
        self.log.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.log.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        charts = QWidget()
        charts.setLayout(grid)
        split = QSplitter(Qt.Orientation.Vertical)
        split.addWidget(charts)
        split.addWidget(self.log)
        split.setSizes([560, 160])
        box = QVBoxLayout(w)
        box.setContentsMargins(10, 8, 10, 8)
        box.addLayout(row(QLabel("训练记录"), self.runs, self.resume_button, button("打开文件夹", "folder", self._open_run), 1, self.state))
        box.addWidget(self.bar)
        box.addWidget(split, 1)
        self.restyle()
        return w

    def restyle(self) -> None:
        for plot in self.plots.values():
            plot.setBackground(theme.current.panel)
            style_plot(plot.getPlotItem())
            plot.getPlotItem().titleLabel.setText(plot.getPlotItem().titleLabel.text, color=theme.current.text, size="9pt")
        self._draw()

    # —— 数据 ——
    def on_show(self) -> None:
        if self.job is None:
            self._fill()

    def _fill(self) -> None:
        current = self.dataset.currentData()
        self.dataset.blockSignals(True)
        self.dataset.clear()
        for folder in Dataset.list_all():
            self.dataset.addItem(folder.name, str(folder))
        self.dataset.setCurrentIndex(max(0, self.dataset.findData(current)))
        self.dataset.blockSignals(False)
        base = self.base.currentData()
        self.base.clear()
        for text, name in jobs.BASE_MODELS:
            local = Path(jobs.resolve_base(name)).exists()
            self.base.addItem(text + ("" if local else "　需下载"), name)
        for f in list_models():
            meta = jobs.model_info(f)
            if f.suffix == ".pt" and meta:
                self.base.addItem(f"继续训练：{f.stem}", str(f))
        self.base.setCurrentIndex(max(0, self.base.findData(base)))
        self.runs.clear()
        for r in jobs.list_runs():
            self.runs.addItem(r.name, str(r))
        if self.run:
            self.runs.setCurrentIndex(self.runs.findData(str(self.run)))
        elif self.runs.count():
            self._show_run(Path(self.runs.itemData(0)))
        self._describe()
        self._suggest()
        self._buttons()

    def select_dataset(self, folder: Path) -> None:
        self._fill()
        self.dataset.setCurrentIndex(self.dataset.findData(str(folder)))

    def _describe(self) -> None:
        folder = self.dataset.currentData()
        if not folder:
            self.dataset_info.setText("还没有数据集，请先在“数据标注”中创建。")
            return
        d = Dataset.load(folder)
        n = {k: sum(v == k for v in d.splits.values()) for k in ("train", "val", "test")}
        self.dataset_info.setText(f"{len(d.classes)} 个类别，训练 {n['train']} 张，验证 {n['val']} 张，测试 {n['test']} 张"
                                  + ("\n合成示例数据，训练出的模型仅供演示" if d.synthetic else ""))

    def _suggest(self) -> None:
        auto = self.auto_batch.isChecked()
        self.batch.setEnabled(not auto)
        name = Path(self.base.currentData() or "yolo11n.pt").stem
        if auto:
            self.batch.setValue(env.suggest_batch(self.imgsz.currentData(), name[-1] if name[-1] in "nsmlx" else "n"))
        gpu = env.resolve_device() != "cpu"
        self.device_info.setText("显存不足时会自动减半 Batch Size 并从断点继续。" if gpu else
                                 "未检测到可用的 CUDA GPU，将使用 CPU 训练，速度会慢很多。")

    def _show_run(self, run: Path) -> None:
        if self.job is not None:
            return
        self.run = run
        self.history = jobs.load_history(run)
        self.log.clear()
        file = run / "train.log"
        if file.exists():
            self.log.setPlainText("\n".join(file.read_text(encoding="utf-8", errors="replace").splitlines()[-500:]))
        config = json.loads((run / "train.json").read_text(encoding="utf-8"))
        self.bar.setMaximum(config["epochs"])
        self.bar.setValue(self.history[-1]["epoch"] if self.history else 0)
        self.state.setText("已完成" if (run / "finished").exists() else "已停止，可断点续训" if jobs.can_resume(run) else "未完成")
        self._draw()
        self._buttons()

    def _buttons(self) -> None:
        busy = self.job is not None
        self.start_button.setEnabled(not busy)
        self.stop_button.setEnabled(busy)
        self.runs.setEnabled(not busy)
        self.resume_button.setEnabled(not busy and self.run is not None and jobs.can_resume(self.run))

    # —— 训练 ——
    def options(self) -> dict:
        return {"model": self.base.currentData(), "epochs": self.epochs.value(), "batch": self.batch.value(),
                "imgsz": self.imgsz.currentData(), "lr0": self.lr.value(), "patience": self.patience.value(),
                "workers": self.workers.value(), "device": self.device.currentData(),
                "augment": {k: w.value() for k, w in self.augment.items()}}

    def start(self, ask: bool = True) -> None:
        folder = self.dataset.currentData()
        if not folder:
            info(self, "没有数据集", "请先在“数据标注”中创建数据集。")
            return
        data = Dataset.load(folder)
        errors = [i for i in data.check() if i.level == "error"]
        if errors:
            info(self, "数据集存在问题", "\n".join(f"· {(i.image + '：') if i.image else ''}{i.text}" for i in errors[:12]), True)
            return
        o = self.options()
        gpu = env.resolve_device(o["device"]) != "cpu"
        text = (f"数据集：{data.name}\n模型：{Path(o['model']).name}\n轮数：{o['epochs']}　Batch：{o['batch']}　尺寸：{o['imgsz']}\n"
                f"设备：{'GPU' if gpu else 'CPU'}\n\n训练期间会持续占用{'显卡' if gpu else '处理器'}，可随时停止并在以后继续。")
        if ask and not confirm(self, "开始训练", text, "开始训练"):
            return
        try:
            self.job = jobs.start_training(data, o, self.event.emit)
        except (DatasetError, OSError) as exc:
            info(self, "无法开始训练", str(exc), True)
            return
        op_log.info("开始训练：%s", self.job.run_dir.name)
        self._begin(o["epochs"], [])

    def resume(self) -> None:
        assert self.run is not None
        config = json.loads((self.run / "train.json").read_text(encoding="utf-8"))
        self.job = jobs.resume_training(self.run, self.event.emit)
        op_log.info("断点续训：%s", self.run.name)
        self._begin(config["epochs"], jobs.load_history(self.run))

    def _begin(self, epochs: int, history: list[dict]) -> None:
        assert self.job is not None
        self.run, self.history = self.job.run_dir, history
        if self.runs.findData(str(self.run)) < 0:
            self.runs.insertItem(0, self.run.name, str(self.run))
        self.runs.setCurrentIndex(self.runs.findData(str(self.run)))
        self.log.clear()
        fill_table(self.classes, [])
        self.result_text.setText("训练中…")
        self.bar.setMaximum(epochs)
        self.bar.setValue(len(history))
        self.state.setText("正在启动训练进程…")
        self._draw()
        self._buttons()

    def stop(self) -> None:
        if self.job:
            self.job.stop()
            self.state.setText("正在停止…")
            self.stop_button.setEnabled(False)

    def _on_event(self, e: dict) -> None:
        kind = e["event"]
        if kind == "log":
            self.log.appendPlainText(e["text"])
        elif kind == "start":
            self.state.setText(f"正在准备数据（{e['gpu'] or e['device']}，Batch {e['batch']}）")
        elif kind == "batch":
            gpu = "" if e["gpu_gb"] is None else f"　显存 {e['gpu_gb']:.1f} GB"
            self.state.setText(f"第 {e['epoch']}/{e['epochs']} 轮　批次 {e['batch']}/{e['batches']}{gpu}")
        elif kind == "oom":
            self.log.appendPlainText(f"显存不足，Batch Size 已自动降为 {e['batch']}")
            self.win.toast(f"显存不足，Batch Size 已自动降为 {e['batch']}")
        elif kind == "epoch":
            self.history = [h for h in self.history if h["epoch"] < e["epoch"]] + [e]
            self.bar.setValue(e["epoch"])
            self._draw()
        elif kind == "done":
            self._finished(e["metrics"])
        elif kind == "stopped":
            self.state.setText("已停止，可断点续训" if e["resumable"] else "已停止（第一轮尚未完成，没有断点）")
            self.result_text.setText("训练已停止")
        elif kind == "error":
            self.state.setText("训练失败")
            info(self, "训练失败", e["message"], True)
        elif kind == "exit":
            self.job = None
            self._fill()

    def _finished(self, metrics: dict) -> None:
        assert self.run is not None
        self.show_metrics(metrics, "验证集")
        model = jobs.register_model(self.run, metrics)
        self.state.setText("训练完成")
        op_log.info("训练完成：%s", model)
        self.win.toast(f"训练完成，模型已加入模型库：{model.name}")
        for panel in self.win.panels.values():
            panel.bind.reload()

    def show_metrics(self, m: dict, split: str) -> None:
        self.result_text.setText(f"{split}：精确率 {pct(m['precision'])}　召回率 {pct(m['recall'])}\nmAP50 {pct(m['map50'])}　mAP50-95 {pct(m['map'])}")
        fill_table(self.classes, [[c["name"], pct(c["precision"]), pct(c["recall"]), pct(c["map50"]), pct(c["map"])] for c in m["per_class"]])

    def _draw(self) -> None:
        if not hasattr(self, "log"):
            return
        x = [h["epoch"] for h in self.history]
        nan = float("nan")

        def draw(key: str, series: list[tuple[str, list]]) -> None:
            item = self.plots[key].getPlotItem()
            item.clear()
            if item.legend is None:
                item.addLegend(offset=(-6, 6), labelTextColor=theme.current.text)
            item.legend.clear()
            item.legend.setLabelTextColor(theme.current.text)
            for i, (name, values) in enumerate(series):
                if all(v is None for v in values):  # 例如 CPU 训练时没有显存数据
                    continue
                values = [nan if v is None else v for v in values]
                symbol = {"symbol": "o", "symbolSize": 4, "symbolBrush": theme.SERIES[i], "symbolPen": None} if len(x) < 3 else {}
                item.plot(x, values, pen=pg.mkPen(theme.SERIES[i], width=2), name=name if len(series) > 1 else None, connect="finite", **symbol)

        losses = list(self.history[0]["losses"]) if self.history else []
        draw("loss", [(LOSS_NAMES.get(k, k), [h["losses"].get(k) for h in self.history]) for k in losses])
        draw("pr", [("精确率", [h["precision"] for h in self.history]), ("召回率", [h["recall"] for h in self.history])])
        draw("map", [("mAP50", [h["map50"] for h in self.history]), ("mAP50-95", [h["map"] for h in self.history])])
        draw("lr", [("学习率", [h["lr"] for h in self.history])])
        draw("gpu", [("显存", [h["gpu_gb"] for h in self.history])])

    def _open_run(self) -> None:
        if self.run:
            self.win._open_path(self.run)

    def shutdown(self) -> None:
        """退出软件时停止训练并保留断点。"""
        if self.job:
            self.job.stop()
            if not self.job.wait(15):
                self.job.kill()


class ModelsPage(QWidget):
    """模型管理：查看、导入、评估、导出、删除。"""

    event = Signal(dict)

    def __init__(self, win: MainWindow):
        super().__init__(objectName="page")
        self.win = win
        self.job: jobs.Job | None = None
        self.files: list[Path] = []
        self.event.connect(self._on_event)
        self.table = table(["名称", "格式", "来源", "类别数", "mAP50", "mAP50-95", "大小", "创建时间"], 0)
        for c, width in ((1, 60), (2, 200), (3, 60), (4, 76), (5, 80), (6, 80), (7, 130)):
            self.table.setColumnWidth(c, width)
        self.table.itemSelectionChanged.connect(self._select)
        self.detail = QLabel("选择一个模型查看详情", wordWrap=True, alignment=Qt.AlignmentFlag.AlignTop)
        self.detail.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.classes = table(["类别", "精确率", "召回率", "mAP50", "mAP50-95"], 0)
        self.actions = [button("用于目标检测", "detect", lambda: self._use("detect")), button("用于缺陷检测", "defect", lambda: self._use("defect")),
                        button("评估", "stats", self._evaluate), button("导出 ONNX", "export", self._export), button("另存为…", "save", self._copy),
                        button("删除", "delete", self._delete)]
        self.state = muted("", False)
        top = row(button("导入模型…", "import", self._import), button("刷新", "refresh", self.on_show), *self.actions, 1, self.state)
        bottom = QTabWidget()
        page = QWidget()
        box = QVBoxLayout(page)
        box.addWidget(self.detail)
        bottom.addTab(page, "详情")
        bottom.addTab(self.classes, "各类别指标")
        self.tabs = bottom
        split = QSplitter(Qt.Orientation.Vertical)
        split.addWidget(self.table)
        split.addWidget(bottom)
        split.setSizes([460, 240])
        box = QVBoxLayout(self)
        box.setContentsMargins(10, 8, 10, 8)
        box.addLayout(top)
        box.addWidget(split, 1)
        self.on_show()

    def on_show(self) -> None:
        self.files = list_models()
        rows = []
        for f in self.files:
            meta = jobs.model_info(f)
            m = meta.get("metrics", {})
            if meta:
                source = ("合成数据训练，仅供演示：" if meta["synthetic"] else "自行训练：") + meta["dataset"]
            elif f.parent.name == "pretrained":
                source = "通用预训练模型（不能判定缺陷）"
            else:
                source = "外部导入"
            rows.append([f.stem, f.suffix[1:].upper(), source, len(meta["classes"]) if meta else None,
                         pct(m["map50"]) if m else None, pct(m["map"]) if m else None, f"{f.stat().st_size / 1e6:.1f} MB", meta.get("created")])
        fill_table(self.table, rows)
        self._select()

    def _current(self) -> Path | None:
        r = self.table.currentRow()
        return self.files[r] if 0 <= r < len(self.files) else None

    def _select(self) -> None:
        f = self._current()
        for b in self.actions:
            b.setEnabled(f is not None and self.job is None)
        if f is None:
            return
        meta = jobs.model_info(f)
        self.actions[2].setEnabled(bool(meta) and self.job is None)
        self.actions[3].setEnabled(f.suffix == ".pt" and self.job is None)
        self.actions[5].setEnabled(paths.models_dir() in f.parents and self.job is None)
        text = [f"文件：{f}"]
        if meta:
            text += [f"类别：{'、'.join(meta['classes'])}", f"基础模型：{meta['base']}　轮数：{meta['epochs']}　尺寸：{meta['imgsz']}"]
            fill_table(self.classes, [[c["name"], pct(c["precision"]), pct(c["recall"]), pct(c["map50"]), pct(c["map"])] for c in meta["metrics"]["per_class"]])
        else:
            text.append("没有训练信息，因此无法在本软件内评估。")
            fill_table(self.classes, [])
        self.detail.setText("\n".join(text))

    def _use(self, target: str) -> None:
        f = self._current()
        if f is None:
            return
        self.win.set_mode(target)
        panel = self.win.panels[target]
        panel._pick_model(str(f))  # type: ignore[attr-defined]
        if target == "defect":
            self.win.session.set("defect.deep.enabled", True)
        panel.bind.reload()

    def _import(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "导入模型", "", MODEL_FILTER)
        if not path or not confirm(self, "确认来源", "模型文件（.pt）可以包含可执行代码，请只导入来源可信的文件。是否继续？", "继续导入"):
            return
        src = Path(path)
        target = paths.models_dir() / src.stem / src.name
        if target.exists():
            info(self, "模型已存在", f"模型库中已有同名模型：{src.name}", True)
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)
        op_log.info("导入模型：%s", target)
        self.on_show()

    def _run(self, config: dict, text: str) -> None:
        f = self._current()
        assert f is not None
        run = paths.sub("cache") / f"job_{config['action']}"
        self.job = jobs.Job({**config, "model": str(f), "run_dir": str(run)}, run, self.event.emit)
        self.state.setText(text)
        self._select()

    def _evaluate(self) -> None:
        f = self._current()
        meta = jobs.model_info(f) if f else {}
        config = json.loads((Path(meta["run"]) / "train.json").read_text(encoding="utf-8")) if meta and (Path(meta["run"]) / "train.json").exists() else None
        if config is None or not Path(config["data"]).exists():
            info(self, "无法评估", "找不到该模型训练时使用的数据集。", True)
            return
        names = ["验证集", "测试集"]
        name, ok = QInputDialog.getItem(self, "评估模型", "评估数据：", names, 0, False)
        if ok:
            self._split_name = name
            self._run({"action": "evaluate", "data": config["data"], "split": "val" if name == "验证集" else "test", "imgsz": meta["imgsz"]}, "正在评估…")

    def _export(self) -> None:
        f = self._current()
        meta = jobs.model_info(f) if f else {}
        self._run({"action": "export", "imgsz": meta.get("imgsz", 640)}, "正在导出 ONNX…")

    def _on_event(self, e: dict) -> None:
        kind = e["event"]
        if kind == "evaluated":
            m = e["metrics"]
            fill_table(self.classes, [[c["name"], pct(c["precision"]), pct(c["recall"]), pct(c["map50"]), pct(c["map"])] for c in m["per_class"]])
            self.tabs.setCurrentWidget(self.classes)
            self.state.setText(f"{self._split_name}　精确率 {pct(m['precision'])}　召回率 {pct(m['recall'])}　mAP50 {pct(m['map50'])}　mAP50-95 {pct(m['map'])}")
        elif kind == "exported":
            self.state.setText(f"已导出：{Path(e['path']).name}")
        elif kind == "error":
            self.state.setText("任务失败")
            info(self, "任务失败", e["message"], True)
        elif kind == "exit":
            self.job = None
            self.on_show()

    def _copy(self) -> None:
        f = self._current()
        if f is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "模型另存为", str(paths.exports_dir() / f.name), f"模型 (*{f.suffix})")
        if path:
            shutil.copy2(f, path)
            self.win.toast(f"已保存：{path}")

    def _delete(self) -> None:
        f = self._current()
        if f is None or not confirm(self, "删除模型", f"确定从磁盘删除“{f.name}”？此操作不能撤销。", "删除"):
            return
        f.unlink()
        rest = [p for p in f.parent.iterdir() if p.suffix in (".pt", ".onnx")]
        if not rest and f.parent != paths.models_dir():
            shutil.rmtree(f.parent)
        op_log.info("删除模型：%s", f)
        self.on_show()


