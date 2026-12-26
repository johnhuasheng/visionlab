"""训练任务管理：启动工作进程、解析事件、保存历史、登记模型。"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import threading
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from ..core import paths, proc
from ..core.log import log
from ..core.settings import write_json_atomic
from ..project.project import safe_name
from .dataset import Dataset
from .train_worker import PREFIX

ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")

# 预训练模型。yolo11 使用 NMS，IoU 阈值可调；yolo26 为无 NMS 的端到端结构
BASE_MODELS = [("YOLO11 n（最快，推荐入门）", "yolo11n.pt"), ("YOLO11 s", "yolo11s.pt"), ("YOLO11 m（精度更高，更慢）", "yolo11m.pt"),
               ("YOLO26 n", "yolo26n.pt"), ("YOLO26 s", "yolo26s.pt"), ("YOLO26 m", "yolo26m.pt")]
AUGMENT_DEFAULTS = {"hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4, "degrees": 0.0, "translate": 0.1, "scale": 0.5, "fliplr": 0.5,
                    "flipud": 0.0, "mosaic": 1.0}


def resolve_base(name: str) -> str:
    """优先使用随程序分发或已下载的权重，否则交给 Ultralytics 下载到模型目录。"""
    if Path(name).is_absolute():
        return name
    for folder in (paths.bundled_models_dir() / "pretrained", paths.models_dir() / "pretrained"):
        if (folder / name).exists():
            return str(folder / name)
    target = paths.models_dir() / "pretrained"
    target.mkdir(parents=True, exist_ok=True)
    return str(target / name)


class Job:
    """一个工作进程。on_event 在读取线程中调用。"""

    def __init__(self, config: dict, run_dir: Path, on_event: Callable[[dict], None]):
        self.config, self.run_dir, self.on_event = config, run_dir, on_event
        run_dir.mkdir(parents=True, exist_ok=True)
        self.finished = threading.Event()
        self.final: dict | None = None
        file = run_dir / f"{config['action']}.json"
        write_json_atomic(file, config)
        self._proc = proc.popen(proc.worker_command("train", str(file)), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        self._thread = threading.Thread(target=self._read, daemon=True, name="train-reader")
        self._thread.start()

    @property
    def running(self) -> bool:
        return not self.finished.is_set()

    def stop(self) -> None:
        """请求在当前批次后停止，保留断点。"""
        try:
            self._proc.stdin.write("stop\n")
            self._proc.stdin.flush()
        except OSError:
            pass  # 进程已结束

    def kill(self) -> None:
        self._proc.kill()

    def wait(self, timeout: float | None = None) -> bool:
        return self.finished.wait(timeout)

    def _read(self) -> None:
        with open(self.run_dir / "train.log", "a", encoding="utf-8") as logfile, \
                open(self.run_dir / "history.jsonl", "a", encoding="utf-8") as history:
            for raw in self._proc.stdout:
                line = ANSI.sub("", raw).rstrip()
                if not line:
                    continue
                if line.startswith(PREFIX):
                    event = json.loads(line[len(PREFIX):])
                    if event["event"] == "epoch":
                        history.write(json.dumps(event, ensure_ascii=False) + "\n")
                        history.flush()
                    if event["event"] in ("done", "stopped", "error", "evaluated", "exported"):
                        self.final = event
                    self._notify(event)
                else:
                    text = line.split("\r")[-1]
                    if "━" in text and "100%" not in text:  # 只保留完成的进度条
                        continue
                    logfile.write(text + "\n")
                    logfile.flush()
                    self._notify({"event": "log", "text": text})
        code = self._proc.wait()
        if self.final is None:
            self.final = {"event": "error", "message": f"训练进程异常退出（代码 {code}），详见 {self.run_dir / 'train.log'}"}
            self._notify(self.final)
        self._proc.stdin.close()
        self.finished.set()
        self._notify({"event": "exit", "code": code})

    def _notify(self, event: dict) -> None:
        try:
            self.on_event(event)
        except RuntimeError:  # 界面对象已销毁
            log.debug("训练事件无人接收")


def new_run_dir(name: str) -> Path:
    return paths.runs_dir() / f"{safe_name(name)}_{datetime.now():%Y%m%d_%H%M%S}"


def start_training(dataset: Dataset, options: dict[str, Any], on_event: Callable[[dict], None]) -> Job:
    run = new_run_dir(dataset.name)
    config = {"action": "train", "run_dir": str(run), "data": str(dataset.write_yaml()), "dataset": dataset.name,
              "dataset_dir": str(dataset.folder), "synthetic": dataset.synthetic, **options, "model": resolve_base(options["model"]),
              "base": Path(options["model"]).name}
    return Job(config, run, on_event)


def resume_training(run: Path, on_event: Callable[[dict], None]) -> Job:
    config = json.loads((run / "train.json").read_text(encoding="utf-8"))
    return Job({**config, "resume": True}, run, on_event)


def load_history(run: Path) -> list[dict]:
    """读取训练曲线。断点续训会重复最后一轮，同一轮以最后一次为准。"""
    file = run / "history.jsonl"
    if not file.exists():
        return []
    rows = {}
    for line in file.read_text(encoding="utf-8").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue  # 断电造成的半行
        rows[event["epoch"]] = event
    return [rows[k] for k in sorted(rows)]


def can_resume(run: Path) -> bool:
    return (run / "weights" / "last.pt").exists() and not (run / "finished").exists() and (run / "train.json").exists()


def list_runs() -> list[Path]:
    return sorted((p.parent for p in paths.runs_dir().glob("*/train.json")), key=lambda p: p.stat().st_mtime, reverse=True)


# —— 模型登记 ——
def register_model(run: Path, metrics: dict, name: str | None = None) -> Path:
    """把训练得到的 best.pt 存入模型库，附带来源与指标。"""
    config = json.loads((run / "train.json").read_text(encoding="utf-8"))
    base = safe_name(name or run.name)
    folder, n = paths.models_dir() / base, 2
    while folder.exists():
        folder, n = paths.models_dir() / f"{base}_{n}", n + 1
    folder.mkdir(parents=True)
    target = folder / f"{folder.name}.pt"
    shutil.copy2(run / "weights" / "best.pt", target)
    dataset = Dataset.load(config["dataset_dir"])
    write_json_atomic(folder / "model.json", {
        "name": folder.name, "created": datetime.now().strftime("%Y-%m-%d %H:%M"), "dataset": config["dataset"],
        "synthetic": config.get("synthetic", False), "base": config.get("base", ""), "classes": dataset.classes,
        "epochs": config["epochs"], "imgsz": config["imgsz"], "run": str(run), "metrics": metrics})
    (run / "finished").write_text(str(target), encoding="utf-8")
    return target


def model_info(file: Path) -> dict:
    """模型附加信息；不是由本软件训练的模型返回空字典。"""
    meta = file.parent / "model.json"
    if not meta.exists():
        return {}
    try:
        return json.loads(meta.read_text(encoding="utf-8"))
    except ValueError:
        return {}
