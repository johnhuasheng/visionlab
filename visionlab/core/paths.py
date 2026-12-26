"""统一管理程序目录与可写目录。

程序目录（只读资源）与工作目录（用户数据）分开，便于 EXE 打包后运行。
可用环境变量 VISIONLAB_HOME 指定工作目录。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def app_root() -> Path:
    """程序根目录：源码运行时为工程根目录，打包后为资源解压目录。"""
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return Path(__file__).resolve().parents[2]


def home() -> Path:
    """用户数据根目录。"""
    env = os.environ.get("VISIONLAB_HOME")
    if env:
        base = Path(env)
    elif getattr(sys, "frozen", False):
        base = Path.home() / "Documents" / "VisionLab"
    else:
        base = app_root() / "workspace"
    base.mkdir(parents=True, exist_ok=True)
    return base


def sub(name: str) -> Path:
    path = home() / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def projects_dir() -> Path:
    return sub("projects")


def datasets_dir() -> Path:
    return sub("datasets")


def models_dir() -> Path:
    return sub("models")


def runs_dir() -> Path:
    return sub("runs")


def captures_dir() -> Path:
    return sub("captures")


def records_dir() -> Path:
    return sub("records")


def exports_dir() -> Path:
    return sub("exports")


def logs_dir() -> Path:
    return sub("logs")


def demo_dir() -> Path:
    return sub("demo_data")


def bundled_models_dir() -> Path:
    """随程序分发的模型。"""
    return app_root() / "models"


def settings_file() -> Path:
    return home() / "settings.json"


def database_file() -> Path:
    return home() / "visionlab.db"
