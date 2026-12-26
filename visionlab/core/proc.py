"""子进程启动。源码运行与 EXE 打包后使用同一套入口（visionlab.__main__ --worker 名称）。"""

from __future__ import annotations

import os
import subprocess
import sys

from . import paths


def worker_command(name: str, *args: str) -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable, "--worker", name, *args]
    return [sys.executable, "-m", "visionlab", "--worker", name, *args]


def worker_env() -> dict[str, str]:
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1", PYTHONUNBUFFERED="1",
               VISIONLAB_HOME=str(paths.home()))
    # PaddleOCR 默认从 Hugging Face 下载模型，国内常无法访问；优先使用百度官方存储
    env.setdefault("PADDLE_PDX_MODEL_SOURCE", "bos")
    env.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    if not getattr(sys, "frozen", False):
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(paths.app_root()), env.get("PYTHONPATH", "")]))
    return env


def popen(command: list[str], **kwargs) -> subprocess.Popen:
    if sys.platform == "win32":
        kwargs.setdefault("creationflags", subprocess.CREATE_NO_WINDOW)
    return subprocess.Popen(command, env=worker_env(), cwd=str(paths.app_root()), **kwargs)
