"""日志：运行日志、操作日志、异常日志分文件保存，同时推送到界面。"""

from __future__ import annotations

import logging
import sys
import threading
from collections.abc import Callable
from logging.handlers import RotatingFileHandler

from . import paths

FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
_listeners: list[Callable[[logging.LogRecord], None]] = []

log = logging.getLogger("visionlab")
op_log = logging.getLogger("visionlab.operation")


class _UiHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        for fn in list(_listeners):
            try:
                fn(record)
            except RuntimeError:  # 窗口已销毁
                remove_listener(fn)


def add_listener(fn: Callable[[logging.LogRecord], None]) -> None:
    _listeners.append(fn)


def remove_listener(fn: Callable[[logging.LogRecord], None]) -> None:
    if fn in _listeners:
        _listeners.remove(fn)


def _file(name: str, level: int) -> RotatingFileHandler:
    handler = RotatingFileHandler(
        paths.logs_dir() / name, maxBytes=5 * 1024 * 1024, backupCount=5, encoding="utf-8")
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter(FORMAT))
    return handler


def setup() -> None:
    if log.handlers:
        return
    log.setLevel(logging.INFO)
    log.propagate = False
    log.addHandler(_file("run.log", logging.INFO))
    log.addHandler(_file("error.log", logging.ERROR))
    op_log.addHandler(_file("operation.log", logging.INFO))
    log.addHandler(_UiHandler())
    if sys.stderr is not None:
        console = logging.StreamHandler()
        console.setLevel(logging.WARNING)
        console.setFormatter(logging.Formatter(FORMAT))
        log.addHandler(console)

    def hook(exc_type, exc, tb):
        log.error("未处理的异常", exc_info=(exc_type, exc, tb))

    sys.excepthook = hook
    threading.excepthook = lambda a: hook(a.exc_type, a.exc_value, a.exc_traceback)
