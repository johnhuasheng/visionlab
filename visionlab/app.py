"""图形界面启动。"""

from __future__ import annotations

import sys

from . import APP_NAME, __version__


def run(argv: list[str]) -> int:
    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtWidgets import QApplication

    from .core import log as vlog
    from .core.settings import Settings
    from .data.database import Database

    vlog.setup()
    if sys.platform == "win32":  # 任务栏使用自己的图标而不是 python.exe 的
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("VisionLab.App")
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(__version__)
    settings = Settings()

    from .ui import icons, theme
    from .ui.main_window import MainWindow

    theme.apply(app, settings.get("ui.theme"), settings.get("ui.font_size"))
    app.setWindowIcon(icons.app_icon())
    window = MainWindow(settings, Database())
    window.show()
    QTimer.singleShot(50, window.startup)  # 先画出窗口，再打开项目
    return app.exec()
