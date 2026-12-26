"""主题：深灰与浅色两套，共用同一组语义颜色名。"""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PySide6.QtWidgets import QApplication

from ..core import paths


@dataclass(frozen=True)
class Palette:
    name: str
    window: str  # 窗口底色
    panel: str  # 面板
    field: str  # 输入框
    raised: str  # 按钮、表头
    hover: str
    border: str
    text: str
    muted: str
    accent: str
    accent_text: str
    selection: str
    canvas: str  # 图像区背景
    ok: str
    ng: str
    unknown: str


DARK = Palette("dark", "#1f2124", "#26282c", "#1b1d20", "#303338", "#3a3e44", "#3b3f45", "#d6d9de", "#8d939c",
               "#4a90e2", "#ffffff", "#2f4a6b", "#141517", "#4caf73", "#e0605a", "#d6a23f")
LIGHT = Palette("light", "#e9ebee", "#f7f8f9", "#ffffff", "#e4e7eb", "#d8dce1", "#c3c8cf", "#24272b", "#666d76",
                "#1f6fc9", "#ffffff", "#cfe1f6", "#d3d6da", "#2b8a50", "#c63f39", "#a8761a")

# 类别颜色：在深、浅画面上都易分辨，按类别序号循环
SERIES = ["#4a90e2", "#e08a3c", "#4caf73", "#c86dd7", "#d6b13f", "#3fb8b0", "#e0605a", "#8f9be8", "#9bb84a", "#d9779b"]

current: Palette = DARK


def verdict_color(verdict: str | None) -> str:
    return {"OK": current.ok, "NG": current.ng, "UNKNOWN": current.unknown}.get(str(verdict), current.muted)


def _svg_files(p: Palette) -> dict[str, str]:
    """样式表中的小图形需要文件路径，按主题写入缓存目录。"""
    folder = paths.sub("cache")
    shapes = {
        "check": f'<path d="M3.5 8.5l3 3 6-7" fill="none" stroke="{p.accent_text}" stroke-width="2"/>',
        "dash": f'<path d="M4 8h8" stroke="{p.accent_text}" stroke-width="2"/>',
        "down": f'<path d="M4 6l4 4 4-4" fill="none" stroke="{p.muted}" stroke-width="1.6"/>',
        "up": f'<path d="M4 10l4-4 4 4" fill="none" stroke="{p.muted}" stroke-width="1.6"/>',
        "right": f'<path d="M6 4l4 4-4 4" fill="none" stroke="{p.muted}" stroke-width="1.6"/>',
        "radio": f'<circle cx="8" cy="8" r="3.2" fill="{p.accent_text}"/>',
    }
    out = {}
    for name, body in shapes.items():
        file = folder / f"{p.name}_{name}.svg"
        file.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 16 16">{body}</svg>',
                        encoding="utf-8")
        out[name] = file.as_posix()
    return out


def _qss(p: Palette) -> str:
    s = _svg_files(p)
    return f"""
QWidget {{ color: {p.text}; }}
QMainWindow, QDialog {{ background: {p.window}; }}
QMainWindow::separator {{ background: {p.window}; width: 5px; height: 5px; }}
QMainWindow::separator:hover {{ background: {p.accent}; }}
QToolTip {{ background: {p.raised}; color: {p.text}; border: 1px solid {p.border}; padding: 4px 6px; }}

QMenuBar {{ background: {p.window}; padding: 1px 4px; }}
QMenuBar::item {{ padding: 4px 9px; background: transparent; }}
QMenuBar::item:selected {{ background: {p.hover}; }}
QMenu {{ background: {p.panel}; border: 1px solid {p.border}; padding: 4px 0; }}
QMenu::item {{ padding: 5px 28px 5px 26px; }}
QMenu::item:selected {{ background: {p.selection}; }}
QMenu::item:disabled {{ color: {p.muted}; }}
QMenu::separator {{ height: 1px; background: {p.border}; margin: 4px 8px; }}
QMenu::icon {{ padding-left: 6px; }}

QToolBar {{ background: {p.panel}; border: 0; border-bottom: 1px solid {p.border}; spacing: 1px; padding: 3px 6px; }}
QToolBar::separator {{ background: {p.border}; width: 1px; margin: 5px 6px; }}
QToolButton {{ background: transparent; border: 1px solid transparent; border-radius: 3px; padding: 4px 6px; }}
QToolButton:hover {{ background: {p.hover}; }}
QToolButton:pressed, QToolButton:checked {{ background: {p.selection}; border-color: {p.accent}; }}
QToolButton:disabled {{ color: {p.muted}; }}
QToolButton::menu-indicator {{ image: none; }}

QDockWidget {{ titlebar-close-icon: none; titlebar-normal-icon: none; }}
QDockWidget > QWidget {{ background: {p.panel}; }}
QWidget#panel, QScrollArea, QScrollArea > QWidget > QWidget {{ background: {p.panel}; }}
QScrollArea {{ border: 0; }}
QWidget#dockTitle {{ background: {p.raised}; border-bottom: 1px solid {p.border}; }}
QWidget#dockTitle QLabel {{ font-weight: 600; }}
QWidget#page {{ background: {p.window}; }}
QFrame#line {{ background: {p.border}; }}

QLabel#muted {{ color: {p.muted}; }}
QLabel#title {{ font-size: 13pt; font-weight: 600; }}
QLabel#warn {{ color: {p.unknown}; }}
QLabel#error {{ color: {p.ng}; }}

QPushButton {{ background: {p.raised}; border: 1px solid {p.border}; border-radius: 3px; padding: 4px 12px; min-height: 18px; }}
QPushButton:hover {{ background: {p.hover}; }}
QPushButton:pressed {{ background: {p.selection}; }}
QPushButton:checked {{ background: {p.selection}; border-color: {p.accent}; }}
QPushButton:disabled {{ color: {p.muted}; background: {p.panel}; }}
QPushButton#primary {{ background: {p.accent}; border-color: {p.accent}; color: {p.accent_text}; }}
QPushButton#primary:hover {{ background: {QColor(p.accent).lighter(112).name()}; }}
QPushButton#primary:disabled {{ background: {p.raised}; border-color: {p.border}; color: {p.muted}; }}

QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox, QDoubleSpinBox, QComboBox, QDateEdit {{
  background: {p.field}; border: 1px solid {p.border}; border-radius: 3px; padding: 3px 6px;
  selection-background-color: {p.accent}; selection-color: {p.accent_text}; }}
QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus,
QDateEdit:focus {{ border-color: {p.accent}; }}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{ color: {p.muted}; background: {p.panel}; }}
QComboBox::drop-down, QDateEdit::drop-down {{ border: 0; width: 20px; }}
QComboBox::down-arrow, QDateEdit::down-arrow {{ image: url({s['down']}); width: 14px; height: 14px; }}
QComboBox QAbstractItemView {{ background: {p.panel}; border: 1px solid {p.border}; selection-background-color: {p.selection};
  selection-color: {p.text}; outline: 0; }}
QSpinBox::up-button, QDoubleSpinBox::up-button {{ border: 0; width: 16px; subcontrol-position: top right; }}
QSpinBox::down-button, QDoubleSpinBox::down-button {{ border: 0; width: 16px; subcontrol-position: bottom right; }}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{ image: url({s['up']}); width: 10px; height: 10px; }}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{ image: url({s['down']}); width: 10px; height: 10px; }}

QCheckBox, QRadioButton {{ spacing: 7px; }}
QCheckBox::indicator, QRadioButton::indicator {{ width: 14px; height: 14px; border: 1px solid {p.muted}; background: {p.field}; }}
QCheckBox::indicator {{ border-radius: 2px; }}
QRadioButton::indicator {{ border-radius: 8px; }}
QCheckBox::indicator:checked {{ background: {p.accent}; border-color: {p.accent}; image: url({s['check']}); }}
QCheckBox::indicator:indeterminate {{ background: {p.accent}; border-color: {p.accent}; image: url({s['dash']}); }}
QRadioButton::indicator:checked {{ background: {p.accent}; border-color: {p.accent}; image: url({s['radio']}); }}
QCheckBox::indicator:disabled, QRadioButton::indicator:disabled {{ border-color: {p.border}; }}

QSlider::groove:horizontal {{ height: 3px; background: {p.border}; border-radius: 1px; }}
QSlider::sub-page:horizontal {{ background: {p.accent}; border-radius: 1px; }}
QSlider::handle:horizontal {{ background: {p.text}; width: 10px; height: 14px; margin: -6px 0; border-radius: 2px; }}
QSlider::handle:horizontal:hover {{ background: {p.accent}; }}
QSlider::handle:horizontal:disabled, QSlider::sub-page:horizontal:disabled {{ background: {p.muted}; }}

QTreeView, QListView, QTableView {{ background: {p.panel}; border: 1px solid {p.border}; outline: 0;
  alternate-background-color: {p.window}; gridline-color: {p.border}; selection-background-color: {p.selection};
  selection-color: {p.text}; }}
QTreeView#flat, QListView#flat {{ border: 0; }}
QTreeView::item, QListView::item {{ padding: 4px 4px; }}
QTreeView::item:hover, QListView::item:hover {{ background: {p.hover}; }}
QTreeView::item:selected, QListView::item:selected {{ background: {p.selection}; color: {p.text}; }}
QTreeView::branch {{ background: transparent; }}
QTreeView::branch:has-children:closed {{ image: url({s['right']}); }}
QTreeView::branch:has-children:open {{ image: url({s['down']}); }}
QHeaderView {{ background: {p.raised}; }}
QHeaderView::section {{ background: {p.raised}; border: 0; border-right: 1px solid {p.border}; border-bottom: 1px solid {p.border};
  padding: 4px 6px; }}
QTableCornerButton::section {{ background: {p.raised}; border: 0; }}

QTabWidget::pane {{ border: 0; border-top: 1px solid {p.border}; background: {p.panel}; }}
QTabBar {{ background: transparent; }}
QTabBar::tab {{ background: transparent; color: {p.muted}; padding: 5px 13px; border: 0; border-bottom: 2px solid transparent; }}
QTabBar::tab:hover {{ color: {p.text}; }}
QTabBar::tab:selected {{ color: {p.text}; border-bottom-color: {p.accent}; }}

QScrollBar:vertical {{ background: transparent; width: 10px; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; }}
QScrollBar::handle {{ background: {p.border}; border-radius: 3px; margin: 2px; }}
QScrollBar::handle:vertical {{ min-height: 28px; }}
QScrollBar::handle:horizontal {{ min-width: 28px; }}
QScrollBar::handle:hover {{ background: {p.muted}; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{ background: none; border: 0; height: 0; width: 0; }}

QProgressBar {{ background: {p.field}; border: 1px solid {p.border}; border-radius: 2px; text-align: center; height: 16px; }}
QProgressBar::chunk {{ background: {p.accent}; }}
QStatusBar {{ background: {p.raised}; border-top: 1px solid {p.border}; }}
QStatusBar::item {{ border: 0; }}
QSplitter::handle {{ background: {p.window}; }}
QSplitter::handle:hover {{ background: {p.accent}; }}
QGroupBox {{ border: 1px solid {p.border}; border-radius: 3px; margin-top: 9px; padding-top: 8px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 8px; padding: 0 4px; color: {p.muted}; }}
"""


def ui_font(size: int) -> QFont:
    families = set(QFontDatabase.families())
    preferred = ["Microsoft YaHei UI", "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC"]
    font = QFont()
    font.setFamilies([f for f in preferred if f in families] or [font.family()])
    font.setPointSize(size)
    return font


def apply(app: QApplication, name: str, font_size: int = 9) -> Palette:
    global current
    current = LIGHT if name == "light" else DARK
    p = current
    app.setStyle("Fusion")
    palette = QPalette()
    role = QPalette.ColorRole
    for key, value in ((role.Window, p.window), (role.Base, p.field), (role.AlternateBase, p.panel), (role.Button, p.raised),
                       (role.WindowText, p.text), (role.Text, p.text), (role.ButtonText, p.text), (role.ToolTipText, p.text),
                       (role.ToolTipBase, p.raised), (role.Highlight, p.accent), (role.HighlightedText, p.accent_text),
                       (role.PlaceholderText, p.muted), (role.Link, p.accent)):
        palette.setColor(key, QColor(value))
    for key in (role.WindowText, role.Text, role.ButtonText):
        palette.setColor(QPalette.ColorGroup.Disabled, key, QColor(p.muted))
    app.setPalette(palette)
    app.setFont(ui_font(font_size))
    app.setStyleSheet(_qss(p))
    return p
