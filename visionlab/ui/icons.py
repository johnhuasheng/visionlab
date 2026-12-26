"""线性矢量图标：统一 24×24 网格、1.7 线宽，颜色随主题变化。"""

from __future__ import annotations

from functools import lru_cache

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

from . import theme

_P = {
    "app": '<path d="M4 8V4h4M16 4h4v4M20 16v4h-4M8 20H4v-4"/><circle cx="12" cy="12" r="4"/><circle cx="12" cy="12" r="1" fill="C"/>',
    "new": '<path d="M6 3h8l4 4v14H6zM14 3v4h4M12 11v6M9 14h6"/>',
    "open": '<path d="M3 19V5h6l2 3h9v3M3 19l3-8h16l-3 8z"/>',
    "save": '<path d="M4 4h13l3 3v13H4zM8 4v5h7V4M7 20v-7h10v7"/>',
    "camera": '<path d="M3 7h4l2-3h6l2 3h4v12H3z"/><circle cx="12" cy="13" r="3.6"/>',
    "video": '<path d="M3 6h12v12H3zM15 10l6-3v10l-6-3"/>',
    "image": '<path d="M3 5h18v14H3zM3 16l5-5 4 4 3-3 6 5"/><circle cx="15.500" cy="9" r="1.300"/>',
    "folder": '<path d="M3 5h6l2 3h10v11H3z"/>',
    "stream": '<circle cx="12" cy="12" r="1.600" fill="C"/><path d="M8.500 15.500a5 5 0 010-7M15.500 8.500a5 5 0 010 7M5.600 18.400a9 9 0 010-12.800M18.400 5.600a9 9 0 010 12.800"/>',
    "play": '<path d="M7 4.500v15l12-7.500z" fill="C"/>',
    "pause": '<path d="M7 5h3v14H7zM14 5h3v14h-3z" fill="C"/>',
    "step": '<path d="M5 5v14l10-7z" fill="C"/><path d="M18 5v14"/>',
    "stop": '<path d="M6 6h12v12H6z" fill="C"/>',
    "record": '<circle cx="12" cy="12" r="8.500"/><circle cx="12" cy="12" r="4" fill="C"/>',
    "snapshot": '<path d="M3 8V4h4M17 4h4v4M21 16v4h-4M7 20H3v-4"/><circle cx="12" cy="12" r="3.500"/>',
    "inspect": '<circle cx="11" cy="11" r="6.500"/><path d="M16 16l5 5M8.500 11l2 2 3.500-4"/>',
    "detect": '<path d="M4 8V4h4M16 4h4v4M20 16v4h-4M8 20H4v-4M8 9h8v6H8z"/>',
    "defect": '<path d="M12 3l9 16.500H3zM12 9v5M12 16.700v.6"/>',
    "measure": '<path d="M3 15L15 3l6 6L9 21zM7 11l2 2M10 8l3 3M13 5l2 2"/>',
    "track": '<circle cx="18" cy="6" r="2.500"/><path d="M3 20c2-1 2-5 5-5s3 2 5 0 1-6 3.200-7.500"/><circle cx="3.500" cy="20" r="1" fill="C"/>',
    "ocr": '<path d="M4 8V4h4M16 4h4v4M20 16v4h-4M8 20H4v-4M8 9h8M12 9v7"/>',
    "flow": '<path d="M3 4h7v5H3zM14 15h7v5h-7zM3 15h7v5H3zM6.500 9v6M10 6.500h7.500V15"/>',
    "label": '<path d="M4 6h11v11H4z"/><path d="M13 13l7 7M20 16v4h-4" /><circle cx="4" cy="6" r="1" fill="C"/><circle cx="15" cy="17" r="1" fill="C"/>',
    "train": '<path d="M3 20h18M4 16l5-5 4 3 7-9M15 5h5v5"/>',
    "models": '<path d="M12 3l8 4.500v9L12 21l-8-4.500v-9zM4 7.500l8 4.500 8-4.500M12 12v9"/>',
    "plc": '<path d="M4 4h16v16H4zM8 8h3M8 12h3M8 16h3M15 8v8"/><circle cx="15" cy="8" r="1" fill="C"/>',
    "stats": '<path d="M4 20V10h4v10M10 20V4h4v16M16 20v-7h4v7M2.500 20h19"/>',
    "settings": '<circle cx="12" cy="12" r="3"/><path d="M12 3v3M12 18v3M3 12h3M18 12h3M5.600 5.600l2.200 2.200M16.200 16.200l2.200 2.200M18.400 5.600l-2.200 2.200M7.800 16.200l-2.200 2.200"/>',
    "fit": '<path d="M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5"/>',
    "one": '<path d="M4 8l3-2v12M17 8l3-2v12M12 9v.5M12 15v.5"/>',
    "compare": '<path d="M3 5h18v14H3zM12 3v18"/><path d="M12 5h9v14h-9z" fill="C" fill-opacity=".25" stroke="none"/>',
    "fullscreen": '<path d="M14 4h6v6M20 4l-7 7M10 20H4v-6M4 20l7-7"/>',
    "rect": '<path d="M5 6h14v12H5z"/><circle cx="5" cy="6" r="1.300" fill="C"/><circle cx="19" cy="18" r="1.300" fill="C"/>',
    "line": '<path d="M5 19L19 5"/><circle cx="5" cy="19" r="1.700" fill="C"/><circle cx="19" cy="5" r="1.700" fill="C"/>',
    "polygon": '<path d="M12 4l8 6-3 9H7l-3-9z"/>',
    "angle": '<path d="M20 19H4L15 5M11.500 19a8 8 0 00-2.600-6"/>',
    "circle": '<circle cx="12" cy="12" r="8"/><path d="M4 12h16"/>',
    "caliper": '<path d="M5 4v16M19 4v16M5 12h14M8 9l-3 3 3 3M16 9l3 3-3 3"/>',
    "add": '<path d="M12 5v14M5 12h14"/>',
    "delete": '<path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13M10 11v5M14 11v5"/>',
    "edit": '<path d="M4 20l1-4L16 5l3 3L8 19zM14 7l3 3"/>',
    "refresh": '<path d="M20 11a8 8 0 10-2.300 6M20 5v6h-6"/>',
    "export": '<path d="M12 15V4M8 8l4-4 4 4M4 15v5h16v-5"/>',
    "import": '<path d="M12 4v11M8 11l4 4 4-4M4 15v5h16v-5"/>',
    "report": '<path d="M6 3h8l4 4v14H6zM14 3v4h4M9 17v-3M12 17v-6M15 17v-4"/>',
    "theme": '<circle cx="12" cy="12" r="8.500"/><path d="M12 3.500a8.500 8.500 0 010 17z" fill="C"/>',
    "log": '<path d="M4 5h16M4 10h16M4 15h10M4 20h7"/>',
    "monitor": '<path d="M3 12h4l3-7 4 14 3-7h4"/>',
    "calib": '<path d="M4 4h16v16H4z"/><path d="M4 4h5.300v5.300H4zM14.700 4H20v5.300h-5.300zM9.300 9.300h5.400v5.400H9.300zM4 14.700h5.300V20H4zM14.700 14.700H20V20h-5.300z" fill="C" stroke="none"/>',
    "help": '<circle cx="12" cy="12" r="8.500"/><path d="M9.500 9.500a2.500 2.500 0 113.500 2.300c-.7.400-1 .8-1 1.700M12 16.500v.5"/>',
    "check": '<path d="M5 12.500l4.500 4.500L19 7"/>',
    "close": '<path d="M6 6l12 12M18 6L6 18"/>',
    "float": '<path d="M8 8h12v12H8zM16 8V4H4v12h4"/>',
    "prev": '<path d="M15 5l-7 7 7 7"/>',
    "next": '<path d="M9 5l7 7-7 7"/>',
    "wand": '<path d="M4 20L15 9M17 3v4M15 5h4M20 11v3M18.500 12.500h3M8 4v3M6.500 5.500h3"/>',
    "link": '<circle cx="6" cy="12" r="2.500"/><circle cx="18" cy="6" r="2.500"/><circle cx="18" cy="18" r="2.500"/><path d="M8.300 11l7.400-4M8.300 13l7.400 4"/>',
}


def names() -> list[str]:
    return list(_P)


@lru_cache(maxsize=1024)
def _pixmap(name: str, color: str, size: int) -> QPixmap:
    body = _P[name].replace('"C"', f'"{color}"')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><g fill="none" stroke="{color}" stroke-width="1.7" '
           f'stroke-linecap="round" stroke-linejoin="round">{body}</g></svg>')
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    QSvgRenderer(QByteArray(svg.encode())).render(painter, QRectF(0, 0, size, size))
    painter.end()
    return pixmap


def icon(name: str, color: str | None = None) -> QIcon:
    p = theme.current
    out = QIcon()
    for size in (16, 20, 24, 32, 48, 64):
        out.addPixmap(_pixmap(name, color or p.text, size))
        out.addPixmap(_pixmap(name, p.muted, size), QIcon.Mode.Disabled)
    return out


def app_icon() -> QIcon:
    out = QIcon()
    for size in (16, 24, 32, 48, 64, 128, 256):
        out.addPixmap(_pixmap("app", "#4a90e2", size))
    return out
