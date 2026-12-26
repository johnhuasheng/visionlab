"""应用设置：JSON 存储，支持恢复默认。"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any

from . import paths

DEFAULTS: dict[str, Any] = {
    "ui": {"theme": "dark", "font_size": 9, "log_lines": 2000, "layout": "", "geometry": ""},
    "device": {"prefer": "auto", "half": True},
    "capture": {"width": 1280, "height": 720, "fps": 30, "drop_frames": False, "reconnect": True},
    "inspection": {
        "save_ng": True, "save_ok": False, "save_unknown": True,
        "trigger": "interval", "interval_s": 1.0, "product": "默认型号",
    },
    "ocr": {"engine": "auto"},
    "autosave": {"enabled": True, "interval_s": 60},
    "recent_projects": [],
    "last_project": "",
}


def _merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def write_json_atomic(path: Path, data: Any) -> None:
    """先写临时文件再替换，避免断电产生半个文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


class Settings:
    def __init__(self, file: Path | None = None):
        self.file = file or paths.settings_file()
        self.data = copy.deepcopy(DEFAULTS)
        self.load_error = ""
        self.load()

    def load(self) -> None:
        if not self.file.exists():
            return
        try:
            self.data = _merge(DEFAULTS, json.loads(self.file.read_text(encoding="utf-8")))
        except (OSError, ValueError) as exc:
            # 保留损坏的文件供排查，用默认值继续运行
            self.load_error = f"设置文件损坏，已使用默认设置：{exc}"
            self.file.replace(self.file.with_suffix(".broken.json"))

    def save(self) -> None:
        write_json_atomic(self.file, self.data)

    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def set(self, dotted: str, value: Any, save: bool = True) -> None:
        *parents, leaf = dotted.split(".")
        node = self.data
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = value
        if save:
            self.save()

    def reset(self) -> None:
        recent = self.data.get("recent_projects", [])
        self.data = copy.deepcopy(DEFAULTS)
        self.data["recent_projects"] = recent
        self.save()

    def add_recent(self, path: str) -> None:
        items = [p for p in self.data["recent_projects"] if p != path]
        self.data["recent_projects"] = [path, *items][:10]
        self.data["last_project"] = path
        self.save()
