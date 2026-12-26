"""检测项目：方案、相机配置、标定、通信配置的保存与加载。"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from ..core import paths
from ..core.settings import write_json_atomic
from ..pipeline.scheme import merge_scheme

FILE_NAME = "project.json"
FORMAT_VERSION = 1


class ProjectError(RuntimeError):
    pass


def safe_name(name: str) -> str:
    """去掉 Windows 文件名不允许的字符。"""
    return re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", name).strip(" .") or "未命名"


@dataclass
class Project:
    name: str = "未命名项目"
    folder: Path | None = None
    schemes: list[dict] = field(default_factory=lambda: [merge_scheme({})])
    active: int = 0
    cameras: list[dict] = field(default_factory=list)  # {name, spec}
    source: dict = field(default_factory=dict)
    calibration: dict = field(default_factory=dict)
    plc: dict = field(default_factory=dict)
    is_demo: bool = False
    notes: str = ""
    created: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M"))
    dirty: bool = False

    @property
    def scheme(self) -> dict:
        return self.schemes[self.active]

    @property
    def file(self) -> Path | None:
        return self.folder / FILE_NAME if self.folder else None

    # —— 方案 ——
    def add_scheme(self, name: str, base: dict | None = None) -> int:
        scheme = merge_scheme(base)
        existing = {s["name"] for s in self.schemes}
        unique, n = name, 2
        while unique in existing:
            unique, n = f"{name} {n}", n + 1
        scheme["name"] = unique
        self.schemes.append(scheme)
        self.dirty = True
        return len(self.schemes) - 1

    def remove_scheme(self, index: int) -> None:
        if len(self.schemes) == 1:
            raise ProjectError("项目至少需要保留一个检测方案")
        del self.schemes[index]
        if self.active > index or self.active >= len(self.schemes):
            self.active -= 1
        self.dirty = True

    # —— 存取 ——
    def to_dict(self) -> dict[str, Any]:
        return {"format": FORMAT_VERSION, "name": self.name, "created": self.created,
                "modified": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "is_demo": self.is_demo, "notes": self.notes,
                "active": self.active, "schemes": self.schemes, "cameras": self.cameras, "source": self.source,
                "calibration": self.calibration, "plc": self.plc}

    def save(self, folder: Path | None = None) -> Path:
        if folder is not None:
            self.folder = Path(folder)
        if self.folder is None:
            raise ProjectError("尚未指定保存位置")
        file = self.folder / FILE_NAME
        write_json_atomic(file, self.to_dict())
        self.dirty = False
        return file

    @classmethod
    def create(cls, name: str, parent: Path | None = None) -> Project:
        folder = (parent or paths.projects_dir()) / safe_name(name)
        if (folder / FILE_NAME).exists():
            raise ProjectError(f"项目已存在：{folder}")
        project = cls(name=name, folder=folder)
        project.save()
        return project

    @classmethod
    def load(cls, path: str | Path) -> Project:
        path = Path(path)
        file = path / FILE_NAME if path.is_dir() else path
        try:
            data = json.loads(file.read_text(encoding="utf-8"))
        except OSError as exc:
            raise ProjectError(f"无法读取项目文件：{file}") from exc
        except ValueError as exc:
            raise ProjectError(f"项目文件已损坏：{exc}") from exc
        if not isinstance(data, dict) or "schemes" not in data:
            raise ProjectError("这不是 VisionLab 项目文件")
        if data.get("format", 1) > FORMAT_VERSION:
            raise ProjectError("项目由更高版本的软件创建，请先升级软件")
        schemes = [merge_scheme(s) for s in data["schemes"]] or [merge_scheme({})]
        return cls(name=data.get("name", file.parent.name), folder=file.parent, schemes=schemes,
                   active=min(max(0, int(data.get("active", 0))), len(schemes) - 1), cameras=data.get("cameras", []),
                   source=data.get("source", {}), calibration=data.get("calibration", {}), plc=data.get("plc", {}),
                   is_demo=bool(data.get("is_demo")), notes=data.get("notes", ""), created=data.get("created", ""))

    def clone_scheme(self, index: int) -> int:
        base = copy.deepcopy(self.schemes[index])
        return self.add_scheme(base["name"] + " 副本", base)
