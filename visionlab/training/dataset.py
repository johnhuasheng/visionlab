"""数据集管理。

目录结构：images/ 图片，labels/ YOLO 标注，dataset.json 类别与划分。
没有标注文件表示“未标注”；空标注文件表示“已确认图中没有目标”。
"""

from __future__ import annotations

import hashlib
import json
import random
import shutil
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from ..core import paths
from ..core.imgio import imread, imwrite, list_images
from ..core.settings import write_json_atomic
from ..project.project import safe_name

SPLITS = {"train": "训练集", "val": "验证集", "test": "测试集"}


class DatasetError(RuntimeError):
    pass


@dataclass
class Box:
    """归一化的 YOLO 标注框。"""

    cls: int
    cx: float
    cy: float
    w: float
    h: float

    def pixels(self, width: int, height: int) -> tuple[float, float, float, float]:
        return ((self.cx - self.w / 2) * width, (self.cy - self.h / 2) * height,
                (self.cx + self.w / 2) * width, (self.cy + self.h / 2) * height)

    @classmethod
    def from_pixels(cls, class_id: int, x1: float, y1: float, x2: float, y2: float, width: int, height: int) -> Box:
        x1, x2 = sorted((min(max(x1, 0), width), min(max(x2, 0), width)))
        y1, y2 = sorted((min(max(y1, 0), height), min(max(y2, 0), height)))
        return cls(class_id, (x1 + x2) / 2 / width, (y1 + y2) / 2 / height, (x2 - x1) / width, (y2 - y1) / height)


@dataclass
class Issue:
    level: str  # error / warning
    text: str
    image: str = ""


@dataclass
class Dataset:
    folder: Path
    name: str = ""
    classes: list[str] = field(default_factory=list)
    splits: dict[str, str] = field(default_factory=dict)  # 图片名 → train/val/test
    synthetic: bool = False
    created: str = ""

    # —— 创建与读写 ——
    @classmethod
    def create(cls, name: str, classes: list[str] | None = None, parent: Path | None = None, synthetic: bool = False) -> Dataset:
        folder = (parent or paths.datasets_dir()) / safe_name(name)
        if folder.exists():
            raise DatasetError(f"数据集已存在：{name}")
        for sub in ("images", "labels"):
            (folder / sub).mkdir(parents=True)
        data = cls(folder, name, list(classes or []), {}, synthetic, datetime.now().strftime("%Y-%m-%d %H:%M"))
        data.save()
        return data

    @classmethod
    def load(cls, folder: str | Path) -> Dataset:
        folder = Path(folder)
        try:
            d = json.loads((folder / "dataset.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise DatasetError(f"无法读取数据集：{exc}") from exc
        return cls(folder, d["name"], d["classes"], d.get("splits", {}), d.get("synthetic", False), d.get("created", ""))

    def save(self) -> None:
        write_json_atomic(self.folder / "dataset.json", {"name": self.name, "classes": self.classes, "splits": self.splits,
                                                          "synthetic": self.synthetic, "created": self.created})

    @staticmethod
    def list_all() -> list[Path]:
        return sorted(p.parent for p in paths.datasets_dir().glob("*/dataset.json"))

    # —— 图片 ——
    @property
    def images_dir(self) -> Path:
        return self.folder / "images"

    def images(self) -> list[Path]:
        return list_images(self.images_dir)

    def label_path(self, image: str | Path) -> Path:
        return self.folder / "labels" / (Path(image).stem + ".txt")

    def _free_name(self, stem: str, suffix: str) -> str:
        """标注按主文件名对应，因此不同扩展名的同名图片也视为冲突。"""
        used = {p.stem.lower() for p in self.images_dir.iterdir()}
        name, n = stem, 2
        while name.lower() in used:
            name, n = f"{stem}_{n}", n + 1
        return name + suffix

    def import_images(self, files: list[str | Path], progress: Callable[[int, int], None] | None = None
                      ) -> tuple[int, int, int]:
        """复制图片，返回（导入, 重复, 损坏）。同目录 labels/ 下的 YOLO 标注会一并导入。"""
        known = {self._digest(p) for p in self.images()}
        added = duplicate = broken = 0
        for i, f in enumerate(files, 1):
            f = Path(f)
            if progress:
                progress(i, len(files))
            if imread(f) is None:
                broken += 1
                continue
            digest = self._digest(f)
            if digest in known:
                duplicate += 1
                continue
            known.add(digest)
            name = self._free_name(f.stem, f.suffix.lower())
            shutil.copy2(f, self.images_dir / name)
            label = f.parent.parent / "labels" / (f.stem + ".txt")
            if f.parent.name == "images" and label.exists():
                shutil.copy2(label, self.label_path(name))
            added += 1
        return added, duplicate, broken

    def add_capture(self, image: np.ndarray) -> Path:
        name = self._free_name(datetime.now().strftime("cap_%Y%m%d_%H%M%S_%f")[:-3], ".jpg")
        path = self.images_dir / name
        imwrite(path, image)
        return path

    def remove_image(self, image: Path) -> None:
        image.unlink(missing_ok=True)
        self.label_path(image).unlink(missing_ok=True)
        self.splits.pop(image.name, None)
        self.save()

    @staticmethod
    def _digest(path: Path) -> str:
        return hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()

    # —— 标注 ——
    def is_labeled(self, image: str | Path) -> bool:
        return self.label_path(image).exists()

    def read(self, image: str | Path) -> list[Box]:
        path = self.label_path(image)
        if not path.exists():
            return []
        out = []
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 5:
                try:
                    out.append(Box(int(float(parts[0])), *(float(v) for v in parts[1:])))
                except ValueError:
                    continue  # 由数据集检查报告
        return out

    def write(self, image: str | Path, boxes: list[Box]) -> None:
        text = "\n".join(f"{b.cls} {b.cx:.6f} {b.cy:.6f} {b.w:.6f} {b.h:.6f}" for b in boxes)
        self.label_path(image).write_text(text, encoding="utf-8")

    def clear_label(self, image: str | Path) -> None:
        self.label_path(image).unlink(missing_ok=True)

    # —— 类别 ——
    def add_class(self, name: str) -> int:
        name = name.strip()
        if not name:
            raise DatasetError("类别名称不能为空")
        if name in self.classes:
            raise DatasetError(f"类别“{name}”已存在")
        self.classes.append(name)
        self.save()
        return len(self.classes) - 1

    def rename_class(self, index: int, name: str) -> None:
        name = name.strip()
        if not name or (name in self.classes and self.classes.index(name) != index):
            raise DatasetError("名称为空或与其他类别重复")
        self.classes[index] = name
        self.save()

    def remove_class(self, index: int) -> int:
        """删除类别及其全部标注框，其余类别序号前移。返回删除的框数。"""
        removed = 0
        for image in self.images():
            if not self.is_labeled(image):
                continue
            boxes = self.read(image)
            keep = [b for b in boxes if b.cls != index]
            removed += len(boxes) - len(keep)
            for b in keep:
                b.cls -= b.cls > index
            self.write(image, keep)
        del self.classes[index]
        self.save()
        return removed

    def class_usage(self) -> Counter:
        return Counter(b.cls for p in self.images() for b in self.read(p))

    # —— 划分 ——
    def split(self, train: float = 0.8, val: float = 0.15, seed: int = 0) -> dict[str, int]:
        """对已标注图片按主要类别分层随机划分，保证各集合类别分布接近。"""
        labeled = [p for p in self.images() if self.is_labeled(p)]
        if len(labeled) < 3:
            raise DatasetError("至少需要 3 张已标注图片才能划分")
        groups: dict[int, list[str]] = {}
        for p in labeled:
            classes = [b.cls for b in self.read(p)]
            groups.setdefault(min(classes) if classes else -1, []).append(p.name)
        rng = random.Random(seed)
        self.splits = {}
        for key in sorted(groups):
            names = groups[key]
            rng.shuffle(names)
            n_train, n_val = round(len(names) * train), round(len(names) * val)
            for i, name in enumerate(names):
                self.splits[name] = "train" if i < n_train else "val" if i < n_train + n_val else "test"
        # 小数据集四舍五入后验证集可能为空，从训练集中移一张过去
        count = Counter(self.splits.values())
        if not count["val"]:
            source = "test" if count["test"] else "train"
            self.splits[next(k for k, v in self.splits.items() if v == source)] = "val"
        self.save()
        return dict(Counter(self.splits.values()))

    # —— 检查 ——
    def check(self) -> list[Issue]:
        issues: list[Issue] = []
        images = self.images()
        if not images:
            return [Issue("error", "数据集中没有图片")]
        if not self.classes:
            issues.append(Issue("error", "没有定义类别"))
        seen: dict[str, str] = {}
        usage: Counter = Counter()
        unlabeled = 0
        for p in images:
            if imread(p) is None:
                issues.append(Issue("error", "图片损坏，无法读取", p.name))
                continue
            digest = self._digest(p)
            if digest in seen:
                issues.append(Issue("warning", f"与 {seen[digest]} 内容相同，可能造成训练集与验证集泄漏", p.name))
            seen.setdefault(digest, p.name)
            label = self.label_path(p)
            if not label.exists():
                unlabeled += 1
                continue
            for n, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    c, cx, cy, w, h = (float(v) for v in line.split())
                except ValueError:
                    issues.append(Issue("error", f"标注第 {n} 行格式错误", p.name))
                    continue
                if not 0 <= c < len(self.classes):
                    issues.append(Issue("error", f"第 {n} 行类别序号 {c:g} 超出范围", p.name))
                    continue
                usage[int(c)] += 1
                if min(cx - w / 2, cy - h / 2) < -0.01 or max(cx + w / 2, cy + h / 2) > 1.01:
                    issues.append(Issue("error", f"第 {n} 行标注框超出图像", p.name))
                elif w * h < 1e-5 or min(w, h) < 0.002:
                    issues.append(Issue("warning", f"第 {n} 行标注框过小", p.name))
        if unlabeled:
            issues.append(Issue("warning", f"{unlabeled} 张图片尚未标注，不会参与训练"))
        for i, name in enumerate(self.classes):
            if usage[i] == 0:
                issues.append(Issue("warning", f"类别“{name}”没有任何标注"))
            elif usage[i] < 20:
                issues.append(Issue("warning", f"类别“{name}”仅 {usage[i]} 个标注，建议每类至少 100 个"))
        if usage and max(usage.values()) > 10 * min(v for v in usage.values() if v):
            issues.append(Issue("warning", "各类别标注数量相差超过 10 倍，少数类别可能学不好"))
        count = Counter(self.splits.get(p.name) for p in images if self.is_labeled(p))
        if not count["train"] or not count["val"]:
            issues.append(Issue("error", "尚未划分训练集与验证集"))
        elif count[None]:
            issues.append(Issue("warning", f"{count[None]} 张已标注图片未划分，请重新划分"))
        return issues

    # —— 训练配置 ——
    def write_yaml(self) -> Path:
        """生成 Ultralytics 数据配置。用图片清单文件表示划分，不移动图片。"""
        import yaml

        folder = self.folder / "splits"
        folder.mkdir(exist_ok=True)
        config: dict = {"path": str(self.folder.resolve()), "names": dict(enumerate(self.classes))}
        for split in SPLITS:
            files = [str((self.images_dir / n).resolve()) for n, s in sorted(self.splits.items())
                     if s == split and (self.images_dir / n).exists() and self.is_labeled(n)]
            (folder / f"{split}.txt").write_text("\n".join(files), encoding="utf-8")
            if files:
                config[split] = str((folder / f"{split}.txt").resolve())
        if "train" not in config or "val" not in config:
            raise DatasetError("训练集或验证集为空，请先划分数据集")
        path = self.folder / "data.yaml"
        path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
        return path


def make_demo_dataset(count: int = 160) -> Dataset:
    """合成缺陷示例数据集。已存在则直接打开。"""
    from ..demos.synthetic import DEFECT_CLASSES, NOTICE, make_defect_dataset

    folder = paths.datasets_dir() / "示例_合成缺陷数据"
    if (folder / "dataset.json").exists():
        return Dataset.load(folder)
    data = Dataset.create("示例_合成缺陷数据", DEFECT_CLASSES, synthetic=True)
    (folder / "说明_合成示例数据.txt").write_text(NOTICE, encoding="utf-8")
    make_defect_dataset(folder, count)
    data.split()
    return data
