"""可直接运行的示例项目。"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from ..core import paths
from ..flow.samples import part_size
from ..project.project import Project
from ..vision.calibration import Calibration, calibrate_scale
from . import synthetic as syn

GENERIC_MODEL = "pretrained/yolo11n.pt"


def _model(name: str) -> str:
    path = paths.bundled_models_dir() / name
    return str(path) if path.exists() else ""


def _camera(root: Path) -> Project:
    p = Project(name="示例1 摄像头实时物体识别", is_demo=True)
    p.schemes[0].update(name="物体识别", mode="detect", product="日常物体")
    p.schemes[0]["detect"]["model"] = _model(GENERIC_MODEL)
    p.source = {"kind": "camera", "index": 0, "width": 1280, "height": 720, "fps": 30, "controls": {}}
    p.cameras = [{"name": "笔记本自带摄像头", "spec": dict(p.source)}]
    p.notes = "使用通用 COCO 预训练模型识别日常物体，不能用于工业缺陷判定。"
    return p


def _parts(root: Path) -> Project:
    """尺寸与颜色检测：全部使用传统算法，公差以毫米给出。"""
    p = Project(name="示例2 工业零件尺寸与颜色检测", is_demo=True)
    calib = Calibration()
    calibrate_scale(calib, np.zeros((640, 880), np.uint8), (0, 0), (100, 0), 100 / syn.PLATE_PX_PER_MM)
    calib.note = "合成示例图片的已知比例：5 像素 = 1 毫米"
    p.calibration = calib.to_dict()

    def tol(nominal: float, t: float) -> dict:
        return {"nominal": nominal, "minus": t, "plus": t, "unit": "mm"}

    s = p.schemes[0]
    s.update(name="零件综合检测", mode="defect", product="DEMO-金属支架")
    s["defect"]["template"] = str(root / "parts" / "golden" / "合格品模板.png")
    s["defect"]["size"] = {"enabled": True, "tolerances": {"长度": tol(120, 0.5), "宽度": tol(80, 0.5), "孔3直径": tol(24, 0.4)}}
    i = p.add_scheme("尺寸测量", {"mode": "measure", "product": "DEMO-金属支架"})
    p.schemes[i]["measure"]["tolerances"] = {"长度": tol(120, 0.5), "宽度": tol(80, 0.5)}
    if model := next(iter((paths.bundled_models_dir() / "demo").glob("*.pt")), None):
        i = p.add_scheme("AI 缺陷检测（合成数据模型）", p.schemes[0])
        p.schemes[i]["defect"].update(model=str(model), deep={"enabled": True, "conf": 0.35})
    i = p.add_scheme("尺寸检查流程", {"mode": "flow", "product": "DEMO-金属支架"})
    p.schemes[i]["flow"] = part_size()
    p.plc = {"mode": "virtual"}
    p.source = {"kind": "folder", "path": str(root / "parts" / "test")}
    p.notes = "图片由程序合成，用于演示软件功能，不是真实工业检测数据。"
    return p


def _conveyor(root: Path) -> Project:
    p = Project(name="示例3 传送带工件计数与自动分拣", is_demo=True)
    s = p.schemes[0]
    s.update(name="计数与分拣", mode="track", product="DEMO-混合工件")
    s["track"].update(
        source="color", min_fill=0.95, min_area=1500,
        colors=[{"name": "圆片", "low": [12, 120, 120], "high": [32, 255, 255]},
                {"name": "方块", "low": [95, 120, 100], "high": [115, 255, 255]},
                {"name": "六角", "low": [45, 80, 90], "high": [75, 255, 255]}],
        lines=[{"name": "分拣线", "p1": [900, 505], "p2": [900, 215]}],
        zones=[{"name": "检测区", "points": [[480, 215], [760, 215], [760, 505], [480, 505]]}])
    p.source = {"kind": "video", "path": str(root / "conveyor.mp4"), "loop": True}
    p.plc = {"mode": "virtual"}
    p.notes = "传送带视频由程序合成；有深色污点的工件为不合格品。真实工件信息见 conveyor.json。"
    return p


DEMOS: dict[str, tuple[str, Callable[[Path], Project]]] = {
    "camera": ("示例1 摄像头实时物体识别", _camera),
    "parts": ("示例2 工业零件尺寸与颜色检测", _parts),
    "conveyor": ("示例3 传送带工件计数与自动分拣", _conveyor),
}


def build_demo(key: str) -> Project:
    """每次打开都重新生成项目文件，用户的改动应另存为新项目。"""
    root = syn.ensure_demo_data()
    project = DEMOS[key][1](root)
    project.folder = paths.projects_dir() / "示例项目" / project.name
    project.save()
    return project
