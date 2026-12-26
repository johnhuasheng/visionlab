"""检测方案：一次检测所需全部参数的默认结构。"""

from __future__ import annotations

import copy
from typing import Any

from ..vision.defects import DEFAULT_RECIPE

MODES = {"detect": "目标检测", "defect": "缺陷检测", "measure": "尺寸测量", "track": "追踪计数", "ocr": "文字识别",
         "flow": "检测流程"}

DEFAULT_SCHEME: dict[str, Any] = {
    "name": "默认方案",
    "mode": "detect",
    "product": "默认型号",
    "detect": {"model": "", "conf": 0.35, "iou": 0.5, "classes": None, "roi": None, "imgsz": 640, "rules": []},
    "defect": {**copy.deepcopy(DEFAULT_RECIPE), "model": ""},
    "measure": {"auto": True, "segment": {"method": "otsu", "value": 128, "invert": False, "min_area": 1000},
                "items": [], "tolerances": {}},
    "track": {"source": "model", "colors": [], "min_area": 800, "min_fill": 0.0, "lines": [], "zones": [],
              "margin": 6.0, "buffer": 30, "trail": True, "roi": None, "record": True},
    "ocr": {"roi": None, "read_text": True, "read_code": True, "min_score": 0.5, "regex": "", "expected": []},
    "flow": {"nodes": [], "links": []},
}


def merge_scheme(user: dict | None) -> dict:
    out = copy.deepcopy(DEFAULT_SCHEME)

    def merge(base: dict, extra: dict) -> None:
        for key, value in extra.items():
            # tolerances 等用户自定义键的字典整体替换，其余逐层合并
            if isinstance(value, dict) and isinstance(base.get(key), dict) and base[key]:
                merge(base[key], value)
            else:
                base[key] = copy.deepcopy(value)

    merge(out, user or {})
    return out
