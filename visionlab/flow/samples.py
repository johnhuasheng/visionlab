"""内置流程示例。"""

from __future__ import annotations


def _graph(nodes: list[tuple], links: list[str]) -> dict:
    """nodes: (id, 类型, 列, 行, 参数[, 名称])；links: "a.out>b.in"。"""
    out = {"nodes": [{"id": n[0], "type": n[1], "x": n[2] * 230.0, "y": n[3] * 130.0, "params": n[4], "name": n[5] if len(n) > 5 else ""}
                     for n in nodes], "links": []}
    for text in links:
        a, b = text.split(">")
        (f, o), (t, i) = a.split("."), b.split(".")
        out["links"].append({"from": f, "out": o, "to": t, "in": i})
    return out


def part_size() -> dict:
    """零件尺寸：标定后的毫米公差检查，写库并输出到 PLC。"""
    return _graph(
        [("cap", "capture", 0, 0, {}), ("gray", "gray", 0, 1, {}), ("blur", "gaussian", 0, 2, {"ksize": 5}),
         ("size", "measure", 1, 0, {"mode": "auto"}),
         ("bin", "threshold", 1, 2, {"method": "otsu", "morph": "open", "morph_size": 3}),
         ("cont", "contours", 2, 2, {"min_area": 20000}),
         ("len", "condition", 2, 0, {"title": "长度", "kind": "value", "item": "长度", "low": 119.5, "high": 120.5, "unit": "mm"}),
         ("wid", "condition", 2, 1, {"title": "宽度", "kind": "value", "item": "宽度", "low": 79.5, "high": 80.5, "unit": "mm"}),
         ("num", "condition", 3, 2, {"title": "零件数量", "kind": "count", "low": 1, "high": 1}),
         ("res", "result", 3, 0.6, {}),
         ("db", "database", 4, 0, {}), ("save", "save", 4, 1, {"when": "bad", "annotated": True}), ("plc", "plc", 4, 2, {})],
        ["cap.image>gray.image", "gray.image>blur.image", "blur.image>size.image", "blur.image>bin.image", "bin.image>cont.image",
         "size.values>len.data", "size.values>wid.data", "cont.objects>num.data", "len.verdict>res.verdict", "wid.verdict>res.verdict",
         "num.verdict>res.verdict", "size.values>res.data", "cont.objects>res.data", "res.verdict>db.verdict", "cap.image>save.image",
         "res.verdict>save.verdict", "res.verdict>plc.verdict"])


def label_check() -> dict:
    """标签核对：文字与条码。"""
    return _graph(
        [("cap", "capture", 0, 0.5, {}), ("enh", "enhance", 1, 0.5, {"method": "clahe"}), ("ocr", "ocr", 2, 0.5, {}),
         ("sn", "condition", 3, 0.5, {"title": "序列号", "kind": "text", "match": "regex", "expected": r"VL\d{8}[A-Z0-9]{2}"}),
         ("res", "result", 4, 0.5, {}), ("db", "database", 5, 0.5, {})],
        ["cap.image>enh.image", "enh.image>ocr.image", "ocr.texts>sn.data", "sn.verdict>res.verdict", "ocr.texts>res.data",
         "res.verdict>db.verdict"])


def color_count() -> dict:
    return _graph(
        [("cap", "capture", 0, 0.5, {}), ("col", "color", 1, 0.5, {"name": "方块", "min_area": 1500}),
         ("num", "condition", 2, 0, {"title": "数量", "kind": "count", "low": 1, "high": 5}), ("res", "result", 3, 0.5, {})],
        ["cap.image>col.image", "col.objects>num.data", "num.verdict>res.verdict", "col.objects>res.data"])


SAMPLES = {"零件尺寸检查": part_size, "标签内容核对": label_check, "颜色目标计数": color_count}
