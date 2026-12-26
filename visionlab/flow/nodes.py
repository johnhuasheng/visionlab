"""流程节点。每个节点声明端口与参数，并实现真实的处理逻辑。

端口数据类型：image 图像、objects 目标列表、values 测量值列表、texts 文字列表、verdict 判定。
"""

from __future__ import annotations

import math
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import cv2
import numpy as np

from ..ai.detector import DetectParams
from ..ai.ocr import OcrParams, run_ocr
from ..core.imgio import imread, imwrite, to_bgr
from ..core.types import CheckItem, Detection, FrameResult, Measurement, TextItem, Verdict, merge_verdicts
from ..vision import ops
from ..vision.measure import Ruler, caliper, measure_object, product_mask

if TYPE_CHECKING:
    from .engine import Services

TYPE_NAMES = {"image": "图像", "objects": "目标", "values": "测量值", "texts": "文字", "verdict": "判定"}


class NodeError(RuntimeError):
    """节点无法完成处理。说明文字直接显示给用户。"""


@dataclass(frozen=True)
class Port:
    key: str
    name: str
    types: tuple[str, ...]
    required: bool = True
    multi: bool = False  # 允许多条连线，数据按连线顺序合并为列表


@dataclass(frozen=True)
class Param:
    key: str
    name: str
    kind: str  # int / float / bool / choice / text / file / folder / model / roi / line / hsv
    default: Any
    low: float = 0
    high: float = 100
    step: float = 1
    options: tuple[tuple[str, Any], ...] = ()
    tip: str = ""
    when: tuple[str, tuple] | None = None  # (参数, 允许值)：仅在满足时显示


@dataclass
class Context:
    """一次执行的环境。commit 为假时不执行写盘、入库、通信等有外部影响的操作。"""

    result: FrameResult
    services: Services
    commit: bool = True
    live: bool = False
    failed: bool = False  # 已有识别或判断节点出错
    started: float = field(default_factory=time.perf_counter)


@dataclass
class Output:
    data: dict[str, Any] = field(default_factory=dict)
    text: str = ""  # 节点上显示的简要结果
    preview: np.ndarray | None = None  # 无图像输出的节点可给出预览图


def _rect(value) -> tuple[int, int, int, int] | None:
    return tuple(int(v) for v in value) if value else None  # type: ignore[return-value]


ROI = Param("roi", "检测区域", "roi", None, tip="在预览图上框选；不设置则处理整幅图像")


class Node:
    type: ClassVar[str]
    title: ClassVar[str]
    group: ClassVar[str]
    icon: ClassVar[str] = "flow"
    help: ClassVar[str] = ""
    inputs: ClassVar[tuple[Port, ...]] = ()
    outputs: ClassVar[tuple[Port, ...]] = ()
    params: ClassVar[tuple[Param, ...]] = ()
    rank: ClassVar[int] = 0  # 执行优先级：结果输出须在写库、通信之前完成

    def __init__(self, params: dict[str, Any] | None = None):
        self.p: dict[str, Any] = {q.key: q.default for q in self.params}
        self.p.update({k: v for k, v in (params or {}).items() if k in self.p})
        self._last_commit = -math.inf

    def run(self, ctx: Context, inputs: dict[str, Any]) -> Output:
        raise NotImplementedError

    def due(self, ctx: Context) -> bool:
        """视频流中限制写盘、入库、通信的频率；单张图片每张都执行。"""
        now = ctx.result.frame.captured_at
        if ctx.live and now - self._last_commit < float(self.p.get("interval", 0)):
            return False
        self._last_commit = now
        return True


REGISTRY: dict[str, type[Node]] = {}


def register(cls: type[Node]) -> type[Node]:
    REGISTRY[cls.type] = cls
    return cls


IMAGE_IN = (Port("image", "图像", ("image",)),)
IMAGE_OUT = (Port("image", "图像", ("image",)),)
OBJECTS_OUT = Port("objects", "目标", ("objects",))


# —— 输入 ——
@register
class Capture(Node):
    type, title, group, icon = "capture", "图像采集", "输入", "camera"
    help = "取得当前图像来源（相机、视频、图片）的画面，或读取指定的图片文件。"
    outputs = IMAGE_OUT
    params = (Param("source", "来源", "choice", "current", options=(("当前图像来源", "current"), ("指定图片文件", "file"))),
              Param("path", "图片文件", "file", "", when=("source", ("file",))))

    def run(self, ctx: Context, inputs: dict) -> Output:
        if self.p["source"] == "file":
            image = imread(self.p["path"]) if self.p["path"] else None
            if image is None:
                raise NodeError("无法读取指定的图片文件")
            ctx.result.frame = replace(ctx.result.frame, image=image, source=Path(self.p["path"]).name)
        else:
            image = ctx.result.frame.image
        return Output({"image": image}, f"{image.shape[1]}×{image.shape[0]}")


# —— 预处理 ——
@register
class Gray(Node):
    type, title, group, icon = "gray", "灰度转换", "预处理", "image"
    help = "把彩色图像转换为单通道灰度图。"
    inputs, outputs = IMAGE_IN, IMAGE_OUT
    params = (Param("channel", "通道", "choice", "gray", options=(
        ("亮度", "gray"), ("红", "r"), ("绿", "g"), ("蓝", "b"), ("饱和度", "s"))),)

    def run(self, ctx: Context, inputs: dict) -> Output:
        image, ch = inputs["image"], self.p["channel"]
        if image.ndim == 2:
            return Output({"image": image}, "已是灰度图")
        if ch == "gray":
            out = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif ch == "s":
            out = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[..., 1]
        else:
            out = image[..., "bgr".index(ch)]
        return Output({"image": np.ascontiguousarray(out)}, f"平均灰度 {out.mean():.0f}")


@register
class Gaussian(Node):
    type, title, group, icon = "gaussian", "高斯滤波", "预处理", "image"
    help = "平滑图像、抑制噪声。核越大越模糊。"
    inputs, outputs = IMAGE_IN, IMAGE_OUT
    params = (Param("ksize", "核大小", "int", 5, 1, 51, 2, tip="自动取奇数"),
              Param("sigma", "标准差", "float", 0.0, 0, 20, 0.1, tip="0 表示按核大小自动计算"))

    def run(self, ctx: Context, inputs: dict) -> Output:
        k = ops.odd(self.p["ksize"])
        return Output({"image": ops.gaussian(inputs["image"], k, self.p["sigma"])}, f"核 {k}×{k}")


@register
class Enhance(Node):
    type, title, group, icon = "enhance", "图像增强", "预处理", "wand"
    help = "改善光照不均、对比度不足或轮廓模糊的图像。"
    inputs, outputs = IMAGE_IN, IMAGE_OUT
    params = (
        Param("method", "方法", "choice", "clahe", options=(("局部对比度（CLAHE）", "clahe"), ("直方图均衡", "equalize"),
                                                         ("伽马", "gamma"), ("亮度与对比度", "linear"), ("锐化", "sharpen"))),
        Param("clip", "对比度上限", "float", 2.0, 0.5, 10, 0.1, when=("method", ("clahe",))),
        Param("gamma", "伽马值", "float", 1.0, 0.1, 5, 0.05, tip="大于 1 提亮暗部", when=("method", ("gamma",))),
        Param("alpha", "对比度", "float", 1.0, 0.1, 4, 0.05, when=("method", ("linear",))),
        Param("beta", "亮度", "int", 0, -128, 128, when=("method", ("linear",))))

    def run(self, ctx: Context, inputs: dict) -> Output:
        p, image = self.p, inputs["image"]
        if p["method"] == "linear":  # convertScaleAbs 会对负值取绝对值，此处须截断到 0
            table = np.clip(np.arange(256) * p["alpha"] + p["beta"], 0, 255).astype(np.uint8)
            out = cv2.LUT(image, table)
        else:
            out = ops.enhance(image, p["method"], p["clip"], p["gamma"])
        return Output({"image": out}, f"对比度 {image.std():.0f}→{out.std():.0f}")


@register
class Threshold(Node):
    type, title, group, icon = "threshold", "二值化", "预处理", "compare"
    help = "把图像分成前景（白）与背景（黑），可附加形态学处理去除噪点。"
    inputs, outputs = IMAGE_IN, IMAGE_OUT
    params = (
        Param("method", "方法", "choice", "otsu", options=(("自动阈值（Otsu）", "otsu"), ("固定阈值", "fixed"), ("自适应", "adaptive"))),
        Param("value", "阈值", "int", 128, 0, 255, when=("method", ("fixed",))),
        Param("block", "邻域大小", "int", 31, 3, 201, 2, when=("method", ("adaptive",))),
        Param("c", "偏移量", "float", 5.0, -50, 50, 0.5, when=("method", ("adaptive",))),
        Param("invert", "反相（目标比背景暗）", "bool", False),
        Param("morph", "形态学", "choice", "none", options=(("不处理", "none"), ("开运算（去噪点）", "open"), ("闭运算（填小孔）", "close"),
                                                         ("腐蚀", "erode"), ("膨胀", "dilate"))),
        Param("morph_size", "形态学核", "int", 3, 1, 51, 2, when=("morph", ("open", "close", "erode", "dilate"))))

    def run(self, ctx: Context, inputs: dict) -> Output:
        p = self.p
        out = ops.threshold(inputs["image"], p["method"], p["value"], p["invert"], p["block"], p["c"])
        if p["morph"] != "none":
            out = ops.morphology(out, p["morph"], p["morph_size"])
        return Output({"image": out}, f"前景 {cv2.countNonZero(out) / out.size:.1%}")


@register
class Edges(Node):
    type, title, group, icon = "edges", "边缘检测", "预处理", "polygon"
    help = "提取灰度变化明显的边缘。"
    inputs, outputs = IMAGE_IN, IMAGE_OUT
    params = (Param("method", "方法", "choice", "canny", options=(("Canny", "canny"), ("Sobel", "sobel"), ("Laplacian", "laplacian"))),
              Param("low", "低阈值", "int", 50, 0, 500, when=("method", ("canny",))),
              Param("high", "高阈值", "int", 150, 0, 500, when=("method", ("canny",))))

    def run(self, ctx: Context, inputs: dict) -> Output:
        out = ops.edges(inputs["image"], self.p["method"], self.p["low"], self.p["high"])
        return Output({"image": out}, f"边缘像素 {cv2.countNonZero(out)}")


# —— 识别 ——
def _crop(image: np.ndarray, roi) -> tuple[np.ndarray, int, int]:
    if not roi:
        return image, 0, 0
    x, y, w, h = _rect(roi)  # type: ignore[misc]
    view = image[max(0, y):y + h, max(0, x):x + w]
    if view.size == 0:
        raise NodeError("检测区域超出图像范围")
    return view, max(0, x), max(0, y)


@register
class Contours(Node):
    type, title, group, icon = "contours", "轮廓提取", "识别", "polygon"
    help = "在二值图或边缘图上提取轮廓，按面积与圆度筛选。"
    inputs, outputs = IMAGE_IN, (OBJECTS_OUT,)
    params = (Param("min_area", "最小面积", "int", 200, 1, 500000, 50), Param("max_area", "最大面积", "int", 0, 0, 5000000, 1000, tip="0 表示不限"),
              Param("min_round", "最小圆度", "float", 0.0, 0, 1, 0.01, tip="圆形接近 1；0 表示不限"),
              Param("holes", "包含内部孔洞", "bool", False), ROI)

    def run(self, ctx: Context, inputs: dict) -> Output:
        p = self.p
        view, ox, oy = _crop(inputs["image"], p["roi"])
        if len(np.unique(view[::4, ::4])) > 16:
            raise NodeError("输入不是二值图，请先连接“二值化”或“边缘检测”")
        out = []
        for c in ops.contours(view, p["min_area"], p["max_area"], p["holes"]):
            peri = cv2.arcLength(c, True)
            roundness = 4 * math.pi * cv2.contourArea(c) / peri**2 if peri else 0.0
            if roundness < p["min_round"]:
                continue
            x, y, w, h = cv2.boundingRect(c)
            points = cv2.approxPolyDP(c, 0.8, True).reshape(-1, 2).astype(np.float32) + (ox, oy)
            det = Detection((x + ox, y + oy, x + w + ox, y + h + oy), min(1.0, roundness), 0, "轮廓",
                            mask=points if len(points) >= 3 else None)
            det.extra["area"] = float(cv2.contourArea(c))
            out.append(det)
        return Output({"objects": out}, f"{len(out)} 个轮廓")


@register
class TemplateMatch(Node):
    type, title, group, icon = "template", "模板匹配", "识别", "snapshot"
    help = "在图像中查找与模板相同的图案。适用于位置变化但不旋转、不缩放的目标。"
    inputs, outputs = IMAGE_IN, (OBJECTS_OUT,)
    params = (Param("template", "模板图片", "template", "", tip="从预览图框选或选择图片文件"),
              Param("score", "最低相似度", "float", 0.8, 0.1, 1, 0.01), Param("max_count", "最多数量", "int", 10, 1, 200), ROI)

    def __init__(self, params: dict | None = None):
        super().__init__(params)
        self._template: np.ndarray | None = None

    def run(self, ctx: Context, inputs: dict) -> Output:
        if self._template is None:
            if not self.p["template"]:
                raise NodeError("尚未设置模板图片")
            self._template = imread(self.p["template"])
            if self._template is None:
                raise NodeError("无法读取模板图片")
        view, ox, oy = _crop(inputs["image"], self.p["roi"])
        th, tw = self._template.shape[:2]
        if th > view.shape[0] or tw > view.shape[1]:
            raise NodeError("模板比检测区域还大")
        found = ops.match_template(view, self._template, self.p["score"], self.p["max_count"])
        out = [Detection((m.box[0] + ox, m.box[1] + oy, m.box[0] + ox + tw, m.box[1] + oy + th), m.score, 0, "匹配") for m in found]
        best = f"，最高 {out[0].score:.2f}" if out else ""
        return Output({"objects": out}, f"{len(out)} 处{best}")


@register
class Color(Node):
    type, title, group, icon = "color", "颜色识别", "识别", "theme"
    help = "按 HSV 颜色范围分割目标，可从预览图取色。"
    inputs = IMAGE_IN
    outputs = (OBJECTS_OUT, Port("image", "掩膜", ("image",)))
    params = (Param("name", "颜色名称", "text", "目标颜色"), Param("hsv", "颜色范围", "hsv", [[95, 120, 100], [115, 255, 255]]),
              Param("min_area", "最小面积", "int", 500, 1, 500000, 50), ROI)

    def run(self, ctx: Context, inputs: dict) -> Output:
        if inputs["image"].ndim == 2:
            raise NodeError("输入是灰度图，颜色识别需要彩色图像")
        low, high = self.p["hsv"]
        cls = ops.ColorClass(self.p["name"] or "颜色", tuple(low), tuple(high))
        out = ops.detect_color_blobs(inputs["image"], [cls], self.p["min_area"], 0, _rect(self.p["roi"]))
        return Output({"objects": out, "image": ops.color_mask(inputs["image"], cls)}, f"{len(out)} 个目标")


@register
class Detect(Node):
    type, title, group, icon = "detect", "AI目标检测", "识别", "detect"
    help = "使用 YOLO 模型检测目标，支持检测、分割与姿态模型。"
    inputs, outputs = IMAGE_IN, (OBJECTS_OUT,)
    params = (Param("model", "模型", "model", ""), Param("conf", "置信度", "float", 0.35, 0.01, 1, 0.01),
              Param("iou", "IoU 阈值", "float", 0.5, 0.05, 1, 0.01), Param("labels", "只保留类别", "text", "", tip="多个类别用逗号分隔，留空保留全部"), ROI)

    def run(self, ctx: Context, inputs: dict) -> Output:
        if not self.p["model"]:
            raise NodeError("尚未选择模型")
        detector = ctx.services.detector(self.p["model"])
        found = detector.predict(to_bgr(inputs["image"]), DetectParams(self.p["conf"], self.p["iou"], None, _rect(self.p["roi"])))
        keep = {s.strip() for s in re.split(r"[,，、]", self.p["labels"]) if s.strip()}
        if keep:
            found = [d for d in found if d.label in keep]
        ctx.result.inference_ms += detector.last_ms
        ctx.result.device = detector.device
        return Output({"objects": found}, f"{len(found)} 个目标")


@register
class Ocr(Node):
    type, title, group, icon = "ocr", "OCR识别", "识别", "ocr"
    help = "识别文字、条形码与二维码。"
    inputs, outputs = IMAGE_IN, (Port("texts", "文字", ("texts",)),)
    params = (Param("text", "识别文字", "bool", True), Param("code", "识别条码与二维码", "bool", True),
              Param("score", "最低置信度", "float", 0.5, 0, 1, 0.01), Param("regex", "正则过滤", "text", ""), ROI)

    def run(self, ctx: Context, inputs: dict) -> Output:
        p = self.p
        try:
            re.compile(p["regex"])
        except re.error as exc:
            raise NodeError(f"正则表达式有误：{exc}") from exc
        params = OcrParams(_rect(p["roi"]), p["text"], p["code"], p["score"], p["regex"], [])
        texts, _ = run_ocr(ctx.services.ocr, to_bgr(inputs["image"]), params)
        return Output({"texts": texts}, " | ".join(t.text for t in texts)[:40] or "没有识别到内容")


@register
class Measure(Node):
    type, title, group, icon = "measure", "尺寸测量", "识别", "measure"
    help = "自动测量最大目标的长、宽、面积、周长与孔径，或用卡尺测量两条边缘的距离。标定有效时输出毫米，否则输出像素。"
    inputs, outputs = IMAGE_IN, (Port("values", "测量值", ("values",)),)
    params = (
        Param("mode", "方式", "choice", "auto", options=(("自动测量轮廓", "auto"), ("卡尺", "caliper"))),
        Param("method", "分割方法", "choice", "otsu", options=(("自动阈值", "otsu"), ("固定阈值", "fixed")), when=("mode", ("auto",))),
        Param("value", "阈值", "int", 128, 0, 255, when=("method", ("fixed",))),
        Param("invert", "目标比背景暗", "bool", False, when=("mode", ("auto",))),
        Param("min_area", "最小面积", "int", 1000, 10, 1000000, 100, when=("mode", ("auto",))),
        Param("name", "测量名称", "text", "距离", when=("mode", ("caliper",))),
        Param("line", "测量线", "line", None, when=("mode", ("caliper",))),
        Param("width", "卡尺宽度", "int", 9, 1, 101, 2, when=("mode", ("caliper",))))

    def run(self, ctx: Context, inputs: dict) -> Output:
        p, image = self.p, inputs["image"]
        ruler = Ruler(ctx.services.calibration, image.shape)
        if p["mode"] == "caliper":
            if not p["line"]:
                raise NodeError("尚未设置测量线")
            edge = caliper(ops.to_gray(image), *[tuple(q) for q in p["line"]], int(p["width"]))
            if edge is None:
                raise NodeError("测量线上没有找到两条清晰边缘")
            values = [ruler.distance(*edge, p["name"] or "距离")]
        else:
            mask = product_mask(image, p["method"], p["value"], p["invert"], p["min_area"])
            if mask is None:
                raise NodeError("画面中没有找到足够大的目标")
            values = measure_object(mask, ruler)
        return Output({"values": values}, "，".join(f"{m.name} {m.text}" for m in values[:2]))


# —— 逻辑与输出 ——
@register
class Condition(Node):
    type, title, group, icon = "condition", "条件判断", "逻辑", "compare"
    help = "根据数量、测量值、文字或置信度给出 OK/NG。数据缺失时给出 UNKNOWN。"
    inputs = (Port("data", "数据", ("objects", "values", "texts")),)
    outputs = (Port("verdict", "判定", ("verdict",)),)
    params = (
        Param("title", "检查名称", "text", "检查"),
        Param("kind", "判断依据", "choice", "count", options=(("数量", "count"), ("测量值", "value"), ("文字内容", "text"), ("最高置信度", "score"))),
        Param("label", "只统计类别", "text", "", when=("kind", ("count", "score"))),
        Param("item", "测量项名称", "text", "长度", when=("kind", ("value",))),
        Param("low", "下限", "float", 1.0, -1e6, 1e6, 0.1, when=("kind", ("count", "value", "score"))),
        Param("high", "上限", "float", 1.0, -1e6, 1e6, 0.1, when=("kind", ("count", "value", "score"))),
        Param("unit", "单位", "choice", "px", options=(("像素", "px"), ("毫米", "mm")), when=("kind", ("value",)),
              tip="与实际测量单位不符时判为 UNKNOWN，避免用像素值比较毫米公差"),
        Param("match", "匹配方式", "choice", "equal", options=(("完全一致", "equal"), ("包含", "contain"), ("正则", "regex")), when=("kind", ("text",))),
        Param("expected", "预期内容", "text", "", when=("kind", ("text",))),
        Param("invert", "满足条件时判为 NG", "bool", False))

    def run(self, ctx: Context, inputs: dict) -> Output:
        verdict, detail = self._judge(inputs["data"])
        if self.p["invert"] and verdict is not Verdict.UNKNOWN:
            verdict = Verdict.NG if verdict is Verdict.OK else Verdict.OK
        ctx.result.checks.append(CheckItem(self.p["title"] or "检查", verdict, detail))
        return Output({"verdict": verdict}, f"{verdict.value}　{detail}")

    def _range(self, value: float, text: str) -> tuple[Verdict, str]:
        low, high = self.p["low"], self.p["high"]
        ok = low - 1e-9 <= value <= high + 1e-9
        return (Verdict.OK if ok else Verdict.NG), f"{text}（{low:g}～{high:g}）"

    def _judge(self, data: list) -> tuple[Verdict, str]:
        p, kind = self.p, self.p["kind"]
        if kind in ("count", "score"):
            items = [d for d in data if not p["label"] or getattr(d, "label", "") == p["label"]]
            if kind == "count":
                return self._range(len(items), f"数量 {len(items)}")
            scores = [d.score for d in items if hasattr(d, "score")]
            return self._range(max(scores), f"置信度 {max(scores):.2f}") if scores else (Verdict.UNKNOWN, "没有目标")
        if kind == "value":
            if any(not isinstance(m, Measurement) for m in data):
                raise NodeError("“测量值”判断需要连接“尺寸测量”节点")
            m = next((m for m in data if m.name == p["item"]), None)
            if m is None:
                return Verdict.UNKNOWN, f"没有测到“{p['item']}”"
            if m.unit.rstrip("²") != p["unit"] and m.unit != "°":
                return Verdict.UNKNOWN, f"测量单位为 {m.unit}，与条件单位 {p['unit']} 不一致"
            m.lower, m.upper = p["low"], p["high"]
            return self._range(m.value, m.text)
        if any(not isinstance(t, TextItem) for t in data):
            raise NodeError("“文字内容”判断需要连接“OCR识别”节点")
        if not data:
            return Verdict.UNKNOWN, "没有识别到内容"
        want = p["expected"]
        if not want:
            raise NodeError("尚未填写预期内容")
        test: Callable[[str], bool] = {"equal": lambda s: s.strip() == want, "contain": lambda s: want in s,
                                       "regex": lambda s: re.search(want, s) is not None}[p["match"]]
        try:
            hit = next((t.text for t in data if test(t.text)), None)
        except re.error as exc:
            raise NodeError(f"正则表达式有误：{exc}") from exc
        return (Verdict.OK, hit) if hit is not None else (Verdict.NG, f"未找到“{want}”")


@register
class ResultOut(Node):
    type, title, group, icon = "result", "结果输出", "输出", "inspect"
    help = "汇总判定并在画面上显示目标、测量值与文字。任一判定为 NG 则总结果为 NG。"
    inputs = (Port("verdict", "判定", ("verdict",), False, True), Port("data", "显示数据", ("objects", "values", "texts"), False, True))
    outputs = (Port("verdict", "总判定", ("verdict",)),)
    rank = 1

    def run(self, ctx: Context, inputs: dict) -> Output:
        r = ctx.result
        for item in [x for group in inputs.get("data") or [] for x in group]:
            target = r.detections if isinstance(item, Detection) else r.measurements if isinstance(item, Measurement) else r.texts
            if not any(item is x for x in target):
                target.append(item)  # type: ignore[arg-type]
        verdicts = inputs.get("verdict") or []
        if verdicts:
            r.verdict = merge_verdicts(verdicts)
        if ctx.failed and r.verdict is not Verdict.NG:  # 有环节没有完成，不能给出合格
            r.verdict = Verdict.UNKNOWN
        shown = f"显示 {len(r.detections) + len(r.measurements) + len(r.texts)} 项"
        return Output({"verdict": r.verdict or Verdict.UNKNOWN}, f"{r.verdict.value}　{shown}" if r.verdict else shown)


WHEN = Param("when", "执行条件", "choice", "always", options=(("总是", "always"), ("仅 NG 与 UNKNOWN", "bad"), ("仅 OK", "ok")),
             tip="需要连接“判定”输入才能按结果区分")
INTERVAL = Param("interval", "最小间隔", "float", 1.0, 0, 3600, 0.1, tip="单位为秒，只对连续视频生效；单张图片每张都执行")


def _wanted(when: str, verdict: Verdict | None) -> bool:
    if when == "always":
        return True
    if verdict is None:
        raise NodeError("按结果执行时，需要连接“判定”输入")
    return (verdict is Verdict.OK) == (when == "ok")


@register
class SaveImage(Node):
    type, title, group, icon = "save", "图片保存", "输出", "save"
    help = "把图像保存到文件夹，可选择保存带标注的结果图。"
    inputs = (Port("image", "图像", ("image",)), Port("verdict", "判定", ("verdict",), False))
    params = (Param("folder", "保存位置", "folder", "", tip="留空保存到工作目录的 captures/flow"),
              Param("annotated", "保存带标注的结果图", "bool", False), WHEN, INTERVAL)
    rank = 2

    def run(self, ctx: Context, inputs: dict) -> Output:
        from ..core import paths

        if not _wanted(self.p["when"], inputs.get("verdict")):
            return Output(text="条件不满足，未保存")
        if not ctx.commit:
            return Output(text="调试预览，未保存")
        if not self.due(ctx):
            return Output(text="未到间隔时间")
        folder = Path(self.p["folder"]) if self.p["folder"] else paths.captures_dir() / "flow"
        stamp = f"{ctx.services.now():%Y%m%d_%H%M%S_%f}"
        verdict = inputs.get("verdict")
        path = folder / f"{stamp}{'_' + verdict.value if verdict else ''}.png"
        image = ctx.services.render(ctx.result) if self.p["annotated"] else inputs["image"]
        try:
            imwrite(path, image)
        except OSError as exc:
            raise NodeError(f"保存失败：{exc}") from exc
        return Output(text=f"已保存 {path.name}")


@register
class DatabaseRecord(Node):
    type, title, group, icon = "database", "数据库记录", "输出", "stats"
    help = "把判定、测量值与识别内容写入检测记录，供统计与导出使用。"
    inputs = (Port("verdict", "判定", ("verdict",)),)
    params = (WHEN, INTERVAL)
    rank = 2

    def run(self, ctx: Context, inputs: dict) -> Output:
        if not _wanted(self.p["when"], inputs["verdict"]):
            return Output(text="条件不满足，未记录")
        if not ctx.commit:
            return Output(text="调试预览，未记录")
        if ctx.services.record is None:
            raise NodeError("数据库不可用")
        if not self.due(ctx):
            return Output(text="未到间隔时间")
        ctx.result.total_ms = (time.perf_counter() - ctx.started) * 1000
        record_id = ctx.services.record(ctx.result, inputs["verdict"])
        return Output(text=f"已写入 #{record_id}")


@register
class PlcOut(Node):
    type, title, group, icon = "plc", "PLC通信", "输出", "plc"
    help = "把判定结果写入 PLC（默认使用虚拟 PLC）。连接真实设备时，须先在“PLC 通信”页启用写入。"
    inputs = (Port("verdict", "判定", ("verdict",)),)
    params = (WHEN, INTERVAL)
    rank = 2

    def run(self, ctx: Context, inputs: dict) -> Output:
        plc = ctx.services.plc
        if plc is None or plc.config.mode == "off":
            raise NodeError("PLC 通信未启用，请在“PLC 通信”页启动")
        if not _wanted(self.p["when"], inputs["verdict"]):
            return Output(text="条件不满足，未发送")
        if not ctx.commit:
            return Output(text="调试预览，未发送")
        if not plc.can_write:
            plc.submit(inputs["verdict"])  # 由服务统一记录拦截次数
            return Output(text="真实设备写入未启用，未发送")
        if not self.due(ctx):
            return Output(text="未到间隔时间")
        plc.submit(inputs["verdict"])
        return Output(text=f"已提交 {inputs['verdict'].value}（{plc.link.value}）")

