"""工业缺陷检测方案。

传统算法以合格品模板为基准：先定位并对齐产品，再做图像差分、轮廓对比、部件匹配、
颜色与尺寸检查。深度学习检查必须使用用户训练的缺陷模型，通用预训练模型会被拒绝。
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..core.imgio import imread, to_bgr, to_gray
from ..core.types import CheckItem, Defect, Measurement, Verdict, merge_verdicts
from . import ops
from .measure import Ruler, apply_tolerance, measure_object, product_mask

DEFAULT_RECIPE: dict[str, Any] = {
    "template": "",
    "segment": {"method": "otsu", "value": 128, "invert": False, "min_area": 5000},
    "quality": {"min_brightness": 15, "max_brightness": 245, "min_sharpness": 8.0},
    "align": {"min_score": 0.6},
    "surface": {"enabled": True, "threshold": 26, "min_area": 40, "edge_margin": 5},
    "contour": {"enabled": True, "min_area": 200},
    "parts": {"enabled": True, "items": [], "min_score": 0.7, "search": 15},
    "color": {"enabled": True, "max_delta_e": 6.0, "ref_lab": None},
    "size": {"enabled": False, "tolerances": {}},
    "deep": {"enabled": False, "conf": 0.35},
}


def merge_recipe(user: dict | None) -> dict:
    out = copy.deepcopy(DEFAULT_RECIPE)
    for key, value in (user or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key].update(copy.deepcopy(value))
        else:
            out[key] = copy.deepcopy(value)
    return out


@dataclass
class InspectionOutput:
    verdict: Verdict
    defects: list[Defect] = field(default_factory=list)
    checks: list[CheckItem] = field(default_factory=list)
    measurements: list[Measurement] = field(default_factory=list)
    processed: np.ndarray | None = None


def check_quality(image: np.ndarray, cfg: dict) -> str:
    """图像质量检查，返回问题描述；合格返回空字符串。"""
    gray = to_gray(image)
    mean = float(gray.mean())
    # 归一化拉普拉斯方差：去除亮度影响，数值越小越模糊
    sharp = float(cv2.Laplacian(cv2.GaussianBlur(gray, (3, 3), 0), cv2.CV_32F).var())
    if mean < cfg["min_brightness"]:
        return f"图像过暗（平均亮度 {mean:.0f}）"
    if mean > cfg["max_brightness"]:
        return f"图像过曝（平均亮度 {mean:.0f}）"
    if sharp < cfg["min_sharpness"]:
        return f"图像模糊（清晰度 {sharp:.1f}，要求不低于 {cfg['min_sharpness']}）"
    return ""


def _euclidean(angle_deg: float, src: tuple[float, float], dst: tuple[float, float]) -> np.ndarray:
    """绕 src 旋转后平移到 dst 的 2×3 矩阵。"""
    m = cv2.getRotationMatrix2D(src, angle_deg, 1.0)
    m[:, 2] += np.array(dst) - np.array(src)
    return m


class DefectInspector:
    def __init__(self, recipe: dict, template: np.ndarray | None = None):
        self.recipe = merge_recipe(recipe)
        self.template_error = ""
        if template is None and self.recipe["template"]:
            template = imread(self.recipe["template"])
            if template is None:
                self.template_error = f"模板图片无法读取：{Path(self.recipe['template']).name}"
        self.template = to_bgr(template) if template is not None else None
        self.template_mask: np.ndarray | None = None
        if self.template is not None:
            self._prepare()

    def _segment(self, image: np.ndarray) -> np.ndarray | None:
        s = self.recipe["segment"]
        return product_mask(image, s["method"], s["value"], s["invert"], s["min_area"])

    def _prepare(self) -> None:
        self.template_mask = self._segment(self.template)  # type: ignore[arg-type]
        if self.template_mask is None:
            self.template_error = "模板图片中没有找到产品，请调整分割参数"
            return
        outline, _ = cv2.findContours(self.template_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        self._outline = max(outline, key=cv2.contourArea)
        self._solid = np.zeros_like(self.template_mask)
        cv2.drawContours(self._solid, [self._outline], -1, 255, -1)
        (_, _), (w, h), _ = cv2.minAreaRect(self._outline)
        self._long, self._short = max(w, h), min(w, h)
        approx = cv2.approxPolyDP(cv2.convexHull(self._outline), 0.02 * cv2.arcLength(self._outline, True), True)
        self._corners = approx.reshape(-1, 2).astype(float)
        if self.recipe["color"]["ref_lab"] is None:
            self.recipe["color"]["ref_lab"] = list(ops.mean_lab(self.template, self._interior(self.template_mask)))

    @staticmethod
    def _interior(mask: np.ndarray, margin: int = 7) -> np.ndarray:
        k = 2 * margin + 1
        padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        return cv2.erode(padded, np.ones((k, k), np.uint8))[1:-1, 1:-1]

    # —— 对齐 ——
    def _align(self, image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, float]:
        """求图像到模板的刚性变换。返回 2×3 矩阵与对齐得分。"""
        th, tw = self.template_mask.shape  # type: ignore[union-attr]
        found, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        rect = cv2.minAreaRect(max(found, key=cv2.contourArea))
        base = cv2.minAreaRect(self._outline)
        scale = min(1.0, 480 / max(th, tw))
        size = (int(tw * scale), int(th * scale))
        ref = cv2.resize(self.template_mask, size, interpolation=cv2.INTER_AREA).astype(np.float32)  # type: ignore[arg-type]

        best, best_score = None, -1.0
        for quarter in (0, 90, 180, 270):
            m = _euclidean(rect[2] - base[2] + quarter, rect[0], base[0])
            warped = cv2.warpAffine(mask, m, (tw, th))
            small = cv2.resize(warped, size, interpolation=cv2.INTER_AREA).astype(np.float32)
            score = float(cv2.matchTemplate(small, ref, cv2.TM_CCOEFF_NORMED)[0, 0])
            # 角度变化小的方案优先，避免对称零件被无谓翻转
            turn = abs((rect[2] - base[2] + quarter + 180) % 360 - 180)
            score -= turn / 180 * 0.01
            if score > best_score:
                best, best_score = m, score
        assert best is not None
        # 用灰度 ECC 精修。ECC 求的是模板→图像的变换，故先取逆
        warp = cv2.invertAffineTransform(best).astype(np.float32)
        warp[:, 2] *= scale
        small_img = cv2.resize(to_gray(image), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        small_ref = cv2.resize(to_gray(self.template), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)  # type: ignore[arg-type]
        try:
            criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5)
            score, warp = cv2.findTransformECC(small_ref, small_img, warp, cv2.MOTION_EUCLIDEAN, criteria, None, 5)
            warp[:, 2] /= scale
            return cv2.invertAffineTransform(warp), float(score)
        except cv2.error:  # 迭代不收敛
            return best, best_score

    # —— 主流程 ——
    def inspect(self, image: np.ndarray, ruler: Ruler | None = None,
                deep_defects: list[Defect] | None = None, deep_error: str = "") -> InspectionOutput:
        """deep_defects 为深度模型给出的缺陷；deep_error 非空表示深度检查无法进行。"""
        image = to_bgr(image)
        r = self.recipe
        checks: list[CheckItem] = []
        defects: list[Defect] = []

        problem = check_quality(image, r["quality"])
        if problem:
            return InspectionOutput(Verdict.UNKNOWN, checks=[CheckItem("图像质量", Verdict.UNKNOWN, problem)])
        checks.append(CheckItem("图像质量", Verdict.OK))

        if r["deep"]["enabled"]:
            if deep_error or deep_defects is None:
                checks.append(CheckItem("深度学习检测", Verdict.UNKNOWN, deep_error or "未加载缺陷检测模型"))
            else:
                defects += deep_defects
                checks.append(CheckItem("深度学习检测", Verdict.NG if deep_defects else Verdict.OK,
                                        f"发现 {len(deep_defects)} 处缺陷" if deep_defects else ""))

        needs_template = any(r[k]["enabled"] for k in ("surface", "contour", "parts", "color"))
        mask = self._segment(image) if needs_template or r["size"]["enabled"] else None
        measurements: list[Measurement] = []
        processed = None
        if needs_template or r["size"]["enabled"]:
            if mask is None:
                checks.append(CheckItem("产品定位", Verdict.UNKNOWN, "画面中没有找到产品"))
                return InspectionOutput(merge_verdicts([c.verdict for c in checks]), defects, checks)
            checks.append(CheckItem("产品定位", Verdict.OK))

        if r["size"]["enabled"]:
            ruler = ruler or Ruler(None, image.shape)
            measurements = apply_tolerance(measure_object(mask, ruler), r["size"]["tolerances"])  # type: ignore[arg-type]
            checks.append(self._size_check(measurements, ruler))

        if needs_template:
            if self.template is None or self.template_mask is None:
                checks.append(CheckItem("模板对比", Verdict.UNKNOWN, self.template_error or "尚未设置合格品模板"))
            else:
                processed = self._compare(image, mask, checks, defects)  # type: ignore[arg-type]
        return InspectionOutput(merge_verdicts([c.verdict for c in checks]), defects, checks, measurements, processed)

    def _size_check(self, items: list[Measurement], ruler: Ruler) -> CheckItem:
        tolerances = self.recipe["size"]["tolerances"]
        if not tolerances:
            return CheckItem("尺寸", Verdict.UNKNOWN, "尚未设置公差")
        by_name = {m.name: m for m in items}
        problems, verdicts = [], []
        for name, tol in tolerances.items():
            item = by_name.get(name)
            if item is None:
                verdicts.append(Verdict.NG)
                problems.append(f"{name}未测到")
            elif item.verdict is None:
                verdicts.append(Verdict.UNKNOWN)
                problems.append(f"{name}公差单位为 {tol.get('unit')}，当前只能输出 {ruler.unit}，请先完成标定")
            else:
                verdicts.append(item.verdict)
                if item.verdict is Verdict.NG:
                    problems.append(f"{name} {item.text} 超差（{item.lower:g}～{item.upper:g}）")
        return CheckItem("尺寸", merge_verdicts(verdicts), "；".join(problems))

    def _compare(self, image: np.ndarray, mask: np.ndarray, checks: list[CheckItem], defects: list[Defect]) -> np.ndarray:
        r = self.recipe
        matrix, score = self._align(image, mask)
        if score < r["align"]["min_score"]:
            checks.append(CheckItem("模板对齐", Verdict.UNKNOWN, f"对齐得分 {score:.2f} 过低，产品型号可能不符"))
            return mask
        checks.append(CheckItem("模板对齐", Verdict.OK, f"得分 {score:.2f}"))
        tpl, tpl_mask = self.template, self.template_mask
        size = (tpl.shape[1], tpl.shape[0])  # type: ignore[union-attr]
        aligned = cv2.warpAffine(image, matrix, size, borderMode=cv2.BORDER_REPLICATE)
        aligned_mask = cv2.threshold(cv2.warpAffine(mask, matrix, size), 127, 255, cv2.THRESH_BINARY)[1]
        inverse = cv2.invertAffineTransform(matrix)

        def to_image(x: float, y: float, w: float, h: float) -> tuple[float, float, float, float]:
            pts = np.array([[(x, y), (x + w, y), (x + w, y + h), (x, y + h)]], np.float64)
            p = cv2.transform(pts, inverse)[0]
            return float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())

        heat = np.zeros(size[::-1], np.uint8)
        if r["contour"]["enabled"]:
            checks.append(self._contour_check(aligned_mask, to_image, defects, heat))
        if r["parts"]["enabled"] and r["parts"]["items"]:
            checks.append(self._parts_check(aligned, to_image, defects))
        if r["surface"]["enabled"]:
            checks.append(self._surface_check(aligned, aligned_mask, to_image, defects, heat))
        if r["color"]["enabled"]:
            inner = self._interior(cv2.bitwise_and(tpl_mask, aligned_mask))  # type: ignore[arg-type]
            de = ops.delta_e(tuple(r["color"]["ref_lab"]), ops.mean_lab(aligned, inner))
            limit = r["color"]["max_delta_e"]
            bad = de > limit
            checks.append(CheckItem("颜色", Verdict.NG if bad else Verdict.OK, f"色差 ΔE {de:.1f}（允许 {limit:g}）"))
            if bad:
                x, y, w, h = cv2.boundingRect(self._outline)
                defects.append(Defect("颜色异常", to_image(x, y, w, h), de, "颜色对比", f"ΔE {de:.1f}"))
        back = cv2.warpAffine(heat, inverse, (image.shape[1], image.shape[0]))
        gray = cv2.cvtColor(to_gray(image), cv2.COLOR_GRAY2BGR)
        gray[back > 60] = (40, 40, 235)
        return gray

    def _contour_check(self, aligned_mask, to_image, defects: list[Defect], heat: np.ndarray) -> CheckItem:
        """对比外形：缺少的材料判为缺角/破损，多出的材料判为装配错误或尺寸异常。"""
        tpl = self.template_mask
        found: list[Defect] = []
        min_area = self.recipe["contour"]["min_area"]
        for extra, diff in ((False, cv2.bitwise_and(tpl, cv2.bitwise_not(aligned_mask))),
                            (True, cv2.bitwise_and(aligned_mask, cv2.bitwise_not(tpl)))):
            diff = ops.morphology(diff, "open", 5)
            for c in ops.components(diff, min_area):
                x, y, w, h = c.box
                cx, cy = c.center
                in_part = self._solid[min(int(cy), self._solid.shape[0] - 1), min(int(cx), self._solid.shape[1] - 1)] > 0
                near_corner = len(self._corners) and \
                    np.min(np.hypot(self._corners[:, 0] - cx, self._corners[:, 1] - cy)) < 0.15 * self._short + 12
                inside_material = not extra and self._interior(self._solid, 3)[int(cy), int(cx)] > 0
                if max(w, h) > 0.6 * self._short and min(w, h) < 0.15 * max(w, h):
                    kind, detail = "尺寸异常", "整条边缘偏移"
                elif extra and in_part:
                    kind, detail = "装配错误", "应有的孔或缺口被填充"
                elif extra:
                    kind, detail = "装配错误", "外形多出材料"
                elif near_corner and not (inside_material and max(w, h) < 0.05 * self._short):
                    kind, detail = "缺角", ""
                else:
                    kind, detail = "破损", ""
                found.append(Defect(kind, to_image(x, y, w, h), float(c.area), "轮廓对比",
                                    (detail + "，" if detail else "") + f"面积 {c.area} px²"))
                heat[y:y + h, x:x + w] |= diff[y:y + h, x:x + w]
        defects += found
        return CheckItem("外形轮廓", Verdict.NG if found else Verdict.OK, "、".join(sorted({d.kind for d in found})))

    def _parts_check(self, aligned: np.ndarray, to_image, defects: list[Defect]) -> CheckItem:
        cfg = self.recipe["parts"]
        gray, tpl_gray = to_gray(aligned), to_gray(self.template)  # type: ignore[arg-type]
        problems, unknown = [], []
        for item in cfg["items"]:
            x, y, w, h = (int(v) for v in item["roi"])
            patch = tpl_gray[y:y + h, x:x + w]
            m = int(cfg["search"])
            x0, y0 = max(0, x - m), max(0, y - m)
            area = gray[y0:y + h + m, x0:x + w + m]
            try:
                hit = ops.match_template(area, patch, -1.0, 1)
            except ValueError as exc:
                unknown.append(f"{item['name']}：{exc}")
                continue
            score = hit[0].score if hit else -1.0
            if score >= float(item.get("min_score") or cfg["min_score"]):
                continue
            rotated = 0.0
            for code in (cv2.ROTATE_180, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
                turned = cv2.rotate(patch, code)
                hits = ops.match_template(area, turned, -1.0, 1)
                rotated = max(rotated, hits[0].score if hits else 0.0)
            wrong = rotated >= cfg["min_score"]
            kind = "装配错误" if wrong else "零件缺失"
            problems.append(f"{item['name']}{'方向错误' if wrong else '缺失'}")
            defects.append(Defect(kind, to_image(x, y, w, h), max(score, 0.0), "模板匹配",
                                  f"{item['name']}，匹配得分 {score:.2f}"))
        if problems:
            return CheckItem("零件装配", Verdict.NG, "；".join(problems + unknown))
        return CheckItem("零件装配", Verdict.UNKNOWN if unknown else Verdict.OK, "；".join(unknown))

    def _surface_check(self, aligned, aligned_mask, to_image, defects: list[Defect], heat: np.ndarray) -> CheckItem:
        """图像差分。先去除整体亮度/颜色偏移，只保留局部异常。"""
        cfg = self.recipe["surface"]
        # 深色裂纹、污渍会在分割时变成产品内部的“孔”，因此先填实外轮廓，否则这些缺陷会被排除在检测区外
        # 裂纹可能一直延伸到产品边缘，先用闭运算封住细小开口
        pad = 16
        sealed = cv2.copyMakeBorder(aligned_mask, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        sealed = ops.morphology(sealed, "close", 15)[pad:-pad, pad:-pad]
        outline, _ = cv2.findContours(sealed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        solid = np.zeros_like(aligned_mask)
        cv2.drawContours(solid, outline, -1, 255, -1)
        region = self._interior(cv2.bitwise_and(self.template_mask, solid), int(cfg["edge_margin"]))
        if cv2.countNonZero(region) == 0:
            return CheckItem("表面", Verdict.UNKNOWN, "有效检测区域为空，请减小边缘余量")
        a = cv2.GaussianBlur(aligned, (3, 3), 0).astype(np.float32)
        b = cv2.GaussianBlur(self.template, (3, 3), 0).astype(np.float32)
        diff = a - b
        inside = region > 0
        for ch in range(3):
            diff[..., ch] -= np.median(diff[..., ch][inside])
        signed = diff.mean(axis=2)
        strength = np.abs(diff).max(axis=2)
        binary = np.where(inside & (strength > cfg["threshold"]), 255, 0).astype(np.uint8)
        binary = ops.morphology(binary, "close", 5)
        found = []
        for contour in ops.contours(binary, 1):
            x, y, w, h = cv2.boundingRect(contour)
            local = np.zeros((h, w), np.uint8)
            cv2.drawContours(local, [contour - (x, y)], -1, 255, -1)
            area = cv2.countNonZero(local)
            if area < cfg["min_area"]:
                continue
            # 细长程度：把区域视为一条带子，长 ≈ 周长/2，宽 ≈ 面积/长
            length = max(cv2.arcLength(contour, True) / 2, 1.0)
            ratio = length * length / area
            brighter = cv2.mean(signed[y:y + h, x:x + w], local)[0] > 0
            peak = float(strength[y:y + h, x:x + w][local > 0].max())
            kind = ("划痕" if brighter else "裂纹") if ratio > 6 else "污渍"
            found.append(Defect(kind, to_image(x - 2, y - 2, w + 4, h + 4), min(1.0, peak / 255), "图像差分",
                                f"面积 {area} px²，灰度差 {peak:.0f}"))
            heat[y:y + h, x:x + w] |= local
        defects += found
        kinds = "、".join(sorted({d.kind for d in found}))
        return CheckItem("表面", Verdict.NG if found else Verdict.OK, f"疑似{kinds}" if found else "")


def find_line_defects(image: np.ndarray, polarity: str = "dark", ksize: int = 15, threshold: int = 25,
                      min_length: float = 30.0) -> list[Defect]:
    """无模板的线状缺陷检测：顶帽/黑帽提取细线，再按长度与细长比筛选。适合纹理均匀的表面。"""
    gray = to_gray(image)
    out: list[Defect] = []
    for mode in (("dark", "bright") if polarity == "both" else (polarity,)):
        hat = ops.morphology(gray, "blackhat" if mode == "dark" else "tophat", ksize)
        binary = cv2.morphologyEx(cv2.threshold(hat, threshold, 255, cv2.THRESH_BINARY)[1], cv2.MORPH_CLOSE,
                                  np.ones((3, 3), np.uint8))
        for contour in ops.contours(binary, 5):
            length = cv2.arcLength(contour, True) / 2
            area = max(cv2.contourArea(contour), 1.0)
            if length >= min_length and length * length / area > 6:
                x, y, w, h = cv2.boundingRect(contour)
                out.append(Defect("裂纹" if mode == "dark" else "划痕", (x, y, x + w, y + h),
                                  min(1.0, float(hat[y:y + h, x:x + w].max()) / 255), "形态学线检测",
                                  f"长度约 {math.ceil(length)} px"))
    return out
