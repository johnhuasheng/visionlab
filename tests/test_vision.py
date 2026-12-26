"""传统视觉、标定、测量、缺陷检测。以合成数据的真实值为基准。"""

import json
import math

import cv2
import numpy as np
import pytest

from visionlab.core.imgio import imread, imwrite, list_images
from visionlab.core.types import Verdict, merge_verdicts
from visionlab.demos import synthetic as syn
from visionlab.vision import calibration as cal
from visionlab.vision import ops
from visionlab.vision.defects import DefectInspector, find_line_defects
from visionlab.vision.measure import Ruler, caliper, measure_object, product_mask, run_items


def test_chinese_path(tmp_path):
    image = np.random.default_rng(0).integers(0, 255, (20, 30, 3), np.uint8)
    path = tmp_path / "中文 目录" / "图片.png"
    imwrite(path, image)
    assert np.array_equal(imread(path), image)
    assert list_images(path.parent) == [path]
    assert imread(tmp_path / "不存在.png") is None


def test_merge_verdicts():
    ok, ng, unk = Verdict.OK, Verdict.NG, Verdict.UNKNOWN
    assert merge_verdicts([]) is unk
    assert merge_verdicts([ok, unk]) is unk
    assert merge_verdicts([ok, unk, ng]) is ng
    assert merge_verdicts([ok]) is ok


def test_ciede2000_reference_pairs():
    # Sharma 等人发布的 CIEDE2000 标准验证数据
    pairs = [((50, 2.6772, -79.7751), (50, 0, -82.7485), 2.0425), ((50, 2.5, 0), (73, 25, -18), 27.1492),
             ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644),
             ((2.0776, 0.0795, -1.135), (0.9033, -0.0636, -0.5514), 0.9082)]
    for a, b, expected in pairs:
        assert ops.delta_e(a, b) == pytest.approx(expected, abs=1e-4)


def test_template_match_position():
    rng = np.random.default_rng(1)
    image = rng.integers(0, 255, (200, 300), np.uint8)
    hits = ops.match_template(image, image[50:90, 120:180], 0.9)
    assert len(hits) == 1 and hits[0].box == (120, 50, 60, 40)
    with pytest.raises(ValueError):
        ops.match_template(image, np.full((20, 20), 9, np.uint8))


# —— 标定 ——
def test_lens_calibration_recovers_truth():
    views, k, dist = syn.checkerboard_views()
    calib, errors = cal.calibrate_lens(views, 9, 6, 25.0)
    got = np.array(calib.camera_matrix)
    assert calib.rms < 0.3
    assert got[0, 0] == pytest.approx(k[0, 0], rel=0.01)
    assert calib.dist_coeffs[0] == pytest.approx(dist[0], abs=0.02)
    assert all(e is not None for e in errors)
    # 平面标定：已知格距 25 mm，对角线长度应还原
    flat = calib.undistort(views[0])
    residual = cal.calibrate_plane(calib, flat, 9, 6, 25.0)
    assert residual < 0.15
    corners = cal.find_corners(flat, 9, 6)
    p = calib.to_mm([corners[0], corners[-1]])
    assert np.linalg.norm(p[1] - p[0]) == pytest.approx(math.hypot(200, 125), abs=0.3)


def test_calibration_rejects_bad_input():
    with pytest.raises(cal.CalibrationError):
        cal.calibrate_lens([np.zeros((100, 100, 3), np.uint8)] * 6, 9, 6, 25)
    with pytest.raises(cal.CalibrationError):
        cal.Calibration().to_mm([(0, 0)])
    with pytest.raises(cal.CalibrationError):
        cal.calibrate_scale(cal.Calibration(), np.zeros((9, 9), np.uint8), (0, 0), (3, 0), 10)


def test_no_mm_without_calibration():
    ruler = Ruler(cal.Calibration(), (100, 200))
    assert ruler.unit == "px" and ruler.distance((0, 0), (30, 40)).text == "50.0 px"
    calib = cal.Calibration()
    cal.calibrate_scale(calib, np.zeros((100, 200), np.uint8), (0, 0), (100, 0), 50)
    assert Ruler(calib, (100, 200)).distance((0, 0), (30, 40)).text == "25.000 mm"
    # 分辨率变化后标定失效，必须退回像素
    assert Ruler(calib, (200, 400)).unit == "px"


def test_calibration_roundtrip():
    calib = cal.Calibration()
    cal.calibrate_four_points(calib, np.zeros((100, 200), np.uint8), [(10, 10), (90, 12), (95, 80), (8, 85)], 40, 30)
    again = cal.Calibration.from_dict(json.loads(json.dumps(calib.to_dict())))
    assert np.allclose(again.to_mm([(90, 12)]), [[40, 0]], atol=1e-3)


# —— 测量 ——
def _scaled(shape) -> cal.Calibration:
    calib = cal.Calibration()
    cal.calibrate_scale(calib, np.zeros(shape[:2], np.uint8), (0, 0), (100, 0), 100 / syn.PLATE_PX_PER_MM)
    return calib


def test_auto_measure_plate():
    image, _ = syn.plate(np.random.default_rng(0))
    items = {m.name: m for m in measure_object(product_mask(image), Ruler(_scaled(image.shape), image.shape))}
    assert items["长度"].value == pytest.approx(120, abs=0.2)
    assert items["宽度"].value == pytest.approx(80, abs=0.2)
    diameters = sorted(m.value for n, m in items.items() if n.startswith("孔"))
    assert len(diameters) == 5
    assert diameters[0] == pytest.approx(10, abs=0.25) and diameters[-1] == pytest.approx(24, abs=0.25)
    area = 120 * 80 - math.pi * (4 * 25 + 144)
    assert items["面积"].value == pytest.approx(area, rel=0.01)
    assert items["周长"].value == pytest.approx(400, rel=0.01)


def test_caliper_subpixel():
    # 在 8 倍分辨率下绘制再缩小，得到真实的亚像素边缘：宽 50.25 px
    big = np.full((800, 1600), 40, np.uint8)
    big[:, 400:802] = 200
    gray = cv2.resize(big, (200, 100), interpolation=cv2.INTER_AREA)
    p1, p2 = caliper(gray, (20, 50), (180, 50))
    assert p2[0] - p1[0] == pytest.approx(50.25, abs=0.1)
    assert caliper(np.full((100, 200), 90, np.uint8), (20, 50), (180, 50)) is None


def test_manual_items():
    ruler = Ruler(None, (100, 100))
    items = [{"name": "角", "type": "angle", "points": [(10, 0), (0, 0), (0, 10)]},
             {"name": "圆", "type": "circle", "points": [(10, 0), (0, 10), (-10, 0)]},
             {"name": "共线", "type": "circle", "points": [(0, 0), (5, 0), (10, 0)]},
             {"name": "区", "type": "polygon", "points": [(0, 0), (10, 0), (10, 10), (0, 10)]}]
    out, failed = run_items(np.zeros((100, 100), np.uint8), items, ruler)
    values = {m.name: m.value for m in out}
    assert values["角"] == pytest.approx(90) and values["圆"] == pytest.approx(20)
    assert values["区面积"] == pytest.approx(100) and values["区周长"] == pytest.approx(40)
    assert len(failed) == 1


# —— 缺陷检测 ——
@pytest.fixture(scope="module")
def inspector(demo):
    size = {"enabled": True, "tolerances": {
        "长度": {"nominal": 120, "minus": 0.5, "plus": 0.5, "unit": "mm"},
        "宽度": {"nominal": 80, "minus": 0.5, "plus": 0.5, "unit": "mm"}}}
    return DefectInspector({"template": str(demo / "parts/golden/合格品模板.png"), "size": size})


EXPECTED = {"ok_1": None, "ok_2": None, "ok_3": None, "scratch": "划痕", "crack": "裂纹", "stain": "污渍", "chip": "缺角",
            "missing_hole": "装配错误", "wrong_color": "颜色异常", "wrong_size": "尺寸异常"}


@pytest.mark.parametrize("name", EXPECTED)
def test_defect_inspection(demo, inspector, name):
    image = imread(demo / "parts/test" / f"{name}.png")
    result = inspector.inspect(image, Ruler(_scaled(image.shape), image.shape))
    kinds = {d.kind for d in result.defects}
    if EXPECTED[name] is None:
        assert result.verdict is Verdict.OK, (kinds, result.checks)
    else:
        assert result.verdict is Verdict.NG
        # 宽度不对时孔位也随之偏移，会附带其他类别，因此只要求包含主要缺陷
        assert EXPECTED[name] in kinds, result.defects
        if name != "wrong_size":
            assert kinds == {EXPECTED[name]}, result.defects


def test_defect_statistics(inspector):
    """多次随机生成，统计漏检与误报，而不是只看一张图。"""
    rng = np.random.default_rng(99)
    wrong = []
    for kind in (None, "划痕", "裂纹", "污渍", "缺角"):
        for _ in range(8):
            image, boxes = syn.plate(rng, kind, (int(rng.integers(-15, 16)), int(rng.integers(-15, 16))))
            result = inspector.inspect(image, Ruler(_scaled(image.shape), image.shape))
            if (result.verdict is Verdict.OK) != (kind is None):
                wrong.append((kind, [d.kind for d in result.defects]))
            if boxes and result.defects:
                bx1, by1, bx2, by2 = boxes[0][1]
                assert any(d.box[0] < bx2 and d.box[2] > bx1 and d.box[1] < by2 and d.box[3] > by1 for d in result.defects)
    assert not wrong


def test_rotated_product_still_ok(inspector, demo):
    image = imread(demo / "parts/test/ok_1.png")
    m = cv2.getRotationMatrix2D((440, 320), 12, 1.0)
    rotated = cv2.warpAffine(image, m, (880, 640), borderValue=(38, 38, 38))
    result = inspector.inspect(rotated, Ruler(_scaled(image.shape), image.shape))
    assert result.verdict is Verdict.OK, (result.checks, result.defects)


def test_unknown_cases(inspector, demo):
    assert inspector.inspect(np.zeros((640, 880, 3), np.uint8)).verdict is Verdict.UNKNOWN
    image = imread(demo / "parts/test/ok_1.png")
    # 公差以毫米给出但没有标定：不得用像素值冒充
    result = inspector.inspect(image)
    assert result.verdict is Verdict.UNKNOWN
    assert all(m.unit in ("px", "px²") for m in result.measurements)
    assert DefectInspector({}).inspect(image).verdict is Verdict.UNKNOWN
    # 启用深度检查但没有模型
    r = DefectInspector({"template": inspector.recipe["template"], "deep": {"enabled": True}}).inspect(image)
    assert r.verdict is Verdict.UNKNOWN


def test_missing_part(demo):
    template = str(demo / "parts/golden/合格品模板.png")
    recipe = {"template": template, "contour": {"enabled": False}, "surface": {"enabled": False},
              "parts": {"items": [{"name": "右下孔", "roi": [645, 425, 70, 70]}]}}
    ins = DefectInspector(recipe)
    assert ins.inspect(imread(demo / "parts/test/ok_1.png")).verdict is Verdict.OK
    result = ins.inspect(imread(demo / "parts/test/missing_hole.png"))
    assert [d.kind for d in result.defects] == ["零件缺失"]


def test_line_defects_without_template():
    image = np.full((200, 200), 150, np.uint8)
    assert find_line_defects(image) == []
    cv2.line(image, (40, 40), (140, 90), 80, 2)
    assert [d.kind for d in find_line_defects(image)] == ["裂纹"]
