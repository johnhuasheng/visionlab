"""流程引擎：每种节点都在已知内容的图像上验证真实输出。"""

import copy

import cv2
import numpy as np
import pytest

from visionlab.ai.ocr import OcrService
from visionlab.comm.service import Link, PlcConfig, PlcService
from visionlab.core import paths
from visionlab.core.imgio import imread, imwrite, list_images
from visionlab.core.types import Frame, FrameResult, Verdict
from visionlab.demos import synthetic as syn
from visionlab.demos.projects import build_demo
from visionlab.flow.engine import FlowEngine, FlowError, Services, link_problem, load_flow, save_flow, signature, validate
from visionlab.flow.nodes import REGISTRY, TYPE_NAMES
from visionlab.flow.samples import SAMPLES, _graph, part_size
from visionlab.pipeline.runner import Runner

REQUIRED = {"图像采集", "灰度转换", "高斯滤波", "图像增强", "二值化", "边缘检测", "轮廓提取", "模板匹配", "颜色识别", "AI目标检测", "OCR识别",
            "尺寸测量", "条件判断", "结果输出", "图片保存", "数据库记录", "PLC通信"}


@pytest.fixture(scope="module")
def services():
    s = Services(OcrService("rapid"))
    yield s
    s.ocr.close()


@pytest.fixture
def scene():
    """灰底上：2 个蓝色方块（60×60）与 1 个绿色圆（半径 40）。"""
    image = np.full((400, 600, 3), 40, np.uint8)
    cv2.rectangle(image, (50, 50), (109, 109), (220, 90, 20), -1)
    cv2.rectangle(image, (300, 200), (359, 259), (220, 90, 20), -1)
    cv2.circle(image, (480, 100), 40, (60, 200, 60), -1)
    return image


def run(graph, image, services, **kw):
    engine = FlowEngine(graph, services)
    result = FrameResult(Frame(image, source="test"))
    engine.run_frame(result, **kw)
    return engine, result


def test_all_required_nodes_exist():
    assert {c.title for c in REGISTRY.values()} == REQUIRED
    for c in REGISTRY.values():
        assert c.help and all(t in TYPE_NAMES for p in (*c.inputs, *c.outputs) for t in p.types)


def test_preprocess_chain(scene, services):
    g = _graph([("a", "capture", 0, 0, {}), ("b", "gray", 1, 0, {}), ("c", "gaussian", 2, 0, {"ksize": 7}), ("e", "enhance", 3, 0, {"method": "linear", "alpha": 1.0, "beta": -100}),
                ("t", "threshold", 4, 0, {"method": "otsu"}), ("d", "edges", 4, 1, {}), ("k", "contours", 5, 0, {"min_area": 1000}),
                ("r", "contours", 5, 1, {"min_area": 1000, "min_round": 0.85})],
               ["a.image>b.image", "b.image>c.image", "c.image>e.image", "c.image>t.image", "c.image>d.image", "t.image>k.image", "t.image>r.image"])
    e, _ = run(g, scene, services)
    assert all(s.state == "ok" for s in e.status.values()), e.status
    out = lambda i: e.outputs[i].data  # noqa: E731
    assert out("b")["image"].ndim == 2
    assert out("c")["image"].std() < out("b")["image"].std()
    assert out("e")["image"][0, 0] == 0  # 40-100 须截断为 0，而不是取绝对值
    assert set(np.unique(out("t")["image"])) == {0, 255}
    assert len(out("k")["objects"]) == 3
    round_ = out("r")["objects"]
    assert len(round_) == 1 and round_[0].center == pytest.approx((480, 100), abs=1.5)
    ys, xs = np.nonzero(out("d")["image"][:, 420:540])  # 圆的边缘应全部落在半径 40 附近
    radius = np.hypot(xs + 420 - 480, ys - 100)
    assert len(xs) > 200 and np.all(np.abs(radius - 40) < 4)


def test_color_and_template(scene, services, tmp_path):
    tpl = tmp_path / "模板.png"
    imwrite(tpl, scene[40:120, 40:120])
    g = _graph([("a", "capture", 0, 0, {}), ("c", "color", 1, 0, {}), ("roi", "color", 1, 1, {"roi": [0, 0, 200, 200]}),
                ("t", "template", 1, 2, {"template": str(tpl), "score": 0.95})],
               ["a.image>c.image", "a.image>roi.image", "a.image>t.image"])
    e, _ = run(g, scene, services)
    assert len(e.outputs["c"].data["objects"]) == 2
    assert len(e.outputs["roi"].data["objects"]) == 1
    found = e.outputs["t"].data["objects"]
    assert sorted((d.box[0], d.box[1]) for d in found) == [(40, 40), (290, 190)]


def test_ai_and_ocr_nodes(services):
    model = str(paths.bundled_models_dir() / "pretrained" / "yolo11n.pt")
    from ultralytics.utils import ASSETS

    g = _graph([("a", "capture", 0, 0, {}), ("d", "detect", 1, 0, {"model": model, "labels": "人"}),
                ("n", "condition", 2, 0, {"kind": "count", "low": 4, "high": 5}), ("r", "result", 3, 0, {})],
               ["a.image>d.image", "d.objects>n.data", "n.verdict>r.verdict", "d.objects>r.data"])
    _, r = run(g, imread(ASSETS / "bus.jpg"), services)
    assert r.verdict is Verdict.OK and {d.label for d in r.detections} == {"人"} and r.inference_ms > 0

    label = imread(list_images(syn.ensure_demo_data() / "label")[0])
    g = SAMPLES["标签内容核对"]()
    e, r = run(g, label, services, commit=False)
    assert r.verdict is Verdict.OK, e.status
    assert any(t.kind != "text" for t in r.texts)  # 条码也被识别


def test_part_flow_end_to_end(services, tmp_path):
    """示例零件：毫米公差、写库、存图、PLC 全链路。"""
    from tests.test_comm import free_port, wait

    project = build_demo("parts")
    from visionlab.vision.calibration import Calibration

    saved = []
    svc = Services(services.ocr, Calibration.from_dict(project.calibration), record=lambda r, v: saved.append((v, r)) or len(saved),
                   plc=PlcService())
    assert svc.plc.start(PlcConfig(mode="virtual", virtual_port=free_port(), pulse_ms=5)) == ""
    assert wait(lambda: svc.plc.link is Link.ONLINE)
    g = part_size()
    next(n for n in g["nodes"] if n["id"] == "save")["params"]["folder"] = str(tmp_path / "存图")
    good = imread(project.schemes[0]["defect"]["template"])
    e, r = run(g, good, svc)
    assert r.verdict is Verdict.OK, (e.status, r.checks)
    assert {m.unit for m in r.measurements} == {"mm", "mm²"}
    small = cv2.resize(good, None, fx=0.97, fy=0.97)
    small = cv2.copyMakeBorder(small, 0, good.shape[0] - small.shape[0], 0, good.shape[1] - small.shape[1], cv2.BORDER_REPLICATE)
    e, r = run(g, small, svc)
    assert r.verdict is Verdict.NG
    assert [v for v, _ in saved] == [Verdict.OK, Verdict.NG]
    assert len(list_images(tmp_path / "存图")) == 1  # 只保存 NG
    assert wait(lambda: svc.plc.sent == 2)
    assert svc.plc.virtual.value("ok_count") == 1 and svc.plc.virtual.value("ng_count") == 1
    svc.plc.stop()


def test_unit_mismatch_is_unknown(services):
    """未标定时不得用像素值去满足毫米公差。"""
    image = np.zeros((300, 400, 3), np.uint8)
    cv2.rectangle(image, (60, 60), (299, 219), (255, 255, 255), -1)
    _, r = run(part_size(), image, services, commit=False)
    assert "PLC" in r.messages[0]  # 通信未启用只提示
    assert all(m.unit in ("px", "px²") for m in r.measurements)
    assert r.verdict is Verdict.UNKNOWN


def test_error_is_reported_and_never_ok(scene, services):
    g = _graph([("a", "capture", 0, 0, {}), ("c", "color", 1, 0, {}), ("n", "condition", 2, 0, {"kind": "count", "low": 2, "high": 2}),
                ("d", "detect", 1, 1, {"model": ""}), ("n2", "condition", 2, 1, {}), ("r", "result", 3, 0, {})],
               ["a.image>c.image", "c.objects>n.data", "n.verdict>r.verdict", "a.image>d.image", "d.objects>n2.data"])
    e, r = run(g, scene, services)
    assert e.status["d"].state == "error" and "模型" in e.status["d"].text
    assert e.status["n2"].state == "skipped"
    assert e.status["r"].text.startswith("UNKNOWN")
    assert r.verdict is Verdict.UNKNOWN and any("AI目标检测" in m for m in r.messages)


def test_step_by_step(scene, services):
    e = FlowEngine(SAMPLES["颜色目标计数"](), services)
    e.begin(FrameResult(Frame(scene)))
    seen = []
    while not e.finished:
        assert e.next_node not in e.outputs
        seen.append(e.step())
    assert seen == ["cap", "col", "num", "res"] and e.result.verdict is Verdict.OK
    assert all(s.ms > 0 for s in e.status.values())
    image, extra = e.preview("col")
    assert image is not None and len(extra["objects"]) == 2


def test_link_rules():
    g = _graph([("a", "capture", 0, 0, {}), ("b", "gray", 1, 0, {}), ("c", "gaussian", 2, 0, {}), ("d", "condition", 3, 0, {})],
               ["a.image>b.image", "b.image>c.image"])
    assert link_problem(g, {"from": "c", "out": "image", "to": "b", "in": "image"}) == "不能形成回路"
    assert "需要" in link_problem(g, {"from": "c", "out": "image", "to": "d", "in": "data"})
    assert "缺少输入" in validate(g)["d"]
    bad = copy.deepcopy(g)
    bad["links"].append({"from": "c", "out": "image", "to": "b", "in": "image"})
    with pytest.raises(FlowError):
        FlowEngine(bad, None)


def test_save_and_load(tmp_path):
    g = part_size()
    save_flow(tmp_path / "流程.json", g)
    assert load_flow(tmp_path / "流程.json") == g
    (tmp_path / "x.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FlowError):
        load_flow(tmp_path / "x.json")
    moved = copy.deepcopy(g)
    moved["nodes"][0]["x"] += 50
    assert signature(moved) == signature(g)


def test_interval_limits_live_output(scene, services):
    n = []
    svc = Services(services.ocr, record=lambda r, v: n.append(v) or 1)
    g = _graph([("a", "capture", 0, 0, {}), ("c", "color", 1, 0, {}), ("n", "condition", 2, 0, {}), ("db", "database", 3, 0, {"interval": 1.0})],
               ["a.image>c.image", "c.objects>n.data", "n.verdict>db.verdict"])
    e = FlowEngine(g, svc)
    for i in range(20):
        e.run_frame(FrameResult(Frame(scene, captured_at=100 + i * 0.1)), live=True)
    assert len(n) == 2
    e.run_frame(FrameResult(Frame(scene, captured_at=500)), commit=False)
    assert len(n) == 2


def test_runner_flow_mode(scene):
    r = Runner()
    r.configure({"mode": "flow", "flow": SAMPLES["颜色目标计数"]()})
    out = r.process(Frame(scene))
    assert out.verdict is Verdict.OK and out.processed is not None and len(out.detections) == 2
    r.configure({"mode": "flow"})
    assert "流程为空" in r.process(Frame(scene)).messages[0]
    r.close()
