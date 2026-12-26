"""采集、推理、追踪计数、OCR、数据库。"""

import json
import os
import sys
import threading
import time
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from visionlab.ai.detector import Detector, DetectParams, ModelError
from visionlab.ai.tracking import Counter2D, CountLine, CountZone, Track
from visionlab.capture.sources import ImageSource, SourceError, VideoSource, create_source
from visionlab.capture.worker import CaptureWorker, FrameSlot, Recorder, State
from visionlab.core import paths
from visionlab.core.types import CheckItem, Defect, Detection, Frame, Measurement, Verdict
from visionlab.data.database import Database, Query, Record
from visionlab.demos import synthetic as syn
from visionlab.pipeline.runner import Runner

MODEL = paths.bundled_models_dir() / "pretrained" / "yolo11n.pt"
CONVEYOR_COLORS = [{"name": "圆片", "low": [12, 120, 120], "high": [32, 255, 255]},
                   {"name": "方块", "low": [95, 120, 100], "high": [115, 255, 255]},
                   {"name": "六角", "low": [45, 80, 90], "high": [75, 255, 255]}]


# —— 采集 ——
def _collect(source, **kwargs):
    frames, states, done = [], [], threading.Event()

    def on_state(state, _msg):
        states.append(state)
        if state in (State.FINISHED, State.ERROR):
            done.set()

    worker = CaptureWorker(source, frames.append, on_state, **kwargs)
    return worker, frames, states, done


def test_video_every_frame_delivered(demo):
    source = VideoSource(demo / "conveyor.mp4")
    slot = FrameSlot()
    worker, frames, _, done = _collect(source, slot=slot)
    worker.speed = 1000
    got = []

    def consume():
        while not done.is_set() or slot._frame is not None:
            if f := slot.get(0.05):
                got.append(f.index)

    t = threading.Thread(target=consume)
    worker.start()
    t.start()
    assert done.wait(60)
    t.join(5)
    assert worker.stop()
    truth = json.loads((demo / "conveyor.json").read_text(encoding="utf-8"))
    assert got == list(range(truth["frames"]))
    assert slot.dropped == 0
    # 逐帧内容确实在变化，不是静态图
    assert np.abs(frames[100].image.astype(int) - frames[160].image.astype(int)).max() > 50


def test_pause_step_seek(demo):
    worker, frames, _, _ = _collect(VideoSource(demo / "conveyor.mp4"), start_paused=True)
    worker.start()

    def wait(n):
        end = time.time() + 5
        while len(frames) < n and time.time() < end:
            time.sleep(0.01)
        time.sleep(0.1)
        return [f.index for f in frames]

    assert wait(1) == [0]
    worker.step()
    assert wait(2) == [0, 1]
    worker.seek(200)
    assert wait(3) == [0, 1, 200]
    assert worker.stop()


def test_camera_disconnect_and_reconnect():
    class Flaky:
        live, seekable, name, fps = True, False, "测试相机", 30
        opened = 0

        def open(self):
            self.opened += 1
            if self.opened == 2:
                raise SourceError("仍未插回")
            self.left = 5

        def read(self):
            self.left -= 1
            return (np.zeros((4, 4, 3), np.uint8), time.monotonic()) if self.left >= 0 else None

        def close(self):
            pass

        def position(self):
            return 0

    worker, frames, states, _ = _collect(Flaky())
    worker.RECONNECT_S = 0.05
    worker.start()
    end = time.time() + 5
    while len(frames) < 10 and time.time() < end:
        time.sleep(0.01)
    assert worker.stop()
    assert len(frames) >= 10 and State.RECONNECTING in states
    assert states.index(State.RECONNECTING) < len(states) - 1 - states[::-1].index(State.RUNNING)


def test_source_errors(tmp_path):
    for spec in ({"kind": "video", "path": str(tmp_path / "无.mp4")}, {"kind": "folder", "path": str(tmp_path)},
                 {"kind": "camera", "index": 63}, {"kind": "??"}):
        with pytest.raises(SourceError):
            create_source(spec).open()
    (tmp_path / "坏.jpg").write_bytes(b"not an image")
    with pytest.raises(SourceError):
        ImageSource.from_folder(tmp_path).open()


def test_recorder(tmp_path):
    path = tmp_path / "录像.mp4"
    rec = Recorder(path, 20)
    for i in range(30):
        rec.write(np.full((120, 160, 3), i * 8, np.uint8))
        time.sleep(0.002)
    rec.close()
    source = VideoSource(path)
    source.open()
    assert source.count == rec.frames == 30 - rec.dropped
    source.close()


# —— YOLO ——
@pytest.fixture(scope="module")
def bus():
    from ultralytics import ASSETS

    from visionlab.core.imgio import imread

    return imread(ASSETS / "bus.jpg")


def test_yolo_detect_filter_roi(bus):
    det = Detector("cpu")
    info = det.load(MODEL)
    assert info.task == "detect" and info.is_generic
    found = det.predict(bus, DetectParams(conf=0.4))
    labels = Counter(d.label for d in found)
    assert labels["公交车"] == 1 and labels["人"] >= 3
    assert {d.class_id for d in det.predict(bus, DetectParams(classes=[5]))} == {5}
    roi = (0, 380, 400, 560)
    inside = det.predict(bus, DetectParams(roi=roi))
    assert inside and all(d.box[0] >= 0 and d.box[2] <= 401 and d.box[1] >= 379 for d in inside)
    assert len(det.predict(bus, DetectParams(conf=0.9))) < len(found)


@pytest.mark.parametrize(("name", "task"), [("yolo11n-seg", "segment"), ("yolo11n-pose", "pose")])
def test_yolo_task_switch(bus, name, task):
    det = Detector("cpu")
    assert det.load(MODEL.with_name(name + ".pt")).task == task
    found = det.predict(bus, DetectParams())
    if task == "segment":
        assert all(d.mask is not None and len(d.mask) > 3 for d in found)
    else:
        assert all(d.keypoints.shape == (17, 3) for d in found)


def test_model_errors(tmp_path):
    det = Detector("cpu")
    bad = tmp_path / "坏模型.pt"
    bad.write_bytes(b"xxx")
    for path in (tmp_path / "无.pt", bad, tmp_path / "a.txt"):
        with pytest.raises(ModelError):
            det.load(path)
    with pytest.raises(ModelError):
        det.predict(np.zeros((9, 9, 3), np.uint8), DetectParams())


def test_generic_model_rejected_for_defects(demo):
    runner = Runner(Detector("cpu"))
    runner.configure({"mode": "defect", "defect": {
        "model": str(MODEL), "deep": {"enabled": True}, "surface": {"enabled": False}, "contour": {"enabled": False},
        "parts": {"enabled": False}, "color": {"enabled": False}}})
    image = syn.plate(np.random.default_rng(0))[0]
    result = runner.process(Frame(image))
    assert result.verdict is Verdict.UNKNOWN
    assert any("通用预训练模型" in c.detail for c in result.checks)
    runner.close()


# —— 追踪计数 ——
def test_conveyor_count_matches_truth(demo):
    truth = json.loads((demo / "conveyor.json").read_text(encoding="utf-8"))
    runner = Runner(Detector("cpu"))
    runner.configure({"mode": "track", "track": {
        "source": "color", "colors": CONVEYOR_COLORS, "min_fill": 0.95,
        "lines": [{"name": "主线", "p1": [800, 510], "p2": [800, 210]}],
        "zones": [{"name": "检测区", "points": [[500, 210], [700, 210], [700, 510], [500, 510]]}]}})
    source = VideoSource(demo / "conveyor.mp4")
    source.open()
    events, speeds, index = [], [], 0
    while item := source.read():
        result = runner.process(Frame(item[0], index, item[1]))
        events += [e for e in result.events if e["type"] == "line"]
        speeds += [d.extra["speed"] for d in result.detections if "speed" in d.extra]
        index += 1
    source.close()
    runner.close()
    want = truth["items"]
    assert [e["label"] for e in events] == [i["kind"] for i in want]
    assert [e["verdict"] is Verdict.NG for e in events] == [i["bad"] for i in want]
    assert result.counts["lines"]["主线"]["forward"] == len(want)
    assert result.counts["lines"]["主线"]["backward"] == 0
    assert result.counts["zones"]["检测区"]["total"] == len(want)
    assert np.median(speeds) == pytest.approx(syn.CONVEYOR_SPEED * syn.CONVEYOR_FPS, rel=0.03)


def test_bidirectional_and_jitter():
    line = CountLine("线", (100, 200), (100, 0))
    counter = Counter2D([line], [CountZone("区", [(0, 0), (50, 0), (50, 200), (0, 200)])], margin=5)

    def move(track_id, xs, y=100):
        tracks = {track_id: Track(track_id)}
        tracks[track_id].votes["A"] += 1
        for x in xs:
            counter.update([Detection((x - 5, y - 5, x + 5, y + 5), 1, 0, "A", track_id)], tracks, 0.0)

    move(1, [80, 98, 101, 99, 102, 98, 101, 120, 98, 120, 80, 120])  # 抖动后穿过，再往返
    move(2, [150, 60])
    move(3, [80, 120], y=300)  # 从计数线端点之外经过
    s = counter.summary()["lines"]["线"]
    assert (s["forward"], s["backward"]) == (1, 2)


# —— OCR ——
def test_ocr_label(demo):
    from visionlab.ai.ocr import REGEX_PRESETS, OcrParams, OcrService, run_ocr
    from visionlab.core.imgio import imread

    service = OcrService("rapid")
    image = imread(demo / "label/产品标签.png")
    items, checks = run_ocr(service, image, OcrParams())
    joined = " ".join(i.text for i in items)
    assert "2026-12-22" in joined and "VL20261222A7" in joined and not checks
    assert {i.kind for i in items} >= {"text", "QRCode", "Code128"} or \
        {i.kind.replace(" ", "") for i in items} >= {"text", "QRCode", "Code128"}
    dates, _ = run_ocr(service, image, OcrParams(regex=REGEX_PRESETS["生产日期"], read_code=False))
    assert "2026-12-22" in [d.text for d in dates]
    for expected, verdict in (("VL20261222A7", Verdict.OK), ("ABC", Verdict.NG)):
        _, checks = run_ocr(service, image, OcrParams(roi=(60, 330, 640, 120), read_text=False, expected=[expected]))
        assert checks[0].verdict is verdict


def test_ocr_chinese():
    from PySide6.QtGui import QColor, QFont, QFontDatabase, QGuiApplication, QImage, QPainter

    from visionlab.ai.ocr import OcrParams, OcrService, run_ocr

    _app = QGuiApplication.instance() or QGuiApplication([])
    family = "Noto Sans CJK SC"
    if sys.platform == "win32":  # 离屏模式不加载系统字体，须手动载入，否则画出的是空白图
        font = QFontDatabase.addApplicationFont(str(Path(os.environ["WINDIR"]) / "Fonts" / "msyh.ttc"))
        assert font >= 0, "无法载入微软雅黑"
        family = QFontDatabase.applicationFontFamilies(font)[0]
    q = QImage(700, 160, QImage.Format.Format_BGR888)
    q.fill(QColor("white"))
    painter = QPainter(q)
    painter.setFont(QFont(family, 40))
    painter.drawText(30, 100, "生产日期 合格证")
    painter.end()
    image = np.frombuffer(q.constBits(), np.uint8).reshape(160, q.bytesPerLine())[:, :2100].reshape(160, 700, 3).copy()
    items, _ = run_ocr(OcrService("rapid"), image, OcrParams(read_code=False))
    text = "".join(i.text for i in items).replace(" ", "")
    assert "生产日期" in text and "合格证" in text


# —— 数据库 ——
def test_database(tmp_path):
    db = Database(tmp_path / "t.db")
    assert db.summary(Query())["rate"] is None
    now = datetime.now().replace(hour=10, minute=0)
    for i in range(10):
        ng = i % 5 == 0
        db.add(Record("NG" if ng else "OK", product="A" if i < 6 else "B", duration_ms=10.0, time=now + timedelta(hours=i % 2),
                      checks=[CheckItem("表面", Verdict.OK)],
                      defects=[Defect("划痕", (0, 0, 1, 1), 0.9, "图像差分")] if ng else [],
                      measurements=[Measurement("长度", 1.5, "mm")]))
    db.add(Record("UNKNOWN", product="A", time=now - timedelta(days=1)))
    s = db.summary(Query())
    assert (s["total"], s["ok"], s["ng"], s["unknown"]) == (11, 8, 2, 1)
    assert s["rate"] == pytest.approx(0.8)
    assert db.summary(Query.today())["total"] == 10
    assert db.defect_counts(Query()) == [("划痕", 2)]
    assert db.count(Query(product="A", verdict="NG")) == 2
    assert [t["ok"] + t["ng"] for t in db.trend(Query.today())] == [5, 5]
    rows = db.records(Query(verdict="NG"), limit=1)
    assert rows[0]["defects"][0]["kind"] == "划痕" and rows[0]["measurements"][0]["unit"] == "mm"
    assert db.products() == ["A", "B"]
    db.close()
