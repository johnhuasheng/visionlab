"""主窗口集成测试：离屏运行真实界面，验证操作产生的真实结果。"""

import time

import numpy as np
import pytest
from PySide6.QtCore import QEventLoop, QPoint, QPointF, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from visionlab.comm.service import Link
from visionlab.core import paths
from visionlab.core.settings import Settings
from visionlab.data.database import Database, Query
from visionlab.flow.samples import SAMPLES
from visionlab.project.project import Project
from visionlab.ui import icons, theme


def spin(ms: int) -> None:
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def until(cond, timeout: float = 20) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        spin(20)
    return bool(cond())


@pytest.fixture(scope="module")
def win():
    app = QApplication.instance() or QApplication([])
    theme.apply(app, "dark")
    from visionlab.ui.main_window import MainWindow

    w = MainWindow(Settings(), Database())
    w.resize(1400, 860)
    w.show()
    yield w
    w.close()


@pytest.fixture(autouse=True)
def no_dialogs(monkeypatch):
    """弹窗在测试中会永久阻塞，改为记录内容。"""
    shown = []
    for module in ("main_window", "flow_page", "plc_page", "stats_page", "train_page", "annotate"):
        mod = __import__(f"visionlab.ui.{module}", fromlist=["x"])
        monkeypatch.setattr(mod, "info", lambda _p, title, text, *_a: shown.append((title, text)))
        if hasattr(mod, "confirm"):
            monkeypatch.setattr(mod, "confirm", lambda *_a, **_k: True)
    return shown


def total(w) -> int:
    return w.session.db.count(Query())


def test_batch_covers_every_image(win):
    win.open_demo("parts")
    before = total(win)
    win.batch_summary = ""
    win.run_batch(str(paths.demo_dir() / "parts" / "test"))
    assert until(lambda: win.batch_summary)
    assert total(win) - before == 10 and "10 张图片" in win.batch_summary
    rows = win.session.db.records(Query(), 10)
    assert sum(r["verdict"] == "OK" for r in rows) == 3 and sum(r["verdict"] == "NG" for r in rows) == 7
    assert not win.session.analyzing


def test_every_page_opens_in_both_themes(win):
    for _ in range(2):
        for name in ["live", *win.page_factories]:
            win.show_page(name)
            spin(30)
            assert not win.grab().isNull()
        win.toggle_theme()


def test_no_source_is_explained(win, no_dialogs):
    win.session.close_source()
    win.show_page("live")
    win.actions_["run"].trigger()
    assert no_dialogs[-1][0] == "没有图像来源" and not win.session.analyzing


def test_flow_editor_with_mouse(win, no_dialogs):
    win.open_demo("parts")
    win.show_page("flow")
    page, scene, view = win.pages["flow"], win.pages["flow"].scene, win.pages["flow"].view
    page._replace({"nodes": [], "links": []})
    a, b = scene.add_node("capture", QPointF(0, 0)), scene.add_node("gray", QPointF(300, 0))
    c = scene.add_node("ocr", QPointF(300, 200))
    view.fit()
    spin(50)

    def drag(p: QPointF, q: QPointF) -> None:
        port = view.viewport()
        p, q = view.mapFromScene(p), view.mapFromScene(q)
        QTest.mousePress(port, Qt.MouseButton.LeftButton, pos=p)
        QTest.mouseMove(port, (p + q) / 2)
        QTest.mouseMove(port, q)
        QTest.mouseRelease(port, Qt.MouseButton.LeftButton, pos=q)

    at = lambda n, k, o: n.mapToScene(n.port_pos(k, o))  # noqa: E731
    drag(at(a, "image", True), at(b, "image", False))
    assert scene.graph["links"] == [{"from": a.id, "out": "image", "to": b.id, "in": "image"}]
    assert "缺少输入" in c.problem  # 未连接的节点高亮
    drag(b.sceneBoundingRect().center() - QPointF(0, 24), b.sceneBoundingRect().center() + QPointF(60, 40))
    assert b.data_["x"] > 330 and win.session.get("flow")["nodes"][1]["x"] == b.data_["x"]
    until(lambda: win.session._last_frame is not None)
    page.run_step()
    assert until(lambda: not page._busy) and a.status.state == "ok" and b.next
    page.run_step()
    assert until(lambda: not page._busy) and b.status.state == "ok" and b.status.ms > 0
    page.run_once()
    until(lambda: not page._busy)
    assert c.status.state == "error"
    scene.clearSelection()
    c.setSelected(True)
    QTest.keyClick(view, Qt.Key.Key_Delete)
    assert len(scene.graph["nodes"]) == 2
    scene.undo()
    assert len(scene.graph["nodes"]) == 3


def test_flow_params_and_continuous_run(win):
    win.open_demo("parts")
    win.show_page("flow")
    page = win.pages["flow"]
    page._replace(SAMPLES["零件尺寸检查"]())
    page.scene.clearSelection()
    page.scene.items_["blur"].setSelected(True)
    page._param_changed("ksize", 9)
    assert win.session.get("flow")["nodes"][2]["params"]["ksize"] == 9
    until(lambda: win.session.plc.link is Link.ONLINE)
    before, sent = total(win), win.session.plc.sent
    page.toggle_loop()
    win.session.capture.speed = 1e6
    win.session.capture.pause(False)
    assert until(lambda: total(win) - before == 10)
    assert until(lambda: win.session.plc.sent - sent >= 10)
    page.toggle_loop()
    assert not win.session.analyzing


@pytest.mark.parametrize("mode", ["flow", "defect"])
def test_first_image_recorded_when_playing_at_once(win, monkeypatch, mode):
    """开始检测后立即播放，停留的第一张图片也要记录，且每张只记录一次。"""
    s = win.session
    win.open_demo("parts")
    if mode == "flow":
        win.show_page("flow")
        win.pages["flow"]._replace(SAMPLES["零件尺寸检查"]())
    s.set_mode(mode)
    assert until(lambda: s._last_frame is not None)
    seen, add, get = [], s.recorder.add, s.slot.get
    monkeypatch.setattr(s.recorder, "add", lambda r, *a, **k: (seen.append(r.frame.index), add(r, *a, **k))[1])
    # 让推理线程一直等到下一张图片到达，必然出现“开始检测”晚于其处理当前图片的时序
    monkeypatch.setattr(s.slot, "get", lambda _timeout=0.1: get(3))
    spin(100)
    s.start_analysis()
    s.capture.speed = 1e6
    s.capture.pause(False)
    assert until(lambda: len(seen) >= 10), seen
    spin(200)
    assert seen == list(range(10))
    s.stop_analysis()


def test_batch_waits_for_slow_images(win, monkeypatch):
    """最后几张处理得很慢时，批量检测也要等全部完成再统计，不得丢弃。"""
    win.open_demo("parts")
    before, process = total(win), win.session.runner.process

    def slow(frame, *args, **kwargs):
        if frame.index >= 8:
            time.sleep(1.0)
        return process(frame, *args, **kwargs)

    monkeypatch.setattr(win.session.runner, "process", slow)
    win.batch_summary = ""
    win.run_batch(str(paths.demo_dir() / "parts" / "test"))
    assert until(lambda: win.batch_summary)
    assert total(win) - before == 10 and "写入 10 条记录" in win.batch_summary


def test_window_opens_before_loading_torch():
    """主窗口显示之前不得加载 PyTorch，否则启动会多等约 10 秒。"""
    import subprocess
    import sys
    from pathlib import Path

    code = """
import sys
from PySide6.QtWidgets import QApplication
app = QApplication([])
from visionlab.core.settings import Settings
from visionlab.data.database import Database
from visionlab.ui.main_window import MainWindow
w = MainWindow(Settings(), Database())
w.show()
assert "torch" not in sys.modules and "ultralytics" not in sys.modules
assert w.session.device is None and "检测中" in w.status["device"].text()
sys.stdout.flush()
import os
os._exit(0)
"""
    done = subprocess.run([sys.executable, "-X", "utf8", "-c", code], cwd=Path(__file__).resolve().parents[1],
                          capture_output=True, text=True, encoding="utf-8", timeout=90)
    assert done.returncode == 0, done.stderr


def test_analysis_waits_for_ai_components(win, monkeypatch):
    """AI 组件加载完成前开始检测：先等待，完成后从第一张开始，不漏图片。"""
    s = win.session
    win.open_demo("parts")
    s.set_mode("defect")
    assert until(lambda: s._last_frame is not None and s._ready.is_set())
    assert win.status["device"].text() in ("设备：GPU", "设备：CPU")
    seen, add = [], s.recorder.add
    monkeypatch.setattr(s.recorder, "add", lambda r, *a, **k: (seen.append(r.frame.index), add(r, *a, **k))[1])
    s._ready.clear()
    try:
        s.start_analysis()
        s.capture.speed = 1e6
        s.capture.pause(False)
        spin(400)
        assert seen == []
    finally:
        s._ready.set()
    assert until(lambda: len(seen) >= 10), seen
    spin(200)
    assert seen == list(range(10))
    s.stop_analysis()


def test_batch_excludes_previous_source(win, monkeypatch):
    """批量检测只统计所选文件夹，不把原来源停留的图片计入。"""
    s = win.session
    win.open_demo("parts")
    assert until(lambda: s._last_frame is not None)
    before, close, get, passes = total(win), s.close_source, s.slot.get, []
    monkeypatch.setattr(s.slot, "get", lambda timeout=0.1: (passes.append(1), get(timeout))[1])

    def late_close() -> None:  # 关闭原来源之前，让推理线程至少完整循环一次
        seen, end = len(passes), time.time() + 10
        while len(passes) < seen + 2 and time.time() < end:
            time.sleep(0.01)
        close()

    monkeypatch.setattr(s, "close_source", late_close)
    win.batch_summary = ""
    win.run_batch(str(paths.demo_dir() / "parts" / "test"))
    assert until(lambda: win.batch_summary)
    assert total(win) - before == 10 and "写入 10 条记录" in win.batch_summary


def test_conveyor_sorting_matches_truth(win):
    """视频计数 → Modbus → 虚拟 PLC 分拣，全链路与合成真值一致。"""
    import json

    win.open_demo("conveyor")
    truth = json.loads((paths.demo_dir() / "conveyor.json").read_text(encoding="utf-8"))
    items = truth["items"]
    s = win.session
    s.stop_analysis()
    until(lambda: s.plc.link is Link.ONLINE)
    s.plc.config.pulse_ms = 5
    s.open_source({**s.project.source, "loop": False}, start_paused=True)
    s.start_analysis()
    s.capture.speed = 1e6
    s.capture.pause(False)
    plc = s.plc.virtual
    plc.TRAVEL_S = 0.2
    n = len(items)
    assert until(lambda: plc.sorted_ok + plc.sorted_ng >= n, 40), (plc.sorted_ok, plc.sorted_ng, n)
    good = sum(not i["bad"] for i in items)
    assert (plc.sorted_ok, plc.sorted_ng) == (good, n - good)
    s.stop_analysis()


def test_monitor_text_never_truncated(win):
    """性能监控栏在任何允许的宽度下都完整显示名称与数值；容量被省略时可在提示中查看。"""
    from types import SimpleNamespace

    from PySide6.QtWidgets import QLabel

    from visionlab.ui.docks import MonitorPanel

    panel = MonitorPanel()
    full = SimpleNamespace(cpu=100.0, memory=100.0, memory_gb=31.7, gpu=100.0, vram=100.0, vram_gb=8.0,
                           vram_total_gb=8.0, gpu_temp=100.0)
    none = SimpleNamespace(cpu=None, memory=None, memory_gb=None, gpu=None, vram=None, vram_gb=None,
                           vram_total_gb=None, gpu_temp=None)
    panel.monitor = SimpleNamespace(sample=lambda: full)
    panel.show()
    layouts = set()
    for height in (panel.minimumHeight(), 160):
        for width in range(panel.minimumWidth(), panel._need(MonitorPanel.LAYOUTS[0]) + 60, 20):
            panel.resize(width, height)
            panel.tick(999.0)
            spin(1)
            layouts.add(panel._layout)
            for label in panel.findChildren(QLabel):
                text = label.fontMetrics()
                assert label.width() >= text.horizontalAdvance(label.text()), (width, label.text(), label.width())
                assert label.height() >= text.height() - 1, (width, height, label.text(), label.height())
            assert "8.0/8 GB" in panel._cells["vram"].toolTip()
    assert layouts == set(MonitorPanel.LAYOUTS)
    panel.close()


def test_stats_page_matches_database(win):
    win.show_page("stats")
    page = win.pages["stats"]
    page.refresh()
    s = win.session.db.summary(Query.today())
    assert page.figures["total"].text() == str(s["total"]) and s["total"] > 0
    page.verdict.setCurrentIndex(page.verdict.findData("NG"))
    page.refresh()
    assert page.records.rowCount() == min(200, s["ng"])
    page.records.selectRow(0)
    spin(50)
    assert page.image.has_image


def test_train_page_runs_real_training(win, no_dialogs):
    """在训练页真实训练 1 轮：曲线、训练记录与模型库都来自训练进程。"""
    from visionlab.ui.panels import list_models
    from visionlab.demos import synthetic as syn
    from visionlab.training import jobs
    from visionlab.training.dataset import Box, Dataset

    ds = Dataset.create("界面训练", ["划痕", "缺角"], synthetic=True)
    rng = np.random.default_rng(1)
    for i in range(24):
        image = np.full((160, 160, 3), 90, np.uint8)
        x, y = rng.integers(20, 100, 2)
        image[y:y + 30, x:x + 30] = (30, 30, 220) if i % 2 else (220, 60, 30)
        syn.imwrite(ds.images_dir / f"t{i:02}.png", image)
        ds.write(f"t{i:02}.png", [Box.from_pixels(i % 2, x, y, x + 30, y + 30, 160, 160)])
    ds.split(0.7, 0.3)
    win.show_page("dataset")
    page = win.pages["dataset"]
    page.open(ds.folder)
    assert until(lambda: not page.list.item(0).icon().isNull(), 5)

    win.show_page("train")
    page = win.pages["train"]
    page.select_dataset(ds.folder)
    page.epochs.setValue(1)
    page.auto_batch.setChecked(False)
    page.batch.setValue(4)
    page.imgsz.setCurrentIndex(0)
    kinds = []
    page.event.connect(lambda e: kinds.append(e["event"]))
    page.start(ask=False)
    assert page.runs.currentText() == page.run.name and not page.start_button.isEnabled()
    assert until(lambda: page.job is None, 90), page.log.toPlainText()[-800:]
    assert no_dialogs == []
    assert kinds.count("epoch") == 1 and "batch" in kinds and kinds[-1] == "exit"
    assert len(page.plots["map"].getPlotItem().listDataItems()) == 2
    assert page.plots["gpu"].getPlotItem().listDataItems() == [] or page.history[0]["gpu_gb"] is not None
    assert (page.run / "finished").exists()
    assert any(page.run.name in str(jobs.model_info(f)) or page.run.name in f.stem for f in list_models())


def test_project_survives_reload(win, tmp_path):
    win.open_demo("parts")
    p = win.session.project
    p.folder = tmp_path / "我的项目"
    win.session.use_scheme(3)
    assert win.save_project()
    loaded = Project.load(p.file)
    assert loaded.schemes == p.schemes and loaded.active == 3 and loaded.plc["mode"] == "virtual"


def test_image_view_mapping_and_zoom(win):
    from visionlab.ui.image_view import ImageView

    v = ImageView()
    v.resize(400, 300)
    v.set_image(np.zeros((480, 640, 3), np.uint8))
    v.show()
    spin(30)
    got = []
    v.drawn.connect(lambda t, p: got.append((t, p)))
    v.start_tool("rect")
    QTest.mousePress(v, Qt.MouseButton.LeftButton, pos=QPoint(100, 100))
    QTest.mouseMove(v, QPoint(200, 160))
    QTest.mouseRelease(v, Qt.MouseButton.LeftButton, pos=QPoint(200, 160))
    (tool, pts), = got
    assert tool == "rect" and pts[1][0] - pts[0][0] == pytest.approx(160, abs=3)
    v.close()


def test_all_icons_render():
    for name in icons.names():
        assert not icons.icon(name).pixmap(24, 24).isNull()
