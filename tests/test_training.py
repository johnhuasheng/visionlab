"""数据集管理与完整训练流程（CPU 小规模真实训练）。"""

import time

import numpy as np
import pytest

from visionlab.core.imgio import imwrite
from visionlab.demos import synthetic as syn
from visionlab.training import jobs
from visionlab.training.dataset import Box, Dataset, DatasetError


@pytest.fixture
def dataset(tmp_path):
    return Dataset.create("测试集", ["甲", "乙", "丙"], tmp_path)


def _fill(ds, n=12):
    rng = np.random.default_rng(0)
    for i in range(n):
        imwrite(ds.images_dir / f"i{i}.png", rng.integers(0, 255, (40, 60, 3), np.uint8))
        ds.write(f"i{i}.png", [Box(i % 3, 0.5, 0.5, 0.2, 0.2)])


def test_box_roundtrip():
    box = Box.from_pixels(1, 50, 40, 10, 20, 100, 80)
    assert box.pixels(100, 80) == pytest.approx((10, 20, 50, 40))
    clipped = Box.from_pixels(0, -20, -5, 200, 300, 100, 80)
    assert clipped.pixels(100, 80) == pytest.approx((0, 0, 100, 80))


def test_import_dedup_and_conflict(dataset, tmp_path):
    src = tmp_path / "源"
    rng = np.random.default_rng(0)
    a, b = (rng.integers(0, 255, (20, 20, 3), np.uint8) for _ in range(2))
    imwrite(src / "x.png", a)
    imwrite(src / "复制.png", a)
    imwrite(src / "x.bmp", b)
    (src / "坏.jpg").write_bytes(b"123")
    assert dataset.import_images(sorted(src.iterdir())) == (2, 1, 1)
    assert len({p.stem for p in dataset.images()}) == 2


def test_remove_class_shifts_ids(dataset):
    _fill(dataset)
    assert dataset.remove_class(1) == 4
    assert dataset.classes == ["甲", "丙"]
    assert dict(dataset.class_usage()) == {0: 4, 1: 4}
    with pytest.raises(DatasetError):
        dataset.add_class("甲")


def test_split_stratified_and_check(dataset):
    _fill(dataset, 30)
    assert any(i.level == "error" and "划分" in i.text for i in dataset.check())
    counts = dataset.split(0.7, 0.2)
    assert counts == {"train": 21, "val": 6, "test": 3}
    assert not [i for i in dataset.check() if i.level == "error"]
    dataset.label_path("i0.png").write_text("9 0.5 0.5 0.1 0.1\nabc\n0 0.95 0.5 0.4 0.1", encoding="utf-8")
    assert sum(i.image == "i0.png" and i.level == "error" for i in dataset.check()) == 3
    assert "train" in dataset.write_yaml().read_text(encoding="utf-8")


def _options(**kw):
    return {"model": "yolo11n.pt", "epochs": 2, "batch": 8, "imgsz": 160, "lr0": 0.01, "device": "cpu", "workers": 0, **kw}


def test_train_stop_resume_register_export_infer(tmp_path):
    """训练 → 中途停止 → 断点续训 → 登记 → 评估 → 导出 ONNX → PT 与 ONNX 推理一致。"""
    from visionlab.ai.detector import Detector, DetectParams

    ds = Dataset.create("流程测试", syn.DEFECT_CLASSES, tmp_path, synthetic=True)
    syn.make_defect_dataset(ds.folder, 40)
    ds.split()
    events = []
    job = jobs.start_training(ds, _options(epochs=3), events.append)
    end = time.time() + 120
    while not any(e["event"] == "epoch" for e in events) and time.time() < end and job.running:
        time.sleep(0.05)
    job.stop()
    assert job.wait(60)
    assert job.final == {"event": "stopped", "resumable": True}, [e for e in events if e["event"] in ("log", "error")][-15:]
    assert jobs.can_resume(job.run_dir)
    done = [e["epoch"] for e in events if e["event"] == "epoch"]

    job2 = jobs.resume_training(job.run_dir, events.append)
    assert job2.wait(120)
    assert job2.final["event"] == "done", job2.final
    history = jobs.load_history(job.run_dir)
    assert [h["epoch"] for h in history] == [1, 2, 3]
    resumed = [e["epoch"] for e in events if e["event"] == "epoch"][len(done):]
    assert resumed[0] == done[-1] + 1  # 从断点继续，而不是重新开始
    assert all(h["lr"] > 0 and h["losses"] and h["map50"] is not None for h in history)

    model = jobs.register_model(job.run_dir, job2.final["metrics"], "流程测试模型")
    assert jobs.model_info(model)["synthetic"] is True
    assert not jobs.can_resume(job.run_dir)
    ev = jobs.Job({"action": "evaluate", "model": str(model), "data": str(ds.folder / "data.yaml"), "split": "val", "imgsz": 160,
                   "device": "cpu", "run_dir": str(tmp_path / "ev")}, tmp_path / "ev", lambda e: None)
    ex = jobs.Job({"action": "export", "model": str(model), "imgsz": 160, "run_dir": str(tmp_path / "ex")}, tmp_path / "ex", lambda e: None)
    assert ev.wait(90) and ev.final["event"] == "evaluated", ev.final
    assert ex.wait(90) and ex.final["event"] == "exported", ex.final

    image = syn.plate(np.random.default_rng(5), "划痕")[0]
    out = []
    for file in (str(model), ex.final["path"]):
        det = Detector("cpu")
        info = det.load(file)
        assert not info.is_generic and list(info.names.values()) == syn.DEFECT_CLASSES
        out.append(sorted(d.score for d in det.predict(np.ascontiguousarray(image[:640, :640]), DetectParams(conf=0.001, imgsz=160)))[-3:])
    assert out[0] == pytest.approx(out[1], abs=0.02)
