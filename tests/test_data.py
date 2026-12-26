"""数据库统计与导出。"""

import csv
from datetime import datetime, timedelta

import numpy as np
import pytest
from openpyxl import load_workbook

from visionlab.core.imgio import imwrite
from visionlab.core.types import CheckItem, Defect, Measurement, TextItem, Verdict
from visionlab.data import export
from visionlab.data.database import Database, Query, Record
from visionlab.data.monitor import Monitor

DAY = datetime(2026, 3, 2, 8, 0, 0)


@pytest.fixture
def db(tmp_path):
    d = Database(tmp_path / "t.db")
    image = tmp_path / "图片" / "a.jpg"
    imwrite(image, np.full((60, 80, 3), 90, np.uint8))
    for i in range(20):
        v = "NG" if i % 5 == 0 else "UNKNOWN" if i == 1 else "OK"
        d.add(Record(v, "项目甲" if i < 12 else "项目乙", "型号A" if i % 2 else "型号B", "cam", "defect", 10 + i, annotated=str(image) if v == "NG" else "",
                     time=DAY + timedelta(hours=i // 5, minutes=i), checks=[CheckItem("表面", Verdict(v), "说明")],
                     defects=[Defect("划痕", (0, 0, 1, 1), 1, "传统"), Defect("污渍", (0, 0, 1, 1), 1, "传统")][: 2 if i == 0 else 1] if v == "NG" else [],
                     measurements=[Measurement("长度", 12.3456, "mm")], texts=[TextItem("=1+1", 0.9, [])]))
    d.add_count("项目甲", "线1", "正向", "圆片", 3)
    yield d
    d.close()


def test_summary(db):
    q = Query(DAY.replace(hour=0), DAY.replace(hour=0) + timedelta(days=1))
    s = db.summary(q)
    assert (s["total"], s["ok"], s["ng"], s["unknown"]) == (20, 15, 4, 1)
    assert s["rate"] == pytest.approx(15 / 19)
    assert s["avg_ms"] == pytest.approx(19.5)
    assert db.defect_counts(q) == [("划痕", 4), ("污渍", 1)]
    assert [r["bucket"][-2:] for r in db.trend(q)] == ["08", "09", "10", "11"] and db.active_hours(q) == 4
    assert sum(r["ok"] + r["ng"] + r["unknown"] for r in db.trend(q, "day")) == 20
    assert db.count(Query(product="型号A", verdict="NG")) == 2 and db.count(Query(project="项目乙")) == 8
    empty = db.summary(Query(DAY + timedelta(days=5)))
    assert empty["total"] == 0 and empty["rate"] is None and empty["avg_ms"] is None


def test_excel_and_csv(db, tmp_path):
    assert export.export_excel(tmp_path / "导出.xlsx", db, Query(verdict="NG")) == 4
    book = load_workbook(tmp_path / "导出.xlsx")
    rows = list(book["检测记录"].values)
    assert rows[0] == tuple(export.COLUMNS) and len(rows) == 5
    assert rows[1][10] == "'=1+1" and "长度=12.346mm" in rows[1][9]  # 防止公式注入
    assert dict(book["汇总"].values)["不合格 NG"] == 4
    export.export_csv(tmp_path / "导出.csv", db, Query())
    with open(tmp_path / "导出.csv", encoding="utf-8-sig") as f:
        assert len(list(csv.reader(f))) == 21


def test_images_counts_and_pdf(db, tmp_path):
    assert export.export_images(tmp_path / "图", db, Query()) == (4, 0)
    start = datetime.now() - timedelta(hours=1)
    assert export.export_counts(tmp_path / "计数.xlsx", db, start) == 1
    for name, q in (("全部", Query()), ("空", Query(DAY + timedelta(days=9), DAY + timedelta(days=10)))):
        export.export_pdf(tmp_path / f"{name}.pdf", db, q)
        assert (tmp_path / f"{name}.pdf").read_bytes()[:5] == b"%PDF-"


def test_monitor_without_gpu_reports_none():
    m = Monitor()
    s = m.sample()
    assert 0 < s.memory < 100
    if not m.has_gpu:
        assert s.gpu is None and s.vram is None and s.gpu_temp is None
