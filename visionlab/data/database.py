"""检测记录数据库（SQLite）。所有统计都从这里的真实记录计算。"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from ..core import paths
from ..core.types import CheckItem, Defect, Measurement, TextItem

SCHEMA = """
CREATE TABLE IF NOT EXISTS records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    time TEXT NOT NULL,
    project TEXT NOT NULL DEFAULT '',
    product TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT '',
    mode TEXT NOT NULL DEFAULT '',
    verdict TEXT NOT NULL CHECK (verdict IN ('OK', 'NG', 'UNKNOWN')),
    duration_ms REAL NOT NULL DEFAULT 0,
    image TEXT NOT NULL DEFAULT '',
    annotated TEXT NOT NULL DEFAULT '',
    detail TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_records_time ON records(time);
CREATE INDEX IF NOT EXISTS idx_records_filter ON records(product, verdict, time);
CREATE TABLE IF NOT EXISTS defects (
    record_id INTEGER NOT NULL REFERENCES records(id) ON DELETE CASCADE,
    kind TEXT NOT NULL, score REAL NOT NULL, method TEXT NOT NULL, detail TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_defects_record ON defects(record_id);
CREATE TABLE IF NOT EXISTS measurements (
    record_id INTEGER NOT NULL REFERENCES records(id) ON DELETE CASCADE,
    name TEXT NOT NULL, value REAL NOT NULL, unit TEXT NOT NULL, lower REAL, upper REAL
);
CREATE INDEX IF NOT EXISTS idx_measurements_record ON measurements(record_id);
CREATE TABLE IF NOT EXISTS count_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    time TEXT NOT NULL, project TEXT NOT NULL DEFAULT '', counter TEXT NOT NULL,
    direction TEXT NOT NULL, label TEXT NOT NULL, track_id INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_count_time ON count_events(time);
"""

TIME_FORMAT = "%Y-%m-%d %H:%M:%S.%f"


@dataclass
class Record:
    verdict: str
    project: str = ""
    product: str = ""
    source: str = ""
    mode: str = ""
    duration_ms: float = 0.0
    image: str = ""
    annotated: str = ""
    time: datetime = field(default_factory=datetime.now)
    checks: list[CheckItem] = field(default_factory=list)
    defects: list[Defect] = field(default_factory=list)
    measurements: list[Measurement] = field(default_factory=list)
    texts: list[TextItem] = field(default_factory=list)
    id: int = 0


@dataclass
class Query:
    start: datetime | None = None
    end: datetime | None = None
    product: str = ""
    verdict: str = ""
    project: str = ""

    def where(self) -> tuple[str, list]:
        parts, args = [], []
        for sql, value in (("time >= ?", self.start), ("time < ?", self.end)):
            if value:
                parts.append(sql)
                args.append(value.strftime(TIME_FORMAT))
        for column in ("product", "verdict", "project"):
            if value := getattr(self, column):
                parts.append(f"{column} = ?")
                args.append(value)
        return (" WHERE " + " AND ".join(parts)) if parts else "", args

    @classmethod
    def today(cls) -> Query:
        start = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        return cls(start, start + timedelta(days=1))


class Database:
    def __init__(self, path: Path | None = None):
        self.path = path or paths.database_file()
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False, timeout=10)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            try:
                yield self._conn
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise

    def _all(self, sql: str, args: list | tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, args).fetchall()

    # —— 写入 ——
    def add(self, r: Record) -> int:
        detail = {"checks": [{"name": c.name, "verdict": c.verdict.value, "detail": c.detail} for c in r.checks],
                  "texts": [{"text": t.text, "score": round(t.score, 4), "kind": t.kind} for t in r.texts]}
        with self._tx() as c:
            cur = c.execute(
                "INSERT INTO records(time, project, product, source, mode, verdict, duration_ms, image, annotated, detail)"
                " VALUES (?,?,?,?,?,?,?,?,?,?)",
                (r.time.strftime(TIME_FORMAT), r.project, r.product, r.source, r.mode, r.verdict, r.duration_ms,
                 r.image, r.annotated, json.dumps(detail, ensure_ascii=False)))
            r.id = int(cur.lastrowid or 0)
            c.executemany("INSERT INTO defects VALUES (?,?,?,?,?)",
                          [(r.id, d.kind, d.score, d.method, d.detail) for d in r.defects])
            c.executemany("INSERT INTO measurements VALUES (?,?,?,?,?,?)",
                          [(r.id, m.name, m.value, m.unit, m.lower, m.upper) for m in r.measurements])
        return r.id

    def set_images(self, record_id: int, image: str, annotated: str) -> None:
        with self._tx() as c:
            c.execute("UPDATE records SET image=?, annotated=? WHERE id=?", (image, annotated, record_id))

    def add_count(self, project: str, counter: str, direction: str, label: str, track_id: int) -> None:
        with self._tx() as c:
            c.execute("INSERT INTO count_events(time, project, counter, direction, label, track_id) VALUES (?,?,?,?,?,?)",
                      (datetime.now().strftime(TIME_FORMAT), project, counter, direction, label, track_id))

    # —— 查询 ——
    def records(self, q: Query, limit: int = 0, offset: int = 0) -> list[dict]:
        where, args = q.where()
        sql = f"SELECT * FROM records{where} ORDER BY id DESC"
        if limit:
            sql += f" LIMIT {int(limit)} OFFSET {int(offset)}"
        rows = [dict(r) for r in self._all(sql, args)]
        by_id = {r["id"]: r for r in rows}
        for r in rows:
            r["detail"] = json.loads(r["detail"])
            r["defects"], r["measurements"] = [], []
        ids = list(by_id)
        for table in ("defects", "measurements"):
            for i in range(0, len(ids), 500):  # SQLite 单条语句的参数数量有限
                part = ids[i:i + 500]
                marks = ",".join("?" * len(part))
                for row in self._all(f"SELECT * FROM {table} WHERE record_id IN ({marks})", part):
                    by_id[row["record_id"]][table].append(dict(row))
        return rows

    def count(self, q: Query) -> int:
        where, args = q.where()
        return int(self._all(f"SELECT COUNT(*) FROM records{where}", args)[0][0])

    def products(self) -> list[str]:
        return [r[0] for r in self._all("SELECT DISTINCT product FROM records WHERE product <> '' ORDER BY product")]

    def projects(self) -> list[str]:
        return [r[0] for r in self._all("SELECT DISTINCT project FROM records WHERE project <> '' ORDER BY project")]

    def active_hours(self, q: Query) -> int:
        """有检测记录的小时数，用于计算平均每小时产量。"""
        where, args = q.where()
        return int(self._all(f"SELECT COUNT(DISTINCT substr(time, 1, 13)) FROM records{where}", args)[0][0])

    def summary(self, q: Query) -> dict:
        where, args = q.where()
        rows = self._all(f"SELECT verdict, COUNT(*) n, SUM(duration_ms) ms FROM records{where} GROUP BY verdict", args)
        n = {r["verdict"]: r["n"] for r in rows}
        total = sum(n.values())
        ok, ng = n.get("OK", 0), n.get("NG", 0)
        return {"total": total, "ok": ok, "ng": ng, "unknown": n.get("UNKNOWN", 0),
                # 合格率只在能够判定的产品中计算；没有数据时为 None 而不是 0
                "rate": ok / (ok + ng) if ok + ng else None,
                "avg_ms": sum(r["ms"] for r in rows) / total if total else None}

    def defect_counts(self, q: Query) -> list[tuple[str, int]]:
        where, args = q.where()
        rows = self._all(f"SELECT kind, COUNT(*) n FROM defects WHERE record_id IN (SELECT id FROM records{where})"
                         " GROUP BY kind ORDER BY n DESC", args)
        return [(r["kind"], r["n"]) for r in rows]

    def trend(self, q: Query, by: str = "hour") -> list[dict]:
        """按小时或按天统计。返回 bucket、ok、ng、unknown。"""
        length = 13 if by == "hour" else 10
        where, args = q.where()
        rows = self._all(
            f"SELECT substr(time, 1, {length}) bucket, SUM(verdict='OK') ok, SUM(verdict='NG') ng,"
            f" SUM(verdict='UNKNOWN') unknown FROM records{where} GROUP BY bucket ORDER BY bucket", args)
        return [dict(r) for r in rows]

    def counts(self, start: datetime | None = None, end: datetime | None = None, project: str = "") -> list[dict]:
        where, args = Query(start, end, project=project).where()
        return [dict(r) for r in self._all(f"SELECT * FROM count_events{where} ORDER BY id", args)]

    def delete(self, q: Query) -> int:
        where, args = q.where()
        with self._tx() as c:
            return c.execute(f"DELETE FROM records{where}", args).rowcount
