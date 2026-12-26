"""检测记录：写数据库并保存图片。图片在后台线程写盘，不拖慢推理。"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np

from ..core import paths
from ..core.imgio import imwrite
from ..core.log import log
from ..core.types import CheckItem, FrameResult, Verdict
from ..data.database import Database, Record


class ResultRecorder:
    MAX_PENDING = 64  # 磁盘跟不上时放弃存图但保留记录，避免内存无限增长

    def __init__(self, db: Database, render: Callable[[FrameResult], np.ndarray]):
        self.db, self.render = db, render
        self.save = {Verdict.OK: False, Verdict.NG: True, Verdict.UNKNOWN: True}
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="image-writer")
        self._pending = 0
        self.skipped_images = 0

    def close(self) -> None:
        self._pool.shutdown(wait=True)

    def flush(self) -> None:
        self._pool.submit(lambda: None).result()

    def add(self, result: FrameResult, project: str, product: str, mode: str, verdict: Verdict | None = None,
            checks: list[CheckItem] | None = None) -> Record:
        verdict = verdict or result.verdict
        assert verdict is not None
        record = Record(verdict.value, project, product, result.frame.source, mode, result.total_ms,
                        checks=checks if checks is not None else result.checks, defects=result.defects,
                        measurements=result.measurements, texts=result.texts, time=datetime.now())
        self.db.add(record)
        if self.save[verdict]:
            if self._pending < self.MAX_PENDING:
                self._pending += 1
                self._pool.submit(self._write, record, result)
            else:
                self.skipped_images += 1
                log.warning("存图队列已满，记录 %d 未保存图片（累计 %d 张）", record.id, self.skipped_images)
        return record

    def _write(self, record: Record, result: FrameResult) -> None:
        try:
            folder = paths.records_dir() / record.time.strftime("%Y-%m-%d") / record.verdict
            stem = f"{record.time:%H%M%S}_{record.id}"
            raw, annotated = folder / f"{stem}.jpg", folder / f"{stem}_标注.jpg"
            imwrite(raw, result.frame.image)
            imwrite(annotated, self.render(result))
            self.db.set_images(record.id, str(raw), str(annotated))
        except Exception:
            log.exception("保存检测图片失败")
        finally:
            self._pending -= 1
