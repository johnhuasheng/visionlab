"""采集线程、帧缓冲与录像线程。"""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable
from enum import Enum
from pathlib import Path

import cv2

from ..core.log import log
from ..core.types import Frame
from .sources import CameraSource, Source, SourceError


class State(str, Enum):
    IDLE = "未打开"
    OPENING = "正在打开"
    RUNNING = "采集中"
    PAUSED = "已暂停"
    RECONNECTING = "已断开，正在重连"
    FINISHED = "播放完毕"
    ERROR = "错误"


class FrameSlot:
    """只保存一帧的缓冲。

    drop=True：新帧覆盖旧帧（实时来源，保证低延迟）。
    drop=False：消费者取走前阻塞生产者（文件来源，保证逐帧分析）。
    """

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._frame: Frame | None = None
        self._closed = False
        self._in_use = False  # 已取走、消费者尚未处理完
        self.dropped = 0

    def put(self, frame: Frame, drop: bool, cancelled: Callable[[], bool]) -> bool:
        with self._cond:
            while not drop and self._frame is not None and not self._closed:
                if cancelled():
                    return False
                self._cond.wait(0.05)
            if self._closed:
                return False
            if self._frame is not None:
                self.dropped += 1
            self._frame = frame
            self._cond.notify_all()
            return True

    @property
    def idle(self) -> bool:
        """没有等待处理或正在处理的帧。"""
        with self._cond:
            return self._frame is None and not self._in_use

    def get(self, timeout: float = 0.1) -> Frame | None:
        """取下一帧。再次调用即表示上一帧已处理完。"""
        with self._cond:
            self._in_use = False
            if self._frame is None:
                self._cond.wait(timeout)
            frame, self._frame = self._frame, None
            self._in_use = frame is not None
            self._cond.notify_all()
            return frame

    def clear(self) -> None:
        with self._cond:
            self._frame = None
            self._cond.notify_all()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()


class CaptureWorker:
    """在独立线程中驱动一个 Source。回调均在采集线程中执行，不得直接操作界面。"""

    RECONNECT_S = 2.0
    FAILS_TO_DISCONNECT = 10

    def __init__(self, source: Source, on_frame: Callable[[Frame], None],
                 on_state: Callable[[State, str], None], slot: FrameSlot | None = None,
                 drop_frames: bool = False, reconnect: bool = True, start_paused: bool = False):
        self.source, self.on_frame, self.on_state = source, on_frame, on_state
        self.slot = slot
        self.drop_frames, self.reconnect = drop_frames, reconnect
        self.speed = 1.0
        self.state = State.IDLE
        self.measured_fps = 0.0
        self._stop = threading.Event()
        self._paused = start_paused
        self._steps = 1 if start_paused else 0
        self._seek: int | None = None
        self._controls: list[tuple[str, float | None]] = []
        self._cond = threading.Condition()
        self._index = 0
        self._thread = threading.Thread(target=self._run, name="capture", daemon=True)

    # —— 控制接口（任意线程） ——
    def start(self) -> None:
        self._thread.start()

    def stop(self, timeout: float = 8.0) -> bool:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout)
        return not self._thread.is_alive()

    def pause(self, paused: bool = True) -> None:
        with self._cond:
            self._paused = paused
            self._cond.notify_all()

    def step(self) -> None:
        """暂停状态下前进一帧。"""
        with self._cond:
            self._paused = True
            self._steps += 1
            self._cond.notify_all()

    def seek(self, index: int) -> None:
        with self._cond:
            self._seek = index
            if self._paused:
                self._steps = max(self._steps, 1)
            self._cond.notify_all()

    def set_control(self, key: str, value: float | None) -> None:
        with self._cond:
            self._controls.append((key, value))

    @property
    def paused(self) -> bool:
        return self._paused

    # —— 线程内部 ——
    def _set_state(self, state: State, message: str = "") -> None:
        if state != self.state or message:
            self.state = state
            self.on_state(state, message)

    def _open(self) -> bool:
        try:
            self.source.open()
            return True
        except SourceError as exc:
            self._last_error = str(exc)
            return False

    def _run(self) -> None:
        self._last_error = ""
        try:
            self._set_state(State.OPENING)
            if not self._open():
                self._set_state(State.ERROR, self._last_error)
                return
            self._loop()
        except Exception as exc:
            log.exception("采集线程异常")
            self._set_state(State.ERROR, f"采集异常：{exc}")
        finally:
            self.source.close()

    def _wait_reconnect(self) -> bool:
        self._set_state(State.RECONNECTING, f"{self.source.name} 连接中断")
        while not self._stop.is_set():
            self.source.close()
            if self._stop.wait(self.RECONNECT_S):
                return False
            if self._open():
                self._set_state(State.RUNNING, f"{self.source.name} 已重新连接")
                return True
        return False

    def _loop(self) -> None:
        source = self.source
        self._set_state(State.PAUSED if self._paused else State.RUNNING)
        failures = 0
        due = time.perf_counter()
        window_start, window_frames = due, 0
        while not self._stop.is_set():
            with self._cond:
                if self._seek is not None:
                    source.seek(self._seek)
                    self._seek = None
                    due = time.perf_counter()
                controls, self._controls = self._controls, []
                hold = self._paused and self._steps == 0
                stepping = self._paused and self._steps > 0
                if hold and not source.live:
                    self._set_state(State.PAUSED)
                    self._cond.wait(0.2)
                    due = time.perf_counter()
                    continue
                if stepping:
                    self._steps -= 1
            for key, value in controls:
                if isinstance(source, CameraSource) and not source.set_control(key, value):
                    log.warning("相机驱动未接受参数 %s=%s", key, value)

            position = source.position()
            item = source.read()
            if item is None:
                if not source.live:
                    self._set_state(State.FINISHED)
                    # 结束后仍允许拖动进度条重新播放
                    with self._cond:
                        while self._seek is None and not self._stop.is_set():
                            self._cond.wait(0.2)
                    self._set_state(State.PAUSED if self._paused else State.RUNNING)
                    continue
                failures += 1
                if failures < self.FAILS_TO_DISCONNECT:
                    time.sleep(0.02)
                    continue
                failures = 0
                if not self.reconnect:
                    self._set_state(State.ERROR, f"{source.name} 连接中断")
                    return
                if not self._wait_reconnect():
                    return
                continue
            failures = 0
            if hold:  # 实时来源暂停：持续取图以清空驱动缓冲，但不输出
                self._set_state(State.PAUSED)
                continue
            if not self._paused:
                self._set_state(State.RUNNING)

            image, stamp = item
            index = position if source.seekable else self._index
            self._index += 1
            frame = Frame(image, index, stamp, source.name)
            self.on_frame(frame)
            if self.slot is not None:
                self.slot.put(frame, drop=source.live or (self.drop_frames and source.kind == "video"), cancelled=self._stop.is_set)

            window_frames += 1
            now = time.perf_counter()
            if now - window_start >= 0.5:
                self.measured_fps = window_frames / (now - window_start)
                window_start, window_frames = now, 0
            if not source.live and source.fps > 0 and not stepping:
                due += 1.0 / (source.fps * max(self.speed, 0.05))
                delay = due - now
                if delay > 0:
                    self._stop.wait(delay)
                elif delay < -0.5:  # 分析速度跟不上播放速度时不追赶
                    due = now


class Recorder:
    """录像线程。磁盘写入慢时丢帧并计数，不阻塞采集。"""

    def __init__(self, path: Path, fps: float):
        self.path, self.fps = path, max(1.0, min(fps or 25.0, 120.0))
        self.frames = self.dropped = 0
        self.error = ""
        self._queue: queue.Queue = queue.Queue(maxsize=60)
        self._thread = threading.Thread(target=self._run, name="recorder", daemon=True)
        self._thread.start()

    def write(self, image) -> None:
        try:
            self._queue.put_nowait(image)
        except queue.Full:
            self.dropped += 1

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join(15)

    def _run(self) -> None:
        writer = None
        size = None
        try:
            while (image := self._queue.get()) is not None:
                if writer is None:
                    size = (image.shape[1], image.shape[0])
                    writer = cv2.VideoWriter(
                        str(self.path), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, size)
                    if not writer.isOpened():
                        self.error = f"无法创建录像文件：{self.path}"
                        log.error(self.error)
                        while self._queue.get() is not None:
                            pass
                        return
                if (image.shape[1], image.shape[0]) != size:
                    image = cv2.resize(image, size)
                writer.write(image)
                self.frames += 1
        finally:
            if writer is not None:
                writer.release()
