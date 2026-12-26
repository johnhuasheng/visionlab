"""PLC 通信服务：独立线程，负责连接、心跳、重连与结果输出。

安全规则：连接真实设备（非虚拟 PLC）时默认只读，只有在界面中明确启用写入后才会发送数据。
该开关不随项目保存，每次启动软件都恢复为关闭。
"""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum

from ..core.log import log, op_log
from ..core.types import Verdict
from . import registers as reg
from .drivers import ModbusTcpDriver, PlcDriver, PlcError, SiemensS7Driver
from .virtual_plc import VirtualPlc


class Link(str, Enum):
    OFF = "未启用"
    CONNECTING = "正在连接"
    ONLINE = "已连接"
    LOST = "连接中断，正在重连"


@dataclass
class PlcConfig:
    mode: str = "off"  # off / virtual / modbus / s7
    host: str = "192.168.0.10"
    port: int = 502
    unit: int = 1
    timeout: float = 1.0
    pulse_ms: int = 200
    db: int = 1
    rack: int = 0
    slot: int = 1
    virtual_port: int = 5020
    mapping: dict[str, int] = field(default_factory=reg.default_map)

    @classmethod
    def from_dict(cls, data: dict | None) -> PlcConfig:
        data = {k: v for k, v in (data or {}).items() if k in cls.__dataclass_fields__}
        data["mapping"] = {**reg.default_map(), **data.get("mapping", {})}
        return cls(**data)

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


class PlcService:
    RECONNECT_S = 2.0
    HEARTBEAT_S = 1.0

    def __init__(self) -> None:
        self.config = PlcConfig()
        self.virtual: VirtualPlc | None = None
        self.link = Link.OFF
        self.write_enabled = False
        self.running_flag = False
        self.total = self.ok = self.ng = self.seq = 0
        self.sent = self.errors = self.reconnects = 0
        self.blocked = 0  # 因未启用写入而拦截的结果数
        self.last_ms = 0.0
        self.last_error = ""
        self.log_lines: deque[tuple[float, str, str]] = deque(maxlen=1000)
        self.on_log: Callable[[str, str], None] | None = None
        self._queue: queue.Queue[Verdict] = queue.Queue(maxsize=200)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # —— 控制 ——
    def _note(self, level: str, text: str) -> None:
        self.log_lines.append((time.time(), level, text))
        if level == "error":
            log.warning("PLC：%s", text)
        if self.on_log:
            self.on_log(level, text)

    @property
    def is_real(self) -> bool:
        return self.config.mode in ("modbus", "s7")

    @property
    def can_write(self) -> bool:
        return self.config.mode == "virtual" or (self.is_real and self.write_enabled)

    def enable_write(self, on: bool) -> None:
        self.write_enabled = on
        op_log.info("真实 PLC 写入：%s（%s）", "启用" if on else "关闭", self.config.host)
        self._note("warn", "已启用真实设备写入" if on else "已关闭真实设备写入")

    def start(self, config: PlcConfig) -> str:
        """启动通信，返回错误说明；成功返回空字符串。"""
        self.stop()
        if problem := reg.validate(config.mapping):
            return problem
        self.config = config
        self.write_enabled = False
        if config.mode == "off":
            return ""
        if config.mode == "virtual":
            self.virtual = VirtualPlc(config.virtual_port, config.mapping, lambda t: self._note("info", t))
            if not self.virtual.start():
                error, self.virtual = self.virtual.error, None
                self.config = PlcConfig()
                return error or "虚拟 PLC 启动失败"
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, args=(self._driver(),), name="plc", daemon=True)
        self._thread.start()
        return ""

    def _driver(self) -> PlcDriver:
        c = self.config
        if c.mode == "s7":
            return SiemensS7Driver(c.host, c.db, c.rack, c.slot)
        if c.mode == "virtual":
            return ModbusTcpDriver("127.0.0.1", c.virtual_port, 1, c.timeout)
        return ModbusTcpDriver(c.host, c.port, c.unit, c.timeout)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(max(5.0, self.config.timeout * 4))
            self._thread = None
        if self.virtual is not None:
            self.virtual.stop()
            self.virtual = None
        while not self._queue.empty():
            self._queue.get_nowait()
        self.link = Link.OFF

    def reset_counts(self) -> None:
        self.total = self.ok = self.ng = 0
        if self.virtual:
            self.virtual.reset()

    def submit(self, verdict: Verdict) -> None:
        """提交一个工件的判定结果，不阻塞调用线程。"""
        if self.config.mode == "off":
            return
        if not self.can_write:
            self.blocked += 1
            if self.blocked == 1 or self.blocked % 50 == 0:
                self._note("warn", f"未启用真实设备写入，结果未发送（累计 {self.blocked} 个）")
            return
        try:
            self._queue.put_nowait(verdict)
        except queue.Full:
            self.errors += 1
            self._note("error", "发送队列已满，结果被丢弃")

    # —— 通信线程 ——
    def _run(self, driver: PlcDriver) -> None:
        self.link = Link.CONNECTING
        beat = 0
        next_beat = 0.0
        try:
            while not self._stop.is_set():
                if self.link is not Link.ONLINE:
                    try:
                        driver.connect()
                    except PlcError as exc:
                        if str(exc) != self.last_error:
                            self.last_error = str(exc)
                            self._note("error", str(exc))
                        self._stop.wait(self.RECONNECT_S)
                        continue
                    if self.link is Link.LOST:
                        self.reconnects += 1
                    self.link, self.last_error = Link.ONLINE, ""
                    self._note("info", "PLC 已连接" if self.can_write else "PLC 已连接（只读，未启用写入）")
                try:
                    now = time.monotonic()
                    if now >= next_beat:
                        next_beat = now + self.HEARTBEAT_S
                        beat = (beat + 1) & 0xFFFF
                        start = time.perf_counter()
                        if self.can_write:
                            driver.write_words(self.config.mapping["heartbeat"], [beat])
                            driver.write_bits(self.config.mapping["run"], [self.running_flag])
                        else:  # 只读方式检查链路
                            driver.read_words(self.config.mapping["result"], 1)
                        self.last_ms = (time.perf_counter() - start) * 1000
                    try:
                        verdict = self._queue.get(timeout=0.05)
                    except queue.Empty:
                        continue
                    self._send(driver, verdict)
                except PlcError as exc:
                    self.errors += 1
                    self._note("error", str(exc))
                    self.link = Link.LOST
                    driver.close()
        except Exception:
            log.exception("PLC 通信线程异常")
        finally:
            if self.can_write and self.link is Link.ONLINE:
                try:  # 退出前复位输出信号，避免 PLC 端信号保持
                    driver.write_bits(self.config.mapping["ok"], [False])
                    driver.write_bits(self.config.mapping["ng"], [False])
                    driver.write_bits(self.config.mapping["run"], [False])
                except PlcError:
                    pass
            driver.close()

    def _send(self, driver: PlcDriver, verdict: Verdict) -> None:
        if not self.can_write:  # 排队期间用户关闭了写入
            self.blocked += 1
            return
        m = self.config.mapping
        self.total += 1
        if verdict is Verdict.OK:
            self.ok += 1
        else:
            self.ng += 1  # UNKNOWN 按 NG 处理：无法判断的产品不得放行
        self.seq = self.seq % 65535 + 1
        start = time.perf_counter()
        for key, value in (("total", self.total), ("ok_count", self.ok), ("ng_count", self.ng)):
            driver.write_words(m[key], reg.split32(value))
        driver.write_words(m["result"], [{Verdict.OK: 1, Verdict.NG: 2, Verdict.UNKNOWN: 3}[verdict]])
        driver.write_words(m["seq"], [self.seq])  # 序号最后写入，保证 PLC 读到完整数据
        signal = m["ok"] if verdict is Verdict.OK else m["ng"]
        driver.write_bits(signal, [True])
        self.last_ms = (time.perf_counter() - start) * 1000
        self.sent += 1
        self._note("info", f"发送结果 #{self.seq}：{verdict.value}，{self.last_ms:.1f} ms")
        self._stop.wait(self.config.pulse_ms / 1000)
        driver.write_bits(signal, [False])
