"""虚拟 PLC：真实的 Modbus TCP 服务器，内含传送带分拣逻辑。

软件与它之间走完整的 TCP 协议，与连接真实 PLC 的代码路径完全相同。
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from . import registers as reg

SIZE = 200


@dataclass
class Piece:
    """分拣段上的一个工件。position 0 为相机计数线，1 为分拣口。"""

    seq: int
    ok: bool
    entered: float
    position: float = 0.0
    lane: str = ""  # 到达分拣口后为 OK / NG


class VirtualPlc:
    TRAVEL_S = 2.0  # 从计数线到分拣口的时间
    LINGER_S = 1.2  # 分拣后在画面上保留的时间

    def __init__(self, port: int = 5020, mapping: dict[str, int] | None = None, on_log: Callable[[str], None] | None = None):
        self.port, self.map = port, dict(mapping or reg.default_map())
        self.on_log = on_log or (lambda _t: None)
        self.coils = [False] * SIZE
        self.holding = [0] * SIZE
        self.sorted_ok = self.sorted_ng = 0
        self.pieces: deque[Piece] = deque()
        self.error = ""
        self._last_seq = 0
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._server = None
        self._ready = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def running(self) -> bool:
        return self._server is not None

    def start(self) -> bool:
        self._ready.clear()
        self.error = ""
        self._thread = threading.Thread(target=lambda: asyncio.run(self._serve()), name="virtual-plc", daemon=True)
        self._thread.start()
        self._ready.wait(5)
        return self.running

    def stop(self) -> None:
        if self._server is not None and self._loop is not None:
            future = asyncio.run_coroutine_threadsafe(self._server.shutdown(), self._loop)
            try:
                future.result(5)
            except (TimeoutError, asyncio.CancelledError):
                pass
        if self._thread:
            self._thread.join(5)
        self._server = None

    async def _serve(self) -> None:
        from pymodbus.server import ModbusTcpServer
        from pymodbus.simulator import DataType, SimData, SimDevice

        async def action(function: int, _start: int, address: int, count: int, _registers: list, values) -> None:
            """拦截写请求，更新镜像数据并执行 PLC 逻辑。"""
            if values is not None:
                self._write(function, address, list(values))

        bits = lambda: [SimData(0, values=[False] * SIZE, datatype=DataType.BITS)]  # noqa: E731
        words = lambda: [SimData(0, values=[0] * SIZE, datatype=DataType.REGISTERS)]  # noqa: E731
        device = SimDevice(id=0, simdata=(bits(), bits(), words(), words()), action=action)
        self._loop = asyncio.get_running_loop()
        try:
            server = ModbusTcpServer(device, address=("127.0.0.1", self.port))
            await server.serve_forever(background=True)
        except (OSError, RuntimeError) as exc:
            self.error = f"端口 {self.port} 无法监听：{exc}"
            self._ready.set()
            return
        self._server = server
        self.on_log(f"虚拟 PLC 已启动：127.0.0.1:{self.port}")
        self._ready.set()

        async def cycle() -> None:
            while True:
                self.scan()
                await asyncio.sleep(0.03)

        scanner = asyncio.create_task(cycle())
        try:
            await server.serving
        except asyncio.CancelledError:
            pass
        scanner.cancel()
        self.on_log("虚拟 PLC 已停止")

    def _write(self, function: int, address: int, values: list) -> None:
        with self._lock:
            if function in (5, 15):
                for i, v in enumerate(values):
                    if address + i < SIZE:
                        self.coils[address + i] = bool(v)
                return
            for i, v in enumerate(values):
                if address + i < SIZE:
                    self.holding[address + i] = int(v)
            seq = self.holding[self.map["seq"]]
            if seq != self._last_seq:  # 序号变化表示有新工件，结果寄存器已先行写入
                self._last_seq = seq
                if seq:
                    ok = self.holding[self.map["result"]] == 1
                    self.pieces.append(Piece(seq, ok, time.monotonic()))

    def scan(self) -> list[Piece]:
        """PLC 扫描周期：推进传送带并驱动分拣机构。返回当前可见工件。"""
        now = time.monotonic()
        with self._lock:
            for p in self.pieces:
                p.position = min(1.0, (now - p.entered) / self.TRAVEL_S)
                if p.position >= 1.0 and not p.lane:
                    p.lane = "OK" if p.ok else "NG"
                    if p.ok:
                        self.sorted_ok += 1
                    else:
                        self.sorted_ng += 1
            while self.pieces and now - self.pieces[0].entered > self.TRAVEL_S + self.LINGER_S:
                self.pieces.popleft()
            return list(self.pieces)

    def reset(self) -> None:
        with self._lock:
            self.sorted_ok = self.sorted_ng = 0
            self.pieces.clear()

    def value(self, key: str) -> int:
        with self._lock:
            a = self.map[key]
            if reg.BY_KEY[key].area == "coil":
                return int(self.coils[a])
            return reg.join32(self.holding[a], self.holding[a + 1]) if key in reg.WIDTH else self.holding[a]
