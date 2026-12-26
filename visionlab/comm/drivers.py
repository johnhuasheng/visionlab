"""PLC 驱动接口。Modbus TCP 已实现；西门子 S7 通过 snap7 预留接口。"""

from __future__ import annotations

from abc import ABC, abstractmethod


class PlcError(RuntimeError):
    pass


class PlcDriver(ABC):
    """所有驱动使用同一套语义：位（coil）与 16 位字（holding）。"""

    @abstractmethod
    def connect(self) -> None: ...

    @abstractmethod
    def close(self) -> None: ...

    @abstractmethod
    def write_bits(self, address: int, values: list[bool]) -> None: ...

    @abstractmethod
    def write_words(self, address: int, values: list[int]) -> None: ...

    @abstractmethod
    def read_bits(self, address: int, count: int) -> list[bool]: ...

    @abstractmethod
    def read_words(self, address: int, count: int) -> list[int]: ...


class ModbusTcpDriver(PlcDriver):
    def __init__(self, host: str, port: int = 502, unit: int = 1, timeout: float = 1.0):
        self.host, self.port, self.unit, self.timeout = host, port, unit, timeout
        self._client = None

    def connect(self) -> None:
        from pymodbus.client import ModbusTcpClient

        self.close()
        # 重试与重连由上层统一负责，此处关闭内部重试，避免超时叠加
        self._client = ModbusTcpClient(self.host, port=self.port, timeout=self.timeout, retries=0)
        if not self._client.connect():
            self.close()
            raise PlcError(f"无法连接 {self.host}:{self.port}")

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def _call(self, name: str, *args, **kwargs):
        from pymodbus.exceptions import ModbusException

        if self._client is None:
            raise PlcError("尚未连接")
        try:
            reply = getattr(self._client, name)(*args, device_id=self.unit, **kwargs)
        except (ModbusException, OSError) as exc:
            raise PlcError(f"通信失败：{exc}") from exc
        if reply.isError():
            raise PlcError(f"PLC 返回异常：{reply}")
        return reply

    def write_bits(self, address: int, values: list[bool]) -> None:
        self._call("write_coils", address, values)

    def write_words(self, address: int, values: list[int]) -> None:
        self._call("write_registers", address, values)

    def read_bits(self, address: int, count: int) -> list[bool]:
        return list(self._call("read_coils", address, count=count).bits[:count])

    def read_words(self, address: int, count: int) -> list[int]:
        return list(self._call("read_holding_registers", address, count=count).registers)


class SiemensS7Driver(PlcDriver):
    """西门子 S7-1200 / S7-1500 接口（预留，未经真机验证）。

    约定数据位于一个 DB 块：前 16 字节为位区，其后为字区（大端）。
    PLC 端需要关闭该 DB 的“优化的块访问”，并在 CPU 属性中允许 PUT/GET 通信。
    """

    WORD_BASE = 16

    def __init__(self, host: str, db: int = 1, rack: int = 0, slot: int = 1):
        self.host, self.db, self.rack, self.slot = host, db, rack, slot
        self._client = None

    def connect(self) -> None:
        import snap7

        self.close()
        try:
            self._client = snap7.client.Client()
            self._client.connect(self.host, self.rack, self.slot)
        except Exception as exc:  # snap7 各版本抛出的异常类型不一致
            self._client = None
            raise PlcError(f"无法连接西门子 PLC {self.host}：{exc}") from exc

    def close(self) -> None:
        if self._client is not None:
            try:
                self._client.disconnect()
            finally:
                self._client = None

    def _run(self, fn: str, *args):
        if self._client is None:
            raise PlcError("尚未连接")
        try:
            return getattr(self._client, fn)(self.db, *args)
        except Exception as exc:
            raise PlcError(f"通信失败：{exc}") from exc

    def write_bits(self, address: int, values: list[bool]) -> None:
        first, last = address // 8, (address + len(values) - 1) // 8
        data = bytearray(self._run("db_read", first, last - first + 1))
        for i, v in enumerate(values):
            n = address + i - first * 8
            data[n // 8] = data[n // 8] | (1 << n % 8) if v else data[n // 8] & ~(1 << n % 8)
        self._run("db_write", first, data)

    def write_words(self, address: int, values: list[int]) -> None:
        data = bytearray(b"".join(int(v).to_bytes(2, "big") for v in values))
        self._run("db_write", self.WORD_BASE + address * 2, data)

    def read_bits(self, address: int, count: int) -> list[bool]:
        first, last = address // 8, (address + count - 1) // 8
        data = self._run("db_read", first, last - first + 1)
        return [bool(data[(address + i) // 8 - first] >> ((address + i) % 8) & 1) for i in range(count)]

    def read_words(self, address: int, count: int) -> list[int]:
        data = self._run("db_read", self.WORD_BASE + address * 2, count * 2)
        return [int.from_bytes(data[i * 2:i * 2 + 2], "big") for i in range(count)]
