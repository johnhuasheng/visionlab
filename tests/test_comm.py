"""Modbus 通信：全部经过真实 TCP 连接。"""

import socket
import time

import pytest

from visionlab.comm import registers as reg
from visionlab.comm.drivers import ModbusTcpDriver, PlcError, SiemensS7Driver
from visionlab.comm.service import Link, PlcConfig, PlcService
from visionlab.comm.virtual_plc import VirtualPlc
from visionlab.core.types import Verdict


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait(cond, timeout=8.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


@pytest.fixture
def service():
    s = PlcService()
    s.RECONNECT_S = 0.1
    yield s
    s.stop()


def test_register_map():
    assert reg.validate(reg.default_map()) == ""
    assert "冲突" in reg.validate({**reg.default_map(), "seq": 3})  # 与 32 位总数的低字冲突
    assert reg.join32(*reg.split32(70000)) == 70000
    assert reg.label("result", 0) == "40001"


def test_driver_roundtrip():
    plc = VirtualPlc(free_port())
    assert plc.start(), plc.error
    d = ModbusTcpDriver("127.0.0.1", plc.port)
    d.connect()
    d.write_words(10, [1, 65535])
    d.write_bits(5, [True, False, True])
    assert d.read_words(10, 2) == [1, 65535]
    assert d.read_bits(5, 3) == [True, False, True]
    with pytest.raises(PlcError):
        d.read_words(5000, 1)
    d.close()
    plc.stop()


def test_results_and_sorting(service):
    assert service.start(PlcConfig(mode="virtual", virtual_port=free_port(), pulse_ms=10)) == ""
    assert wait(lambda: service.link is Link.ONLINE)
    plc = service.virtual
    plc.TRAVEL_S = 0.1
    for v in (Verdict.OK, Verdict.NG, Verdict.UNKNOWN, Verdict.OK):
        service.submit(v)
    assert wait(lambda: service.sent == 4)
    assert (plc.value("total"), plc.value("ok_count"), plc.value("ng_count"), plc.value("seq")) == (4, 2, 2, 4)
    assert wait(lambda: (plc.scan(), plc.sorted_ok + plc.sorted_ng)[1] == 4)
    assert (plc.sorted_ok, plc.sorted_ng) == (2, 2)
    assert wait(lambda: not plc.value("ok") and not plc.value("ng"))  # 脉冲已复位
    first = plc.value("heartbeat")
    assert wait(lambda: plc.value("heartbeat") > first)


def test_reconnect_after_drop(service):
    port = free_port()
    plc = VirtualPlc(port)
    assert plc.start()
    service.HEARTBEAT_S = 0.1
    assert service.start(PlcConfig(mode="modbus", host="127.0.0.1", port=port, timeout=0.3)) == ""
    assert wait(lambda: service.link is Link.ONLINE)
    plc.stop()
    assert wait(lambda: service.link is Link.LOST)
    plc2 = VirtualPlc(port)
    assert plc2.start(), plc2.error
    assert wait(lambda: service.link is Link.ONLINE)
    assert service.reconnects >= 1 and service.errors >= 1
    plc2.stop()


def test_real_device_is_read_only_by_default(service):
    """连接真实设备时，未明确启用写入就不能发送任何写请求。"""
    port = free_port()
    plc = VirtualPlc(port)
    writes = []
    original = plc._write
    plc._write = lambda *a: (writes.append(a), original(*a))
    assert plc.start()
    service.HEARTBEAT_S = 0.05
    service.start(PlcConfig(mode="modbus", host="127.0.0.1", port=port, pulse_ms=5))
    assert wait(lambda: service.link is Link.ONLINE)
    service.submit(Verdict.NG)
    time.sleep(0.4)
    assert writes == [] and service.blocked == 1 and service.sent == 0
    service.enable_write(True)
    service.submit(Verdict.NG)
    assert wait(lambda: service.sent == 1) and writes
    # 重新启动通信后开关必须复位
    service.start(PlcConfig(mode="modbus", host="127.0.0.1", port=port))
    assert not service.write_enabled
    service.stop()
    plc.stop()


def test_timeout_does_not_hang(service):
    """对端接受连接但不应答。"""
    with socket.socket() as silent:
        silent.bind(("127.0.0.1", 0))
        silent.listen(8)
        service.start(PlcConfig(mode="modbus", host="127.0.0.1", port=silent.getsockname()[1], timeout=0.2))
        assert wait(lambda: service.errors >= 1)
        t = time.time()
        service.stop()
        assert time.time() - t < 3


def test_port_in_use(service):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        assert "端口" in service.start(PlcConfig(mode="virtual", virtual_port=s.getsockname()[1]))


def test_s7_unreachable():
    d = SiemensS7Driver("127.0.0.1")
    with pytest.raises(PlcError):
        d.connect()
    with pytest.raises(PlcError):
        d.read_words(0, 1)
