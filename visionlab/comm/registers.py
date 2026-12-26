"""寄存器映射。地址为协议地址（从 0 开始），括号内为 PLC 手册常用的 4xxxx 编号。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Item:
    key: str
    name: str
    area: str  # coil / holding
    default: int
    note: str


ITEMS = [
    Item("ok", "OK 信号", "coil", 0, "判定合格时置 1，保持脉冲时间后复位"),
    Item("ng", "NG 信号", "coil", 1, "判定不合格或无法判断时置 1，保持脉冲时间后复位"),
    Item("run", "检测运行中", "coil", 2, "软件正在检测时为 1"),
    Item("result", "检测结果", "holding", 0, "1=OK，2=NG，3=UNKNOWN"),
    Item("seq", "结果序号", "holding", 1, "每次输出加 1，PLC 据此判断有新结果；写结果之后最后写入"),
    Item("total", "产品总数", "holding", 2, "32 位无符号，高字在前，占 2 个寄存器"),
    Item("ok_count", "OK 数量", "holding", 4, "32 位无符号，高字在前，占 2 个寄存器"),
    Item("ng_count", "NG 数量", "holding", 6, "32 位无符号，高字在前，占 2 个寄存器"),
    Item("heartbeat", "心跳", "holding", 8, "每秒加 1，PLC 可据此判断上位机是否在线"),
]
BY_KEY = {i.key: i for i in ITEMS}
WIDTH = {"total": 2, "ok_count": 2, "ng_count": 2}


def default_map() -> dict[str, int]:
    return {i.key: i.default for i in ITEMS}


def label(key: str, address: int) -> str:
    return f"{'0' if BY_KEY[key].area == 'coil' else '4'}{address + 1:04d}"


def validate(mapping: dict[str, int]) -> str:
    """检查地址冲突，返回错误说明；没有问题返回空字符串。"""
    used: dict[tuple[str, int], str] = {}
    for item in ITEMS:
        start = mapping[item.key]
        for address in range(start, start + WIDTH.get(item.key, 1)):
            if not 0 <= address <= 65535:
                return f"{item.name} 的地址超出范围"
            key = (item.area, address)
            if key in used:
                return f"{item.name} 与 {used[key]} 的地址 {address} 冲突"
            used[key] = item.name
    return ""


def split32(value: int) -> list[int]:
    value &= 0xFFFFFFFF
    return [value >> 16, value & 0xFFFF]


def join32(high: int, low: int) -> int:
    return (high << 16) | low
