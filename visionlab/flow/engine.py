"""流程图与执行引擎。不依赖界面。"""

from __future__ import annotations

import copy
import heapq
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ..ai.detector import Detector, ModelError
from ..ai.ocr import OcrService
from ..core.log import log
from ..core.settings import write_json_atomic
from ..core.types import FrameResult, Verdict
from ..vision.calibration import Calibration
from .nodes import REGISTRY, TYPE_NAMES, Context, Node, NodeError, Output, Port

if TYPE_CHECKING:
    from ..comm.service import PlcService

FILE_FORMAT = 1


class FlowError(RuntimeError):
    pass


@dataclass
class Services:
    """节点可使用的外部能力，由会话注入；测试中可只提供一部分。"""

    ocr: OcrService
    calibration: Calibration = field(default_factory=Calibration)
    main_detector: Detector | None = None
    plc: PlcService | None = None
    record: Callable[[FrameResult, Verdict], int] | None = None
    render: Callable[[FrameResult], np.ndarray] = lambda r: r.frame.image
    now: Callable[[], datetime] = datetime.now
    _detectors: dict[str, Detector] = field(default_factory=dict)

    def detector(self, path: str) -> Detector:
        main = self.main_detector
        if main is not None and main.info is not None and main.info.path == path:
            return main
        det = self._detectors.get(path)
        if det is None:
            det = Detector(main.prefer if main else "auto")
            det.load(path)
            self._detectors[path] = det
        elif main is not None and det.prefer != main.prefer:
            det.set_device(main.prefer)
        return det

    def trim(self, used: set[str]) -> None:
        """释放不再使用的模型，避免显存只增不减。"""
        for path in set(self._detectors) - used:
            del self._detectors[path]


@dataclass
class Status:
    state: str = "idle"  # idle / ok / error / skipped
    text: str = ""
    ms: float = 0.0


@dataclass
class Snapshot:
    """一次执行后的只读结果。界面读取它，不受推理线程下一帧影响。"""

    status: dict[str, Status]
    outputs: dict[str, Output]
    result: FrameResult


def compatible(source: Port, target: Port) -> bool:
    return bool(set(source.types) & set(target.types))


def port_of(cls: type[Node], key: str, output: bool) -> Port | None:
    return next((p for p in (cls.outputs if output else cls.inputs) if p.key == key), None)


def reaches(links: list[dict], start: str, goal: str) -> bool:
    """沿连线方向能否从 start 到达 goal。用于禁止产生回路。"""
    stack, seen = [start], set()
    while stack:
        n = stack.pop()
        if n == goal:
            return True
        if n not in seen:
            seen.add(n)
            stack += [k["to"] for k in links if k["from"] == n]
    return False


def link_problem(graph: dict, link: dict) -> str:
    """检查新连线是否允许，返回原因；允许则返回空字符串。"""
    types = {n["id"]: n["type"] for n in graph["nodes"]}
    a, b = REGISTRY.get(types.get(link["from"], "")), REGISTRY.get(types.get(link["to"], ""))
    if a is None or b is None:
        return "节点不存在"
    out, inp = port_of(a, link["out"], True), port_of(b, link["in"], False)
    if out is None or inp is None:
        return "端口不存在"
    if not compatible(out, inp):
        need = "或".join(TYPE_NAMES[t] for t in inp.types)
        return f"“{out.name}”不能连接到“{inp.name}”，该输入需要{need}"
    if reaches(graph["links"], link["to"], link["from"]):
        return "不能形成回路"
    return ""


def validate(graph: dict) -> dict[str, str]:
    """静态检查，返回 {节点 id: 问题}。"""
    problems: dict[str, str] = {}
    for n in graph["nodes"]:
        cls = REGISTRY.get(n["type"])
        if cls is None:
            problems[n["id"]] = f"未知节点类型：{n['type']}"
            continue
        have = {k["in"] for k in graph["links"] if k["to"] == n["id"]}
        missing = [p.name for p in cls.inputs if p.required and p.key not in have]
        if missing:
            problems[n["id"]] = "缺少输入：" + "、".join(missing)
        elif cls.type == "result" and not have:
            problems[n["id"]] = "至少需要连接一个输入"
    return problems


def execution_order(graph: dict) -> list[str]:
    """拓扑排序；同时可执行的节点按 rank 与添加顺序执行。"""
    index = {n["id"]: i for i, n in enumerate(graph["nodes"])}
    rank = {n["id"]: REGISTRY[n["type"]].rank if n["type"] in REGISTRY else 0 for n in graph["nodes"]}
    pending = {i: 0 for i in index}
    for k in graph["links"]:
        pending[k["to"]] += 1
    heap = [(rank[i], index[i], i) for i, n in pending.items() if n == 0]
    heapq.heapify(heap)
    order = []
    while heap:
        _, _, i = heapq.heappop(heap)
        order.append(i)
        for k in graph["links"]:
            if k["from"] == i:
                pending[k["to"]] -= 1
                if pending[k["to"]] == 0:
                    heapq.heappush(heap, (rank[k["to"]], index[k["to"]], k["to"]))
    if len(order) != len(index):
        raise FlowError("流程中存在回路，无法执行")
    return order


def signature(graph: dict) -> str:
    """影响执行结果的部分；移动节点位置不需要重建引擎。"""
    nodes = [(n["id"], n["type"], n.get("params", {})) for n in graph.get("nodes", [])]
    return json.dumps([nodes, graph.get("links", [])], ensure_ascii=False, sort_keys=True)


class FlowEngine:
    def __init__(self, graph: dict, services: Services):
        self.graph = copy.deepcopy(graph)
        self.services = services
        self.order = execution_order(self.graph)
        self.problems = validate(self.graph)
        self.nodes: dict[str, Node] = {}
        self.names: dict[str, str] = {}
        for n in self.graph["nodes"]:
            cls = REGISTRY.get(n["type"])
            if cls:
                self.nodes[n["id"]] = cls(n.get("params"))
                self.names[n["id"]] = n.get("name") or cls.title
        services.trim({n.p["model"] for n in self.nodes.values() if n.type == "detect"})
        self.status: dict[str, Status] = {i: Status() for i in self.order}
        self.outputs: dict[str, Output] = {}
        self.last: Snapshot | None = None
        self._ctx: Context | None = None
        self._cursor = 0

    # —— 执行 ——
    def begin(self, result: FrameResult, commit: bool = True, live: bool = False) -> None:
        self._ctx = Context(result, self.services, commit, live)
        self._cursor = 0
        self.outputs = {}
        self.status = {i: Status() for i in self.order}

    @property
    def result(self) -> FrameResult | None:
        return self._ctx.result if self._ctx else None

    @property
    def finished(self) -> bool:
        return self._ctx is None or self._cursor >= len(self.order)

    @property
    def next_node(self) -> str | None:
        return None if self.finished else self.order[self._cursor]

    def step(self) -> str | None:
        """执行下一个节点，返回其 id。"""
        node_id = self._advance()
        self._publish()
        return node_id

    def _publish(self) -> None:
        if self._ctx is not None:
            self.last = Snapshot(dict(self.status), dict(self.outputs), self._ctx.result)

    def _advance(self) -> str | None:
        if self.finished:
            return None
        node_id = self.order[self._cursor]
        self._cursor += 1
        self.status[node_id] = self._execute(node_id)
        if self.status[node_id].state == "error" and self._affects_verdict(node_id):
            self._ctx.failed = True  # type: ignore[union-attr]
        if self.finished:
            self._conclude()
        return node_id

    def run_frame(self, result: FrameResult, commit: bool = True, live: bool = False) -> None:
        self.begin(result, commit, live)
        while not self.finished:
            self._advance()
        self._publish()

    def _execute(self, node_id: str) -> Status:
        ctx, node = self._ctx, self.nodes.get(node_id)
        assert ctx is not None
        if problem := self.problems.get(node_id):
            return Status("error", problem)
        assert node is not None
        inputs: dict[str, Any] = {}
        for port in node.inputs:
            values = []
            for k in self.graph["links"]:
                if k["to"] != node_id or k["in"] != port.key:
                    continue
                if self.status[k["from"]].state != "ok":
                    return Status("skipped", f"上游“{self.names.get(k['from'], '?')}”未完成")
                values.append(self.outputs[k["from"]].data[k["out"]])
            if values:
                inputs[port.key] = values if port.multi else values[0]
        start = time.perf_counter()
        try:
            out = node.run(ctx, inputs)
        except (NodeError, ModelError) as exc:
            return Status("error", str(exc), (time.perf_counter() - start) * 1000)
        except Exception as exc:
            log.exception("流程节点“%s”执行失败", self.names[node_id])
            return Status("error", f"{type(exc).__name__}：{exc}", (time.perf_counter() - start) * 1000)
        self.outputs[node_id] = out
        return Status("ok", out.text, (time.perf_counter() - start) * 1000)

    def _affects_verdict(self, node_id: str) -> bool:
        """存图、写库、通信失败只提示，不改变产品的判定。"""
        node = self.nodes.get(node_id)
        return node is None or node.rank < 2

    def _conclude(self) -> None:
        """有识别或判断节点出错时，结果不可信，不允许给出 OK。"""
        assert self._ctx is not None
        r = self._ctx.result
        bad = [i for i in self.order if self.status[i].state == "error"]
        for i in bad:
            r.messages.append(f"流程节点“{self.names.get(i, '?')}”：{self.status[i].text}")
        if self._ctx.failed and r.verdict is not Verdict.NG and any(n.type in ("condition", "result") for n in self.nodes.values()):
            r.verdict = Verdict.UNKNOWN

    # —— 预览 ——
    def image_before(self, node_id: str) -> np.ndarray | None:
        """节点的输入图像，用于在其上框选区域。"""
        snap = self.last
        if snap is None:
            return None
        for k in self.graph["links"]:
            if k["to"] == node_id and k["in"] == "image" and k["from"] in snap.outputs:
                return snap.outputs[k["from"]].data.get(k["out"])
        return snap.result.frame.image

    def preview(self, node_id: str) -> tuple[np.ndarray | None, dict[str, list]]:
        """节点结果的预览：图像以及需要叠加显示的目标、测量值与文字。"""
        snap, node = self.last, self.nodes.get(node_id)
        out = snap.outputs.get(node_id) if snap else None
        if snap is None or out is None or node is None:
            return self.image_before(node_id), {}
        if node.type == "result":
            r = snap.result
            return r.frame.image, {"objects": r.detections, "values": r.measurements, "texts": r.texts}
        extra = {k: v for k, v in out.data.items() if k in ("objects", "values", "texts")}
        if extra:
            return snap.result.frame.image, extra
        image = out.data.get("image")
        return (image if image is not None else self.image_before(node_id)), {}


# —— 流程文件 ——
def save_flow(path: Path, graph: dict) -> None:
    write_json_atomic(path, {"format": FILE_FORMAT, "type": "visionlab-flow", **graph})


def load_flow(path: Path) -> dict:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise FlowError(f"无法读取流程文件：{exc}") from exc
    if not isinstance(data, dict) or data.get("type") != "visionlab-flow":
        raise FlowError("这不是 VisionLab 流程文件")
    try:
        graph = {"nodes": [{"id": str(n["id"]), "type": n["type"], "x": float(n["x"]), "y": float(n["y"]),
                            "name": n.get("name", ""), "params": n.get("params", {})} for n in data["nodes"]],
                 "links": [{k: str(link[k]) for k in ("from", "out", "to", "in")} for link in data["links"]]}
    except (KeyError, TypeError, ValueError) as exc:
        raise FlowError(f"流程文件内容不完整：{exc}") from exc
    ids = {n["id"] for n in graph["nodes"]}
    if len(ids) != len(graph["nodes"]) or any(k["from"] not in ids or k["to"] not in ids for k in graph["links"]):
        raise FlowError("流程文件中的节点或连线不一致")
    execution_order(graph)
    return graph
