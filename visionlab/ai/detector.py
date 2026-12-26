"""YOLO 推理封装：检测、分割、姿态，PT 与 ONNX，GPU 与 CPU 自动回退。"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..core.env import resolve_device
from ..core.log import log
from ..core.types import Detection

TASK_NAMES = {"detect": "目标检测", "segment": "实例分割", "pose": "姿态估计", "classify": "图像分类", "obb": "旋转框检测"}
SUPPORTED_TASKS = ("detect", "segment", "pose")

def _coco_names() -> dict[str, str]:
    zh = ("人 自行车 汽车 摩托车 飞机 公交车 火车 卡车 船 红绿灯 消防栓 停车标志 停车计时器 长椅 鸟 猫 狗 马 羊 牛 大象 熊 斑马 "
          "长颈鹿 背包 雨伞 手提包 领带 行李箱 飞盘 滑雪板 单板滑雪 运动球 风筝 棒球棒 棒球手套 滑板 冲浪板 网球拍 瓶子 酒杯 "
          "杯子 叉子 刀 勺子 碗 香蕉 苹果 三明治 橙子 西兰花 胡萝卜 热狗 披萨 甜甜圈 蛋糕 椅子 沙发 盆栽 床 餐桌 马桶 电视 "
          "笔记本电脑 鼠标 遥控器 键盘 手机 微波炉 烤箱 烤面包机 水槽 冰箱 书 时钟 花瓶 剪刀 泰迪熊 吹风机 牙刷").split()
    en = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
          "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
          "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
          "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
          "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
          "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
          "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
          "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
          "teddy bear", "hair drier", "toothbrush"]
    return dict(zip(en, zh, strict=True))


COCO_ZH = _coco_names()


@dataclass
class DetectParams:
    conf: float = 0.35
    iou: float = 0.5
    classes: list[int] | None = None  # None 表示全部类别
    roi: tuple[int, int, int, int] | None = None  # x, y, w, h
    imgsz: int = 640
    max_det: int = 300


@dataclass
class ModelInfo:
    path: str
    task: str
    names: dict[int, str] = field(default_factory=dict)
    is_generic: bool = False  # 通用 COCO 预训练模型，不能用于缺陷判定
    end2end: bool = False  # 无 NMS 的端到端模型，IoU 阈值不起作用


class ModelError(RuntimeError):
    pass


class Detector:
    """线程安全的推理器。模型切换与推理互斥。"""

    def __init__(self, prefer: str = "auto", half: bool = True):
        self._lock = threading.RLock()
        self._model = None
        self.info: ModelInfo | None = None
        self.prefer, self.half = prefer, half
        self._device: str | None = None
        self.last_ms = 0.0

    @property
    def device(self) -> str:
        """推理设备。首次读取会加载 PyTorch（可达 10 秒），不得在界面线程中读取，界面用 known_device。"""
        with self._lock:
            if self._device is None:
                self._device = resolve_device(self.prefer)
            return self._device

    @device.setter
    def device(self, value: str) -> None:
        self._device = value

    @property
    def known_device(self) -> str | None:
        """已确定的推理设备；尚未检测时为 None，不会阻塞。"""
        return self._device

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self, path: str | Path) -> ModelInfo:
        """加载模型。失败时保留原模型并抛出 ModelError。"""
        from ultralytics import YOLO

        path = Path(path)
        if not path.exists():
            raise ModelError(f"模型文件不存在：{path}")
        if path.suffix.lower() not in (".pt", ".onnx"):
            raise ModelError("仅支持 .pt 与 .onnx 模型")
        try:
            if path.suffix.lower() == ".onnx":
                self._preload_cuda()
            model = YOLO(str(path), task=self._onnx_task(path))
            if model.task not in SUPPORTED_TASKS:
                raise ModelError(f"暂不支持该任务类型：{TASK_NAMES.get(model.task, model.task)}")
            # 空跑一次：触发权重搬运与 CUDA 初始化，尽早暴露不兼容问题
            size = self._onnx_imgsz(path) or 640
            model.predict(np.zeros((size, size, 3), np.uint8), device=self.device, verbose=False, imgsz=size)
        except ModelError:
            raise
        except Exception as exc:
            raise ModelError(f"模型加载失败：{exc}") from exc
        names = {int(k): str(v) for k, v in model.names.items()}
        generic = [names.get(i) for i in range(len(names))] == list(COCO_ZH) or \
            (model.task == "pose" and list(names.values()) == ["person"])
        end2end = bool(getattr(model.predictor.model, "end2end", False))
        info = ModelInfo(str(path), model.task, names, generic, end2end)
        with self._lock:
            self._model, self.info = model, info
            self._fixed_size = self._onnx_imgsz(path)
        log.info("模型已加载：%s（%s，%d 类，%s）", path.name, TASK_NAMES[info.task], len(names), self.device)
        return info

    @staticmethod
    def _preload_cuda() -> None:
        """让 ONNX Runtime 复用 PyTorch 自带的 CUDA 动态库，无需系统安装 CUDA Toolkit。"""
        import onnxruntime

        if "CUDAExecutionProvider" in onnxruntime.get_available_providers() and hasattr(onnxruntime, "preload_dlls"):
            import torch  # noqa: F401  先导入以便定位动态库

            onnxruntime.preload_dlls()

    @staticmethod
    def _onnx_meta(path: Path) -> tuple[dict, list]:
        import onnxruntime

        session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        return session.get_modelmeta().custom_metadata_map, session.get_inputs()[0].shape

    def _onnx_task(self, path: Path) -> str | None:
        if path.suffix.lower() != ".onnx":
            return None
        return self._onnx_meta(path)[0].get("task", "detect")

    def _onnx_imgsz(self, path: Path) -> int | None:
        """固定输入尺寸的 ONNX 模型必须按导出尺寸推理。"""
        if path.suffix.lower() != ".onnx":
            return None
        side = self._onnx_meta(path)[1][-1]
        return int(side) if isinstance(side, int) else None

    def set_device(self, prefer: str) -> str:
        with self._lock:
            self.prefer = prefer
            device = resolve_device(prefer)
            if device != self.device:
                self.device = device
                if self._model is not None and self.info:
                    self.load(self.info.path)
            return self.device

    def predict(self, image: np.ndarray, params: DetectParams) -> list[Detection]:
        with self._lock:
            if self._model is None:
                raise ModelError("尚未加载模型")
            ox = oy = 0
            view = image
            if params.roi:
                x, y, w, h = (int(v) for v in params.roi)
                x, y = max(0, x), max(0, y)
                view = image[y:y + h, x:x + w]
                if view.size == 0:
                    return []
                ox, oy = x, y
            start = time.perf_counter()
            try:
                result = self._run(view, params)
            except RuntimeError as exc:
                if self.device == "cpu" or "CUDA" not in str(exc).upper():
                    raise
                log.error("GPU 推理失败，已回退到 CPU：%s", exc)
                self.device = "cpu"
                self.load(self.info.path)  # type: ignore[union-attr]
                result = self._run(view, params)
            self.last_ms = (time.perf_counter() - start) * 1000
            return self._convert(result, ox, oy)

    def _run(self, image: np.ndarray, p: DetectParams):
        kwargs = {}
        if self.device != "cpu" and self.half and Path(self.info.path).suffix == ".pt":  # type: ignore[union-attr]
            kwargs["quantize"] = 16  # FP16；旧参数 half 已弃用，每帧都会打印警告
        return self._model.predict(
            np.ascontiguousarray(image), conf=p.conf, iou=p.iou, classes=p.classes, max_det=p.max_det,
            imgsz=self._fixed_size or p.imgsz, device=self.device, verbose=False, **kwargs)[0]

    def _convert(self, result, ox: int, oy: int) -> list[Detection]:
        out: list[Detection] = []
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return out
        xyxy, conf, cls = boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy()
        polygons = result.masks.xy if result.masks is not None else None
        keypoints = result.keypoints.data.cpu().numpy() if result.keypoints is not None else None
        for i in range(len(xyxy)):
            x1, y1, x2, y2 = (float(v) for v in xyxy[i])
            class_id = int(cls[i])
            name = result.names[class_id]
            if self.info and self.info.is_generic:
                name = COCO_ZH.get(name, name)
            det = Detection((x1 + ox, y1 + oy, x2 + ox, y2 + oy), float(conf[i]), class_id, name)
            if polygons is not None and i < len(polygons) and len(polygons[i]) >= 3:
                det.mask = polygons[i] + np.array([ox, oy], np.float32)
            if keypoints is not None and i < len(keypoints):
                kpt = keypoints[i].copy()
                if kpt.shape[1] == 2:
                    kpt = np.hstack([kpt, np.ones((len(kpt), 1), kpt.dtype)])
                kpt[:, 0] += ox
                kpt[:, 1] += oy
                det.keypoints = kpt
            out.append(det)
        return out

    def display_names(self) -> dict[int, str]:
        if not self.info:
            return {}
        if self.info.is_generic:
            return {i: COCO_ZH.get(n, n) for i, n in self.info.names.items()}
        return dict(self.info.names)
