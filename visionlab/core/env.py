"""运行环境检测与推理设备选择。"""

from __future__ import annotations

import platform
from dataclasses import dataclass, field


@dataclass
class EnvInfo:
    python: str = ""
    os: str = ""
    torch: str = ""
    cuda_available: bool = False
    cuda_version: str = ""
    gpu_name: str = ""
    gpu_memory_gb: float = 0.0
    driver: str = ""
    onnx_providers: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _driver() -> tuple[str, str]:
    """不依赖 torch，直接通过 NVML 读取显卡名与驱动版本。"""
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            if pynvml.nvmlDeviceGetCount() == 0:
                return "", ""
            name = pynvml.nvmlDeviceGetName(pynvml.nvmlDeviceGetHandleByIndex(0))
            driver = pynvml.nvmlSystemGetDriverVersion()
            dec = lambda v: v.decode() if isinstance(v, bytes) else str(v)  # noqa: E731
            return dec(name), dec(driver)
        finally:
            pynvml.nvmlShutdown()
    except Exception:  # NVML 在没有 NVIDIA 驱动的机器上必然失败，属于正常情况
        return "", ""


def detect() -> EnvInfo:
    info = EnvInfo(python=platform.python_version(), os=f"{platform.system()} {platform.release()}")
    info.gpu_name, info.driver = _driver()
    try:
        import torch

        info.torch = torch.__version__
        info.cuda_available = torch.cuda.is_available()
        info.cuda_version = torch.version.cuda or ""
        if info.cuda_available:
            prop = torch.cuda.get_device_properties(0)
            info.gpu_name, info.gpu_memory_gb = prop.name, prop.total_memory / 1024**3
        elif info.gpu_name:
            info.notes.append("检测到 NVIDIA 显卡，但当前 PyTorch 无法使用 CUDA。请确认安装的是 CUDA 版 PyTorch。")
        else:
            info.notes.append("未检测到可用的 NVIDIA GPU，将使用 CPU。")
    except (ImportError, OSError) as exc:
        info.notes.append(f"PyTorch 无法加载：{exc}")
    try:
        import onnxruntime

        info.onnx_providers = onnxruntime.get_available_providers()
    except (ImportError, OSError) as exc:
        info.notes.append(f"ONNX Runtime 无法加载：{exc}")
    return info


def resolve_device(prefer: str = "auto") -> str:
    """返回 'cuda:0' 或 'cpu'。请求 GPU 但不可用时回退到 CPU。"""
    if prefer == "cpu":
        return "cpu"
    try:
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except (ImportError, OSError):
        return "cpu"


def suggest_batch(imgsz: int, scale: str = "n") -> int:
    """按空闲显存给出训练 batch 建议；仅为起始值，训练时仍可能自动下调。"""
    try:
        import torch

        if not torch.cuda.is_available():
            return 4
        free, _total = torch.cuda.mem_get_info(0)
    except (ImportError, OSError):
        return 4
    # 640 输入时每张图的经验显存占用（GB）
    per_image = {"n": 0.16, "s": 0.28, "m": 0.55, "l": 0.75, "x": 1.1}.get(scale, 0.3)
    batch = int(free / 1024**3 * 0.7 / (per_image * (imgsz / 640) ** 2))
    for candidate in (64, 48, 32, 24, 16, 12, 8, 4, 2):
        if batch >= candidate:
            return candidate
    return 1
