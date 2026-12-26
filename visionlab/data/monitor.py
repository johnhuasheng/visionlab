"""CPU、内存与 GPU 状态采样。读不到的项目为 None，界面显示“—”，不填充假数据。"""

from __future__ import annotations

from dataclasses import dataclass

import psutil


@dataclass
class Sample:
    cpu: float
    memory: float
    memory_gb: float
    gpu: float | None = None
    gpu_temp: float | None = None
    vram: float | None = None
    vram_gb: float | None = None
    vram_total_gb: float | None = None


class Monitor:
    def __init__(self) -> None:
        self._handle = None
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            if pynvml.nvmlDeviceGetCount():
                self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:  # 没有 NVIDIA 驱动
            self._handle = None
        psutil.cpu_percent()

    @property
    def has_gpu(self) -> bool:
        return self._handle is not None

    def sample(self) -> Sample:
        mem = psutil.virtual_memory()
        s = Sample(psutil.cpu_percent(), mem.percent, mem.used / 1024**3)
        if self._handle is not None:
            n = self._nvml
            try:
                s.gpu = float(n.nvmlDeviceGetUtilizationRates(self._handle).gpu)
                s.gpu_temp = float(n.nvmlDeviceGetTemperature(self._handle, n.NVML_TEMPERATURE_GPU))
                info = n.nvmlDeviceGetMemoryInfo(self._handle)
                s.vram_gb, s.vram_total_gb = info.used / 1024**3, info.total / 1024**3
                s.vram = info.used / info.total * 100
            except n.NVMLError:  # 笔记本独显休眠或驱动重置时会短暂失败
                pass
        return s
