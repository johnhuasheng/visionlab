"""GPU 环境检查与 yolo11n 单张推理测速。只使用本地文件与临时目录，不训练、不联网。

用法：.venv\\Scripts\\python scripts\\gpu_benchmark.py
"""

from __future__ import annotations

import os
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["YOLO_AUTOINSTALL"] = "false"
TMP = Path(tempfile.mkdtemp(prefix="visionlab_bench_"))
os.environ["VISIONLAB_HOME"] = str(TMP / "home")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main() -> int:
    import torch

    print(f"PyTorch {torch.__version__}　CUDA 可用：{torch.cuda.is_available()}　CUDA {torch.version.cuda}")
    if not torch.cuda.is_available():
        return 1
    print(f"显卡：{torch.cuda.get_device_name(0)}")

    import onnxruntime as ort

    ort.preload_dlls()
    print(f"ONNX Runtime {ort.__version__}　提供程序：{ort.get_available_providers()}")

    from ultralytics import YOLO

    from visionlab.ai.detector import Detector, DetectParams
    from visionlab.demos.synthetic import make_parts

    parts = TMP / "parts"
    make_parts(parts)
    from visionlab.core.imgio import imread

    image = imread(next((parts / "test").glob("*.png")))
    pt = TMP / "yolo11n.pt"
    shutil.copy(ROOT / "models" / "pretrained" / "yolo11n.pt", pt)
    onnx = Path(YOLO(str(pt)).export(format="onnx", imgsz=640, verbose=False))

    # 列出 CUDA 提供程序不等于真正使用：实际建立会话并确认
    session = ort.InferenceSession(str(onnx), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    print(f"ONNX 会话实际使用：{session.get_providers()}")
    ok = session.get_providers()[0] == "CUDAExecutionProvider"

    print(f"测试图：{image.shape[1]}×{image.shape[0]}，输入 640，耗时含预处理、推理与后处理")
    for name, path, prefer, runs in (("PT  GPU 半精度", pt, "auto", 200), ("ONNX GPU", onnx, "auto", 200), ("PT  CPU", pt, "cpu", 30)):
        det = Detector(prefer)
        det.load(path)
        for _ in range(20):
            det.predict(image, DetectParams())
        times = []
        for _ in range(runs):
            start = time.perf_counter()
            det.predict(image, DetectParams())
            times.append((time.perf_counter() - start) * 1000)
        times.sort()
        print(f"{name}（{det.device}）：中位数 {statistics.median(times):.1f} ms，平均 {statistics.fmean(times):.1f} ms，"
              f"P95 {times[int(len(times) * 0.95)]:.1f} ms，{runs} 次")
    print(f"PyTorch 峰值显存：{torch.cuda.max_memory_allocated() / 1024**2:.0f} MB")
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        code = main()
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    sys.exit(code)
