"""训练工作进程：训练、评估、导出。

标准输出逐行输出 JSON 事件（以 @VL 开头），其余内容视为普通日志。
标准输入收到 stop 时，在当前批次结束后停止；last.pt 保留优化器状态，可断点续训。
"""

from __future__ import annotations

import gc
import json
import os
import sys
import threading
import time
from pathlib import Path

PREFIX = "@VL"


class StopTraining(Exception):
    pass


def emit(kind: str, **data) -> None:
    # 进度条不带换行，先换行以保证事件独占一行
    print("\n" + PREFIX + json.dumps({"event": kind, **data}, ensure_ascii=False), flush=True)


def _gpu_gb() -> float | None:
    import torch

    return torch.cuda.memory_reserved() / 1024**3 if torch.cuda.is_available() else None


def _num(value) -> float | None:
    value = float(value)
    return value if value == value and abs(value) != float("inf") else None


def _callbacks(model, stop: threading.Event, epochs: int) -> None:
    last = [0.0]
    started = [time.time()]

    def batch_end(trainer) -> None:
        if stop.is_set():
            raise StopTraining
        trainer._vl_batch = getattr(trainer, "_vl_batch", 0) + 1
        now = time.time()
        if now - last[0] > 0.4:
            last[0] = now
            emit("batch", epoch=trainer.epoch + 1, batch=trainer._vl_batch, batches=len(trainer.train_loader), epochs=epochs,
                 gpu_gb=_gpu_gb())

    def epoch_start(trainer) -> None:
        trainer._vl_batch = 0
        trainer._vl_open = True

    def epoch_end(trainer) -> None:
        """每轮验证后触发。训练结束后的最终评估也会触发一次，它不是新的一轮，须跳过。"""
        if not getattr(trainer, "_vl_open", False):
            return
        trainer._vl_open = False
        losses = trainer.label_loss_items(trainer.tloss, prefix="train")
        m = trainer.metrics or {}
        get = lambda k: _num(m[k]) if k in m else None  # noqa: E731
        emit("epoch", epoch=trainer.epoch + 1, epochs=epochs,
             losses={k.split("/")[-1]: _num(v) for k, v in losses.items()},
             val_losses={k.split("/")[-1]: _num(v) for k, v in m.items() if k.startswith("val/")},
             precision=get("metrics/precision(B)"), recall=get("metrics/recall(B)"), map50=get("metrics/mAP50(B)"),
             map=get("metrics/mAP50-95(B)"), lr=_num(next(iter(trainer.lr.values()), 0.0)), gpu_gb=_gpu_gb(),
             seconds=time.time() - started[0])

    model.add_callback("on_train_batch_end", batch_end)
    model.add_callback("on_train_epoch_start", epoch_start)
    model.add_callback("on_fit_epoch_end", epoch_end)


def _is_oom(exc: Exception) -> bool:
    return "out of memory" in str(exc).lower()


def train(cfg: dict, stop: threading.Event) -> int:
    import torch
    from ultralytics import YOLO

    run = Path(cfg["run_dir"])
    use_gpu = cfg.get("device", "auto") != "cpu" and torch.cuda.is_available()
    device = 0 if use_gpu else "cpu"
    batch = int(cfg["batch"])
    resume = cfg.get("resume", False)
    emit("start", device="GPU" if use_gpu else "CPU", gpu=torch.cuda.get_device_name(0) if use_gpu else "", batch=batch,
         epochs=cfg["epochs"], resume=resume)
    while True:
        model = YOLO(str(run / "weights" / "last.pt") if resume else cfg["model"])
        _callbacks(model, stop, cfg["epochs"])
        try:
            if resume:
                model.train(resume=True, batch=batch, device=device)
            else:
                model.train(data=cfg["data"], epochs=cfg["epochs"], batch=batch, imgsz=cfg["imgsz"], lr0=cfg["lr0"],
                            optimizer=cfg.get("optimizer", "SGD"), patience=cfg.get("patience", 50), device=device,
                            workers=cfg.get("workers", 2), project=str(run.parent), name=run.name, exist_ok=True, plots=False,
                            seed=cfg.get("seed", 0), **cfg.get("augment", {}))
            break
        except StopTraining:
            emit("stopped", resumable=(run / "weights" / "last.pt").exists())
            return 0
        except RuntimeError as exc:
            if not _is_oom(exc) or batch <= 1:
                raise
            batch = max(1, batch // 2)
            emit("oom", batch=batch)
            # 已完成的轮次不重来
            resume = (run / "weights" / "last.pt").exists()
        del model
        gc.collect()
        torch.cuda.empty_cache()
    best = run / "weights" / "best.pt"
    emit("done", best=str(best), metrics=_metrics(model.trainer.validator.metrics))
    return 0


def _metrics(m) -> dict:
    box = m.box
    names = m.names
    out = {"precision": _num(box.mp), "recall": _num(box.mr), "map50": _num(box.map50), "map": _num(box.map), "per_class": []}
    for i, c in enumerate(box.ap_class_index):
        p, r, ap50, ap = box.class_result(i)
        out["per_class"].append({"name": names[int(c)], "precision": _num(p), "recall": _num(r), "map50": _num(ap50), "map": _num(ap)})
    return out


def evaluate(cfg: dict) -> int:
    import torch
    from ultralytics import YOLO

    model = YOLO(cfg["model"])
    device = 0 if cfg.get("device", "auto") != "cpu" and torch.cuda.is_available() else "cpu"
    m = model.val(data=cfg["data"], split=cfg["split"], imgsz=cfg["imgsz"], device=device, plots=False, batch=cfg.get("batch", 8),
                  workers=0, project=cfg["run_dir"], name="val", exist_ok=True)
    result = _metrics(m)
    result["speed_ms"] = _num(m.speed["inference"])
    emit("evaluated", split=cfg["split"], metrics=result)
    return 0


def export(cfg: dict) -> int:
    from ultralytics import YOLO

    file = YOLO(cfg["model"]).export(format="onnx", imgsz=cfg["imgsz"], simplify=True, dynamic=False, opset=17, device="cpu")
    emit("exported", path=str(file))
    return 0


def _listen(stop: threading.Event) -> None:
    """收到 stop 时停止；主程序退出时管道关闭，训练随之停止并保留断点。"""
    if sys.platform == "win32":
        _listen_windows(stop)
    else:
        for line in sys.stdin:
            if line.strip() == "stop":
                break
    stop.set()


def _listen_windows(stop: threading.Event) -> None:
    """Windows 上不能阻塞读取标准输入：读取期间句柄被锁住，其他线程加载 DLL（如 import numpy）会一直卡住。
    因此先查询管道中是否有数据，有数据才读取。"""
    import ctypes
    import msvcrt
    from ctypes import wintypes

    peek = ctypes.WinDLL("kernel32", use_last_error=True).PeekNamedPipe
    peek.argtypes = [wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD, wintypes.LPDWORD, wintypes.LPDWORD, wintypes.LPDWORD]
    peek.restype = wintypes.BOOL
    fd = sys.stdin.fileno()
    handle, available, data = msvcrt.get_osfhandle(fd), wintypes.DWORD(), b""
    while not stop.is_set():
        if not peek(handle, None, 0, None, ctypes.byref(available), None):
            return  # 管道已关闭
        if available.value:
            data += os.read(fd, available.value)
            if b"stop" in data.split():
                return
        else:
            time.sleep(0.1)


def main(args: list[str]) -> int:
    os.environ["YOLO_AUTOINSTALL"] = "false"  # 训练过程中不得自行安装依赖
    stop = threading.Event()

    try:
        cfg = json.loads(Path(args[0]).read_text(encoding="utf-8"))
        if cfg["action"] == "train":
            threading.Thread(target=_listen, args=(stop,), daemon=True).start()
            return train(cfg, stop)
        return {"evaluate": evaluate, "export": export}[cfg["action"]](cfg)
    except Exception as exc:
        import traceback

        traceback.print_exc()
        emit("error", message=f"{type(exc).__name__}: {exc}")
        return 1
