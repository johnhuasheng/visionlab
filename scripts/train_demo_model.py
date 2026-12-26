"""用合成示例数据训练演示用缺陷模型，经由与界面相同的训练流程。

用法：python scripts/train_demo_model.py --epochs 30 --imgsz 512
产物只用于演示，不能用于真实产品。
"""

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from visionlab.core import paths  # noqa: E402
from visionlab.training import jobs  # noqa: E402
from visionlab.training.dataset import make_demo_dataset  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--count", type=int, default=240)
    args = parser.parse_args()
    dataset = make_demo_dataset(args.count)

    def show(e: dict) -> None:
        if e["event"] == "epoch":
            print(f"第 {e['epoch']}/{e['epochs']} 轮  P {e['precision']:.3f}  R {e['recall']:.3f}  mAP50 {e['map50']:.3f}  "
                  f"mAP50-95 {e['map']:.3f}  {e['seconds']:.0f}s", flush=True)
        elif e["event"] in ("start", "error", "oom"):
            print(e, flush=True)

    job = jobs.start_training(dataset, {"model": "yolo11n.pt", "epochs": args.epochs, "batch": args.batch, "imgsz": args.imgsz,
                                        "lr0": 0.01, "workers": 2}, show)
    job.wait()
    if job.final["event"] != "done":
        return 1
    model = jobs.register_model(job.run_dir, job.final["metrics"], "示例缺陷模型_合成数据")
    target = paths.bundled_models_dir() / "demo"
    shutil.copytree(model.parent, target, dirs_exist_ok=True)
    print("已保存：", target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
