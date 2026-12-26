"""程序入口。--worker 用于在独立进程中运行训练与 OCR，--self-test 用于安装与打包后的检查。"""

from __future__ import annotations

import multiprocessing
import sys


def main() -> int:
    multiprocessing.freeze_support()
    if len(sys.argv) > 2 and sys.argv[1] == "--worker":
        name, args = sys.argv[2], sys.argv[3:]
        if name == "train":
            from visionlab.training.train_worker import main as worker
        elif name == "ocr":
            from visionlab.ai.ocr_worker import main as worker
        else:
            print(f"未知的工作进程：{name}", file=sys.stderr)
            return 2
        return worker(args)
    if "--self-test" in sys.argv:
        from visionlab.selftest import main as selftest

        return selftest()
    if "--download-ocr" in sys.argv:
        from visionlab.ai.ocr import OcrError, PaddleEngine

        try:
            PaddleEngine(timeout=1800).close()
        except OcrError as exc:
            print(f"PaddleOCR 不可用：{exc}", file=sys.stderr)
            return 1
        print("PaddleOCR 模型已就绪")
        return 0
    from visionlab.app import run

    return run(sys.argv)


if __name__ == "__main__":
    sys.exit(main())
