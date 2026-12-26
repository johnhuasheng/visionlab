"""安装与打包后的自检：每一项都真实执行一次，在临时目录中进行，不影响用户数据。"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from collections.abc import Callable


def main() -> int:
    if sys.stdout is not None:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    os.environ["VISIONLAB_HOME"] = tempfile.mkdtemp(prefix="visionlab_selftest_")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    failed: list[str] = []

    def check(name: str, fn: Callable[[], str]) -> None:
        start = time.perf_counter()
        try:
            text = fn()
        except Exception as exc:
            failed.append(name)
            print(f"[失败] {name}：{type(exc).__name__}: {exc}", flush=True)
        else:
            print(f"[通过] {name}：{text}（{time.perf_counter() - start:.1f} 秒）", flush=True)

    from .core import env, paths
    from .core.imgio import imread, list_images

    info = env.detect()
    print(f"系统 {info.os}　Python {info.python}　PyTorch {info.torch}")
    print(f"显卡 {info.gpu_name or '未检测到'}　驱动 {info.driver or '—'}　CUDA {'可用 ' + info.cuda_version if info.cuda_available else '不可用'}")
    print(f"ONNX Runtime 执行设备：{'、'.join(info.onnx_providers)}")
    for note in info.notes:
        print(f"提示：{note}")

    def yolo() -> str:
        from .ai.detector import Detector, DetectParams
        from .demos.synthetic import make_parts

        folder = paths.sub("selftest") / "零件"
        make_parts(folder)
        model = next((paths.bundled_models_dir() / "demo").glob("*.pt"))
        det = Detector()
        det.load(model)
        found = det.predict(imread(folder / "test" / "scratch.png"), DetectParams())  # type: ignore[arg-type]
        assert any(d.label == "划痕" for d in found), "示例模型没有检出划痕"
        return f"{det.device}，单张 {det.last_ms:.0f} ms"

    def ocr() -> str:
        from .ai.ocr import OcrParams, OcrService, run_ocr
        from .demos.synthetic import label_image

        service = OcrService("rapid")
        texts, _ = run_ocr(service, label_image(), OcrParams())
        service.close()
        assert any("VL20261222A7" in t.text for t in texts), [t.text for t in texts]
        return f"识别到 {len(texts)} 项文字与条码"

    def plc() -> str:
        from .comm.service import PlcConfig, PlcService
        from .core.types import Verdict

        service = PlcService()
        error = service.start(PlcConfig(mode="virtual", virtual_port=15020))
        assert not error, error
        service.submit(Verdict.OK)
        end = time.time() + 5
        while service.sent < 1 and time.time() < end:
            time.sleep(0.02)
        value = service.virtual.value("ok_count") if service.virtual else 0
        service.stop()
        assert value == 1
        return "虚拟 PLC 收到检测结果"

    def worker() -> str:
        import json

        from .core import proc
        from .training.train_worker import PREFIX

        p = proc.popen(proc.worker_command("train", "missing.json"), stdin=-3, stdout=-1, stderr=-2, text=True, encoding="utf-8")
        out = p.communicate(timeout=120)[0]
        line = next((x for x in out.splitlines() if x.startswith(PREFIX)), "")
        assert line and json.loads(line[len(PREFIX):])["event"] == "error", out[-400:]
        return "训练进程可以启动"

    def ui() -> str:
        from PySide6.QtCore import QEventLoop, QTimer
        from PySide6.QtWidgets import QApplication

        from .core.settings import Settings
        from .data.database import Database, Query
        from .ui import theme
        from .ui.main_window import MainWindow

        app = QApplication.instance() or QApplication([])
        theme.apply(app, "dark")  # type: ignore[arg-type]
        win = MainWindow(Settings(), Database())
        win.show()
        win.open_demo("parts")
        folder = str(paths.demo_dir() / "parts" / "test")
        win.batch_summary = ""
        win.run_batch(folder)
        end = time.time() + 60
        while not win.batch_summary and time.time() < end:
            loop = QEventLoop()
            QTimer.singleShot(50, loop.quit)
            loop.exec()
        s = win.session.db.summary(Query())
        for name in win.page_factories:
            win.show_page(name)
        win.close()
        assert s["total"] == len(list_images(folder)) and s["ok"] == 3, s
        return f"批量检测 {s['total']} 张：OK {s['ok']}，NG {s['ng']}"

    for name, fn in (("AI 检测", yolo), ("文字识别", ocr), ("PLC 通信", plc), ("训练进程", worker), ("主界面与批量检测", ui)):
        check(name, fn)
    print("自检未通过：" + "、".join(failed) if failed else "自检全部通过")
    return 1 if failed else 0
