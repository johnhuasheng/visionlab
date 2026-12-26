# PyInstaller 打包配置（文件夹模式）。由 build_exe.bat 调用。
import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules, copy_metadata

ROOT = Path(SPECPATH).parent
WITH_PADDLE = os.environ.get("VISIONLAB_WITH_PADDLE") == "1"

datas = [(str(ROOT / "models"), "models"), (str(ROOT / "docs"), "docs")]
binaries, hidden = [], collect_submodules("visionlab")
datas += collect_data_files("ultralytics")
for name in ("rapidocr", "lap", "onnxruntime", "zxingcpp", *(("paddle", "paddleocr", "paddlex") if WITH_PADDLE else ())):
    d, b, h = collect_all(name)
    datas += d
    binaries += b
    hidden += h
hidden += collect_submodules("ultralytics", filter=lambda n: not n.startswith("ultralytics.solutions"))
hidden += ["pynvml", "onnx", "onnxslim"]
for name in ("ultralytics", "torch", "torchvision", "onnx", "onnxslim", "numpy"):  # 运行时会读取版本信息
    datas += copy_metadata(name)
if WITH_PADDLE:
    datas += copy_metadata("paddlex", recursive=True)

excludes = ["tkinter", "PyQt5", "PyQt6", "PySide2", "IPython", "jupyter", "pytest", "tensorboard",
            "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtQml", "PySide6.QtQuick", "PySide6.Qt3DCore"]
if not WITH_PADDLE:
    excludes += ["paddle", "paddleocr", "paddlex", "modelscope"]

a = Analysis([str(ROOT / "packaging" / "entry.py")], pathex=[str(ROOT)], datas=datas, binaries=binaries, hiddenimports=hidden,
             excludes=excludes, noarchive=False)
pyz = PYZ(a.pure)
icon = str(ROOT / "packaging" / "visionlab.ico")
options = dict(exclude_binaries=True, icon=icon, upx=False)
app = EXE(pyz, a.scripts, name="VisionLab", console=False, **options)
debug = EXE(pyz, a.scripts, name="VisionLab-console", console=True, **options)  # 用于自检与查看输出
COLLECT(app, debug, a.binaries, a.datas, name="VisionLab", upx=False)
