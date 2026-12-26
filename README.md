# VisionLab 智能工业视觉检测系统

Windows 桌面软件：图像采集、YOLO 目标检测、缺陷检测、尺寸测量、追踪计数、文字识别、模型训练、流程编辑、PLC 通信与数据统计。

1. 双击 `install.bat` 安装（下载慢时用 `install.bat -Mirror`）
2. 双击 `start.bat` 启动
3. 菜单“文件 → 示例项目”打开示例

文档在 `docs` 文件夹，从《使用说明书》开始。软件内按 F1 也可查看。

> 目前只在没有显卡和相机的云端 Linux 上测试过，Windows 与 RTX 4070 尚待验证，见 `docs/已知问题清单.md`。

检测功能基于 Ultralytics YOLO（AGPL-3.0），闭源或商业分发前请取得其商业许可。
