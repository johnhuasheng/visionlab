# 工业视觉检测 · VisionLab

在 Windows 桌面搭建图像采集、缺陷检测、测量、OCR 与追踪计数流程，附模型训练教程、示例数据和 PLC 通信模块。

[手机与电脑浏览](https://johnhuasheng.github.io/project-gallery/visionlab/) · [作品目录](https://johnhuasheng.github.io/project-gallery/)

## 从这里开始

- [使用说明](https://github.com/johnhuasheng/visionlab/blob/main/docs/%E4%BD%BF%E7%94%A8%E8%AF%B4%E6%98%8E%E4%B9%A6.md)
- [模型训练](https://github.com/johnhuasheng/visionlab/blob/main/docs/%E6%A8%A1%E5%9E%8B%E8%AE%AD%E7%BB%83%E6%95%99%E7%A8%8B.md)
- [已知问题](https://github.com/johnhuasheng/visionlab/blob/main/docs/%E5%B7%B2%E7%9F%A5%E9%97%AE%E9%A2%98%E6%B8%85%E5%8D%95.md)

手机可阅读说明并查看项目资料。完整功能需要在电脑上安装依赖或连接相应设备。

[MIT 许可](./LICENSE) · MIT 仅适用于 johnhuasheng 有权许可的原创程序代码。第三方代码、教程与示例、课程文档、数据、模型、硬件设计、字体和影音图片均保留各自权利及原许可。

---

## 原项目文档

# VisionLab 智能工业视觉检测系统

Windows 桌面软件：图像采集、YOLO 目标检测、缺陷检测、尺寸测量、追踪计数、文字识别、模型训练、流程编辑、PLC 通信与数据统计。

1. 双击 `install.bat` 安装（下载慢时用 `install.bat -Mirror`）
2. 双击 `start.bat` 启动
3. 菜单“文件 → 示例项目”打开示例

文档在 `docs` 文件夹，从《使用说明书》开始。软件内按 F1 也可查看。

> 目前只在没有显卡和相机的云端 Linux 上测试过，Windows 与 RTX 4070 尚待验证，见 `docs/已知问题清单.md`。

检测功能基于 Ultralytics YOLO（AGPL-3.0），闭源或商业分发前请取得其商业许可。
