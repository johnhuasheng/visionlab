# VisionLab 开发约定

Windows 桌面 AI 工业视觉检测软件。Python 3.12，PySide6。界面、注释、日志、文档使用简体中文。

## 开始工作前
先读 HANDOFF.md（来龙去脉、用户要求、当前状态、下一步）。
读 PROGRESS.md（现状）、TODO.md（下一步）、ARCHITECTURE.md（结构）。完成后更新它们。

## 不可违反
- 不用静态图冒充实时检测，不用随机数冒充识别结果；没有数据时显示“—”，不填 0。
- 标定无效时只输出 px，不输出毫米。所有长度换算只能通过 `vision.measure.Ruler`。
- 通用预训练模型不得用于缺陷判定（`ModelInfo.is_generic`）。
- 算法没有完成、数据缺失或出错时判 UNKNOWN，不得判 OK。
- 真实 PLC 默认只读；写入开关不保存，每次启动通信都复位。
- 训练只能由用户点击启动。不得改动显卡驱动。
- 合成数据必须标明 DEMO；没有验证过的功能不得写成已验证。

## 约定
- 图像读写走 `core/imgio.py`（中文路径）；路径走 `core/paths.py`；子进程走 `core/proc.py`（兼容 EXE）。
- `core ai vision capture pipeline flow comm data training` 不得导入 `ui`。
- 不在界面线程中推理、读写大文件或等待网络；工作线程只通过 Qt 信号更新界面。
- 屏幕显示与保存图片使用同一份绘制代码 `ui/overlay.py`。
- 图标只用 `ui/icons.py`，颜色只用 `ui/theme.py`。合格/不合格在图表中用蓝/红。

## 命令
- 测试：`python -m pytest`（无显示器环境自动离屏）。自检：`python -m visionlab --self-test`。
- 依赖安装必须带 `--override requirements/overrides.txt`。
