# VisionLab 交接说明

## 1. 项目是什么
用户要求从零独立开发完整的 Windows 桌面软件 VisionLab（智能工业视觉检测系统），目标机就是本机：联想 Y7000P IRX9、RTX 4070 Laptop 8 GB、Windows 11。要求直接开发，不要只给方案。用户使用简体中文。

需求范围：
1. 技术：Python、PySide6、PyTorch、OpenCV、Ultralytics YOLO、ONNX Runtime、NumPy、PaddleOCR、SQLite、PyQtGraph、PyModbus；自动检测 CUDA，CPU 自动回退，独立虚拟环境。
2. 界面：深灰加蓝色强调色，支持浅色；面板可停靠、折叠、缩放；全屏检测；全简体中文；高 DPI；矢量图标；像成熟的工业软件，避免廉价的 AI 生成感。
3. 采集：笔记本与 USB 摄像头、图片、视频、文件夹、RTSP；拍照录像、逐帧、对比、断开处理；采集、推理、界面分线程。
4. AI 检测：检测、分割、姿态自动切换；自定义模型、置信度、IoU、类别、ROI、FPS 与耗时。
5. 缺陷检测：划痕、裂纹、缺角、污渍、破损、缺件、装配错误、颜色与尺寸异常；传统算法加深度学习；OK / NG / UNKNOWN；自动保存 NG 图片。
6. 测量：标定、畸变校正、参考物、透视、长宽、直径、面积、周长、距离、角度、公差。
7. 追踪计数：唯一编号、轨迹、计数线与区域、双向、抑制重复、速度、导出。
8. OCR：中英文、数字、标签、序列号、日期、条码、二维码；框选、正则、比对、导出 Excel。
9. 训练中心：数据集、标注、AI 辅助标注、划分、增强、显存自适应、断点续训、曲线、评估、导出 PT 与 ONNX。
10. 流程编辑器：17 种节点，单步与连续运行、预览、保存、错误高亮、耗时。
11. 通信：Modbus TCP、虚拟 PLC、寄存器映射、断线重连；预留西门子 S7；虚拟传送带分拣联动。
12. 统计：全部来自真实记录；导出 Excel、CSV、PDF、标注图片。
13. 项目管理与至少三个示例项目。
14. 交付：源码、一键安装、一键启动、EXE 打包脚本、使用说明书、开发文档、训练教程、测试报告、已知问题清单。

用户原话中的硬性要求：
- “禁止使用静态图片冒充实时检测。禁止使用随机数据冒充模型识别结果。禁止制作只有界面没有实际功能的空壳软件。禁止将未实现的功能标记为已经完成。”
- “未完成有效标定时不得输出虚假的毫米测量结果。”
- “通用预训练模型不能直接冒充工业缺陷检测模型。”
- “不得擅自卸载或覆盖系统已有的显卡驱动。”
- “不要未经用户选择就自动开始长时间GPU训练。”
- “真实设备写入默认关闭，只有用户明确配置并启用后才允许发送控制数据。”
- “不要每完成一个小任务就停下来询问我。不要只停留在规划阶段。不要因为项目规模较大就擅自削减核心功能。”
- 普通技术问题自行解决；上下文将尽时先保存进度、当前问题和下一步。

## 2. 来龙去脉
- 2026-12-22：电脑离线，先在没有显卡和相机的 Linux 云主机上写完六个阶段的代码、测试和文档。云端 81 项自动化测试通过，Linux 上 PyInstaller 打包自检通过。
- 同日：云端验证了 PaddleOCR（CPU），模型源改为优先百度官方存储；新增 `python -m visionlab --download-ocr`。
- 2026-12-22 晚：连上本机，发现并修复 `scripts\install.ps1` 的 Get-Gpu 在 PowerShell 5.1 下误报没有显卡。
- 2026-12-23：全部移到本机 Claude Code 继续，本文件夹成为唯一主副本。

## 3. 当前状态
更新：2026-12-26。以下只写本机实际核实的结果，12-23 的日志在 `logs-install`。

| 步骤 | 结果 |
|---|---|
| 安装 `install.bat -Dev` | 完成，PyTorch 2.14.1+cu126，含 PaddleOCR 模型下载（用 PaddleOCR 实际识别未验证） |
| 自检 `--self-test` | 5 项通过 |
| pytest（共 88 项） | 2026-12-26 分组运行，88 项均通过；test_ui 与其他测试同时运行时有超时失败，单独运行 18 项通过，见“未解决” |
| 启动到窗口显示（离屏计时） | 由约 23 秒降到 6～11 秒；到模型就绪仍约 30 秒，改为后台进行 |
| CUDA 与 ONNX Runtime GPU | 可用，会话实际使用 CUDAExecutionProvider |
| yolo11n 单张耗时（640，含前后处理） | PT GPU 半精度中位数 6.6 ms；ONNX GPU 7.9 ms；PT CPU 24.7 ms（`scripts\gpu_benchmark.py`） |
| GPU 训练 | 仅界面测试中 1 轮小规模训练通过；停止与续训只在 CPU 上测过 |
| `start.bat` 启动 | 正常，150% 缩放，错误日志为空；100%、125% 未验证 |
| `build_exe.bat` | 成功，`dist\VisionLab` 约 4.69 GB；控制台版 EXE 自检 5 项通过；窗口版 VisionLab.exe 未单独启动。**此 EXE 打包于 2026-12-23，不含 12-26 的修复** |
| 摄像头、RTSP、真实 PLC、长时间运行 | 未验证 |

本机修复：
- `scripts\install.ps1`：PowerShell 5.1 下误报没有显卡。
- `visionlab\training\train_worker.py`：Windows 上训练卡死。线程阻塞读取标准输入时，其他线程加载 DLL 会被锁住；改为先用 PeekNamedPipe 查询再读取。不要改回阻塞读取。
- `visionlab\ai\detector.py`：弃用参数 half 换成 quantize=16。
- `tests\test_pipeline.py`：离屏测试手动载入微软雅黑。
- `visionlab\ui\session.py`（12-26）：开始检测后立即播放图片时，停留的第一张图片可能漏检、漏记，这就是流程连续运行测试不稳定的原因。推理线程改为先补上停留的图片再处理新图片。`_include_current` 必须在 `analyzing` 之前设置，不要调换。
- `visionlab\ui\main_window.py`（12-26）：批量检测先关闭原来源再开始，避免把原来停留的图片多记一条。
- `visionlab\ui\docks.py`（12-26）：性能监控栏按宽度切换四种排法，文字不再截断；最窄时不画曲线。

- 启动（12-26）：显卡检测与 PyTorch 加载移到后台线程（`Session.warm_up`）。界面线程只能读 `detector.known_device`，不得读 `detector.device`；`_ready` 之前推理线程会等待，不丢图片。
- 批量检测（12-26）：原来读完图片 0.6 秒后就统计，处理慢时会丢掉最后一两张；改为等 `FrameSlot.idle` 后再统计。

未解决：
- 全新安装首次启动时，在界面线程生成示例数据，窗口会停顿约 15～24 秒（`demos/synthetic.py`），之后不再出现。
- `test_conveyor_sorting_matches_truth` 在电脑繁忙时 40 秒超时 1 次（完成 14/24）；随后新旧代码对照均为 24/24，约 15 秒，单独重跑通过。
- `test_train_page_runs_real_training` 在四组测试同时运行时失败 1 次：`DataLoader worker exited unexpectedly`。推测是内存不足（测试刚结束时系统可用提交内存只剩 2.4 GB），未证实；若单独运行时再出现，需要排查。

## 4. 关键决定，不要随意推翻
- onnxruntime-gpu 固定 1.26.0：1.27 起默认按 CUDA 13 构建，与 cu126 版 PyTorch 不匹配。
- 默认 YOLO11：YOLO26 没有 NMS，IoU 阈值不起作用。
- opencv 只装 contrib 4.10.0.84，安装必须带 `--override requirements/overrides.txt`。
- PaddleOCR 在独立进程用 CPU 运行，RapidOCR 作离线备用；训练在独立进程。
- UNKNOWN 对 PLC 按 NG 输出；真实写入开关不保存，每次启动通信都复位。
- 统计图合格用蓝色、不合格用红色，照顾色觉障碍。
- YOLO 为 AGPL-3.0 许可，闭源或商业分发前需取得商业许可。

## 5. 下一步
1. 重新运行 `build_exe.bat`（现有 EXE 不含 12-26 的修复），再启动窗口版 EXE；检查 100%、125% 缩放。
2. 验证 PaddleOCR 在 Windows 上的实际识别。
3. 用户在场并同意时，测试摄像头（示例1）。
4. 用户点击启动后，在 GPU 上做几轮合成数据训练，检查显存、停止、续训。
5. 连续运行数小时，观察内存。
6. 需要用户提供：真实产品图片（训练缺陷模型）、真实 PLC（联调）。

每步完成后更新本文件、PROGRESS.md、TODO.md 与测试报告。没有验证的写“未验证”。

## 6. 注意
- 桌面上另有一份旧的 VisionLab 文件夹和压缩包，没有安装脚本修复，不要用它。
- 不要同时运行 test_ui 与 test_training：两者都会启动真实训练，占用内存很大。
- 不改显卡驱动；删除用户文件前先征得同意；提交或上传到网上前先征得同意。
- 其他文档：ARCHITECTURE.md（结构）、CLAUDE.md（约定）、docs\开发文档.md（扩展方法）、docs\已知问题清单.md。
