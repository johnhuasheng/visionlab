# 架构

    采集线程 ─► FrameSlot ─► 推理线程（Runner）─► latest ─► 界面定时器
    (capture)   实时：只留最新   │
                文件：逐帧等待   ├─► ResultRecorder ─► SQLite + 存图线程
                                 └─► PlcService 队列 ─► 通信线程 ─► Modbus TCP

训练与 PaddleOCR 在独立进程中运行，崩溃或显存问题不影响主程序。

| 包 | 职责 |
|---|---|
| core | 数据类型、路径、设置、日志、图像读写、环境检测、子进程 |
| capture | 图像来源（相机、RTSP、视频、图片）、采集线程、录像 |
| vision | 传统算法、标定、测量、缺陷对比 |
| ai | YOLO 推理、ByteTrack 追踪计数、OCR |
| pipeline | 检测方案、执行器 Runner、结果记录 |
| flow | 流程节点、引擎、示例流程 |
| comm | 寄存器映射、驱动（Modbus / S7 预留）、虚拟 PLC、通信服务 |
| data | 数据库、导出、性能采样 |
| training | 数据集、训练任务与子进程 |
| project, demos | 项目文件、合成示例 |
| ui | 主窗口、面板、页面、绘制。唯一依赖 Qt Widgets 的包 |

## 关键决定

1. **统一结果**：所有模式输出 `FrameResult`，界面、数据库、通信都只读它。
2. **三态判定**：OK / NG / UNKNOWN。`merge_verdicts` 中 NG 优先，其次 UNKNOWN；空列表为 UNKNOWN。向 PLC 输出时 UNKNOWN 走 NG 信号。
3. **计数按过线事件记录**：追踪模式不逐帧写库，每个工件过线时记录一次。
4. **流程引擎**：拓扑排序，同层按 rank 执行，保证结果汇总后再写库与通信。每帧结束后发布只读快照，界面不与推理线程争用数据。
5. **虚拟 PLC 是真实的 TCP 服务**：软件连接它与连接真实 PLC 走同一条代码路径，分拣动作由它收到的寄存器写入驱动。
6. **结果序号最后写入**：PLC 以序号变化为准，不会读到写了一半的数据。
