# 桌面进程采样

Linux x86_64，Qt 平台为 offscreen，默认 LTC、动画与推理计时器开启，调试面板关闭。测量启动后的 30.1 秒，每秒按 psutil 进程指标采样一次。CPU 百分比以一个逻辑核为 100%。

- 平均 CPU 占用 0.97%
- 最大采样 RSS 291.3 MiB

Linux 无头结果未覆盖 Windows 输入消息、桌面合成、真实电源策略和长期内存趋势。测量包含 Python、PyTorch 与 Qt。详见 [原始数据](desktop.csv)。
