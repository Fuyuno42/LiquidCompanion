# CPU、推理延迟与进程内存

各阶段使用 Linux x86_64、CPython 3.11.18、CPU 版 PyTorch、Qt offscreen。默认桌面启动、动画和推理计时器开启，视觉和云端调用关闭。RSS 包含程序、PyTorch、Qt 及加载的依赖。单个逻辑核完全占用记为 100%。

|版本|采样秒数|单核平均 CPU|最大采样 RSS|原始数据|
|---|---:|---:|---:|---|
|V0.1|30.1|0.97%|291.3 MiB|[CSV](desktop.csv)|
|V0.2|6.0|1.01%|280.6 MiB|[CSV](v0.2-resources.csv)|
|V0.3|5.8|1.73%|282.6 MiB|[CSV](v0.3-resources.csv)|
|V0.4|5.9|2.37%|282.8 MiB|[CSV](v0.4-resources.csv)|
|V0.5|5.8|2.04%|283.9 MiB|[CSV](v0.5-resources.csv)|
|V0.6|6.2|2.10%|283.9 MiB|[CSV](v0.6-resources.csv)|

V0.1 采样约半分钟，后续各阶段每 0.5 秒采样一次，共 12 次。主机负载与依赖版本可造成波动，不能将表中差值视为各模块独立开销。

1080p OpenCV/PCA + LTC：P50 7.30 ms，P95 9.47 ms，平均 CPU 8.73 ms/帧，最大采样 RSS 278.4 MiB。 这一专项使用 120 张合成 BGRA 帧，排除前十次预热和生成测试图像的耗时。包含视觉描述、投影分类与真实神经推理，未计入 Windows MSS 显存复制和桌面合成。[逐帧数据](vision-1080p.csv)

增量训练的 CPU 时间、RSS 和接受/拒绝更新详见 [四组对照](v06-comparison.md)。在线 GUI 调试面板可查看当前机器的推理延迟及资源压力。低配笔记本长期内存和电耗需要 Windows 11 实机测量。
