# LiquidCompanion V0.1

一个可以离线运行的 Windows 11 桌宠。程序绘制的小猫会根据桌面活动观察、探头、打盹或招手。驱动它的是 `ncps.torch.LTCCell`：32 个液态神经元保留上一时间步的隐藏状态，根据实际经过的秒数更新。仓库自带训练权重，第一次启动即可推理。

![六种合成环境下，默认模型触发的角色表情](reports/expressions.png)

## Windows 11 快速开始

1. 安装 **64 位 Python 3.11**，保留 Python Launcher（在终端运行 `py -3.11 --version` 可检查）。下载并解压本项目，或克隆 PR 分支。
2. 双击 **install.bat**。首次安装需要网络，会在项目的 `.venv` 中安装 CPU 版 PyTorch、ncps 和 Qt 等依赖。
3. 双击 **run.bat**。桌宠出现在主显示器右下角。此后可断网启动，无需账户、API 密钥或 GPU。

左键单击与它互动，按住拖动以移动。右键可开关动画、打开开发者面板、保存、恢复、重置或退出。面板以推理频率显示五项输出、全部隐藏单元和每个 LTC 神经元在当前输入与状态下的有效时间常数（秒）。退出时自动保存，下次启动匹配权重后接续。程序关闭时不模拟经过的时间。

## 推理与行为

每轮输入包含七个环境通道和上一步的五项输出。新会话的隐藏状态为零，五项反馈为 0.5。计时采用单调时钟，日周期采用本地时间。

| 输入 | 归一化和采集 |
|---|---|
| 鼠标活动 | 累计采样指针的移动距离，除以经过秒数和每秒 700 个 Qt 逻辑像素，截断至 0–1 |
| 键盘活动 | Windows Raw Input 键盘包数除以经过秒数和每秒 14 包，截断至 0–1。按下、释放和重复均可能产生包 |
| 用户空闲 | GetLastInputInfo 的秒数按 log(1+s)/log(301) 缩放，上限 1 |
| 主动互动 | 本轮是否完成一次桌宠点击。拖动单独处理 |
| 前台窗口变化 | 本轮采样的有效前台窗口句柄是否发生变化 |
| 当前时间 | 一天中时刻的正弦和余弦，分别映射至 0–1 |
| 自身历史 | 上一轮 Attention、Curiosity、Energy、Mood、Social Drive，各在 0–1 |

LTC 通过三个 ODE 子步积分和可训练的 sigmoid 读出层输出五个行为变量。桌面端再按五维欧氏距离选择最近的表达原型，得到 **Idle、Observe、Curious、Happy、Sleep、Seek Interaction**。这一映射只决定如何把预测画出来。动画刷新和拖动由 Qt 管理。五项数值是可观测的模型行为变量，不代表情感体验或意识。

调试面板中的局部有效时间常数为 `Cm / (g_leak + Σg_sensory + Σg_recurrent)`，使用与 ncps 积分器相同的门控、掩码和正参数变换。在每个时间步末端估算。固定时间常数对照模型采用 3 秒泄漏更新，GRU 接收 log(1+Δt) 辅助输入。三者均保留循环状态，均使用同样的五维读出和行为解释。

## 配置与数据

[默认配置](config/default.toml) 指定权重、架构、隐藏层宽度和两个 Qt 定时器。默认每秒推理一次、每秒绘制约 8 帧，PyTorch 使用一个 CPU 线程。可右键关闭动画，或调大 `animation_ms` 降低指针和窗口采样频率。换用 GRU 或固定 τ RNN 时，同时修改 `kind` 与 `weights`。使用 64 个神经元时先训练相应宽度，再同时修改 `hidden_size` 与权重路径。路径相对配置文件所在目录的上一级解析。

应用只将**一个模型快照**写入 Qt 的本地应用数据目录（Windows 通常为 `%LOCALAPPDATA%\LiquidCompanion\state.sqlite3`）。SQLite 保存权重 SHA-256、隐藏向量与五项反馈。每次保存替换旧快照。右键重置会清除快照并重置当前推理状态。若需隔离测试，运行 `run.bat --state-dir "D:\LiquidPetTest"`。应用不读取键名、键盘内容、窗口标题或屏幕图像，不保存传感器事件，无运行时网络服务。

## 复现实验

在仓库根目录打开 PowerShell，完成安装后执行：

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/train.py
.\.venv\Scripts\python.exe scripts/experiments.py
.\.venv\Scripts\python.exe scripts/desktop_profile.py
```

训练命令会替换对应权重及训练曲线。默认训练 LTC、GRU、固定 τ RNN，使用种子 17、29、43。可用 `scripts/train.py --kind ltc --hidden-size 64 --seeds 17` 单独训练。完整 64 单元实验需要先训练三种模型的全部三个种子，再运行 `scripts/experiments.py --hidden-size 64`。实验脚本会更新报告目录。

Linux 复现使用 Python 3.11 虚拟环境，先从 `https://download.pytorch.org/whl/cpu` 安装 `torch==2.8.0`，再运行 `python -m pip install -r requirements.txt`。设置 `export PYTHONPATH=src QT_QPA_PLATFORM=offscreen` 后使用同样的 Python 入口。Linux 无头桌面用于渲染和生命周期测试，其全局键盘、前台窗口和系统空闲通道为零。

- [实验报告、CSV 和图表](reports/experiments.md) 包含历史对照、不等间隔、突变与恢复、快照续推、模型比较和重复运行结果。
- [完整桌面进程测量](reports/desktop.md) 包含默认配置下的实际内存与 CPU 采样。
- [测试记录与 Windows 11 实机验收项](reports/validation.md) 区分云端验证和待验证项。

## 项目结构

| 路径 | 职责 |
|---|---|
| `config/`、`models/` | 桌面默认配置、已训练权重 |
| `src/liquidcompanion/features.py`、`sensors.py`、`windows.py` | 采集边界、归一化、Windows 输入适配 |
| `networks.py`、`runtime.py` | 三种循环网络、单会话推理、SQLite 快照 |
| `behavior.py`、`character.py`、`desktop.py` | 预测到行为的映射、角色绘制、桌面交互 |
| `synthetic.py`、`scripts/` | 合成任务、训练和可复现实验 |
| `tests/`、`reports/` | 自动化验证、原始结果和局限 |

后续模块可以接入采样或状态消费边界。V0.1 的感知、训练和陪伴交互均可在本机完成。

### V0.2 本地屏幕感知

右键开启“本地屏幕感知”。config/vision.toml 设置显示器编号（从 1 起）、动态与静止采样间隔及排除的前台进程名。调试面板显示活动类别与置信度。敏感前台或无法读取进程身份时跳过采集。采样覆盖所选显示器；桌面上其他窗口仍可能可见，使用共享屏幕时可随时暂停。模型在合成桌面布局上训练，允许输出 unknown。

### V0.3 自主交互

默认权重升级为 32 单元、八项输出的 LTC。三项新增状态是 Boredom、Familiarity、Confidence。config/social.toml 设置外向程度、主动提示与冷却时间。可在右键菜单开启勿扰或拒绝互动，点击角色可回应。提示仅在桌宠自己的小窗口内展示。

### V0.4 本地记忆

右键“长期记忆”可查询、添加事实、修改数值、删除及导出 JSON。程序按活动类别归并响应，以小时为单位学习忙碌程度，对长期未出现的记录降低影响并归档。只保存允许列表内的软件类别，不保存窗口标题或任意进程名。数据库升级前的 SQLite 一致备份位于用户数据目录的 backups/。

### V0.5 按需认知

右键“对话与屏幕理解”。默认 offline 提供本地状态与相关记忆摘要；需要通用语言生成时可选 Ollama、Gemini、OpenAI 或 compatible。config/cognition.toml 设置模型、每日 Token 和调用上限、冷却、超时、回复长度与记忆授权。Ollama 指向本机 OLLAMA_HOST；其余按提供方设置 GEMINI_API_KEY、OPENAI_API_KEY 或 COMPAT_BASE_URL 与可选 COMPAT_API_KEY 环境变量。消息不会触发系统操作。云端图片每次预览确认，默认不发送记忆文本。失败请求按保守估算记账，避免重试透支。实际服务费用取决于供应商的计价规则。
