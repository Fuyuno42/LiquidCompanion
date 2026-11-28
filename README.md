# LiquidCompanion V0.6.1

一个使用液态时间常数神经网络（LTC）的 Windows 11 桌宠。它在 CPU 上持续推理，通过八个可观察的状态控制表情与交互。默认使用已训练的本地权重。屏幕感知、联网认知和持续学习可分别启用，首次安装后可断网运行。

![程序绘制的桌宠角色](reports/expressions.png)

## Windows 启动

1. 安装 **64 位 Python 3.11**，保留 Python Launcher。下载本项目或克隆 Git 仓库。版本回档还需要 Git for Windows。
2. 双击 **install.bat**。脚本在项目的 `.venv` 内安装 CPU 版 PyTorch、ncps、PySide6 Essentials、MSS 与 OpenCV，并检查关键库能否加载。
3. 双击 **run.bat**。左键点击互动，按住拖动，右键打开设置、调试面板、记忆、对话或学习菜单。启动时可用 `run.bat --state-dir "D:\PetData"` 指定独立数据目录。

## 日常使用

| 操作 | 入口与效果 |
|---|---|
| 开启或暂停感知 | 右键“统一设置”选择显示器、活动/静止采样间隔和排除进程。采集前后检查前台及可见排除应用。默认关闭。 |
| 调整打扰程度 | “统一设置”可调外向程度、冷却、勿扰、主动交互。网络根据忙碌、拒绝、偏好等上下文选择是否发起邀请。 |
| 检查记忆 | “长期记忆”可搜索、添加事实、编辑、删除、导出。默认在本地记录活动类别、粗粒度小时习惯和反馈。 |
| 查看模型状态 | “开发者面板”展示 Attention、Curiosity、Energy、Mood、Social Drive、Boredom、Familiarity、Confidence，以及隐藏状态、有效时间常数、推理延迟、CPU、RSS 与认知用量。 |
| 对话和提问屏幕 | 在“统一设置 → 认知服务”配置 GPT。“对话与屏幕理解”支持纯文本、只在本地预览截图，以及确认图片和接收模型后发送屏幕问题。 |
| 学习个人偏好 | “统一设置”中开启学习后，可右键“个性化学习”表达喜欢、不喜欢或修正行为。点击、拒绝、忽略也有不同的记录方式，忽略的训练权重为零。 |
| 训练或恢复 | 达到有效样本数后可手动训练；空闲自动训练需要另行开启。候选通过验证才切换。随时可暂停学习或恢复初始权重。 |
| 更新或回档 | update.bat 创建最新交付版的独立安装。rollback.bat 可选七个发布标签，先备份用户目录，再建立独立的代码和数据目录。[操作说明](ROLLBACK.md) |

### 配置 GPT 与屏幕问答

1. 右键桌宠，打开 **统一设置 → 认知服务**。新配置默认选中 `openai`。升级会沿用先前保存的服务选择。粘贴 API Key，选择对话模型（默认 `gpt-4o-mini`）及 GPT 视觉模型（默认 `gpt-4.1-mini`）。
2. 点击 **测试 API 连接** 验证凭据、模型访问和回答。点击 **测试视觉理解（合成图）** 会让所选模型辨认随机生成的色块。这两项可在保存前单独运行，会消耗该账户的请求与 Token 预算。
3. 点击 **保存配置**。Windows 用当前用户的 DPAPI 加密保存密钥。再次打开设置时，密钥框留空即可沿用。其他平台的输入密钥仅在当前会话有效。
4. 打开 **对话与屏幕理解**。要检查采集效果，点击 **预览截图**。要提问，在输入框写下问题，点击 **询问当前屏幕**。桌宠会暂时隐藏自己的窗口，预览显示器编号、尺寸及画面。核对接收模型后，点击 **发送此图与问题（仅本次）**。关闭预览会取消发送。后台感知关闭时，可单独授权本次采集。
5. 若本地分类显示 `unknown`，可从预览判断是否已经取得画面。排除应用、前台变化、显示器不可用和抓取失败各有具体提示。手动提问绕过主动建议冷却，同时遵守每分钟限流、服务端重试时间及每日预算。

设置中也可选择 Gemini、本机 Ollama、OpenAI 兼容端点或 offline。Ollama 使用本机会话的模型和回环地址，兼容端点填写包含 API 版本的根地址。offline 接受“当前状态”或“本地摘要”。已有的 `OPENAI_API_KEY`、`GEMINI_API_KEY`、`COMPAT_BASE_URL`、`COMPAT_API_KEY`、`OLLAMA_HOST` 继续生效。联网主动建议和云端记忆分享默认关闭。

### 数据与阶段回档

默认状态数据库位于 Qt 的 AppLocalDataLocation，Windows 通常为 `%LOCALAPPDATA%\LiquidCompanion\state.sqlite3`。个人候选和已激活权重位于相邻的 `learned-models/`。程序不保存原始截图、任意进程名、窗口标题或具体键入内容。用户自行录入或导出的事实文本由用户控制。关闭记忆或学习可停止对应采集，历史资料可在本地查看。

[V0.1–V0.6.1 版本清单](VERSION_MANIFEST.json) · [变更与分阶段验收](CHANGELOG.md) · [系统架构](ARCHITECTURE.md) · [后续实机验证](ROADMAP.md)

## 研究与复现

在仓库根目录执行。常规启动使用随仓库附带的权重；训练脚本会重写对应研究权重，复现训练可使用独立 checkout。

```powershell
$env:PYTHONPATH = "src;scripts"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/train_vision.py
.\.venv\Scripts\python.exe scripts/train_social.py
.\.venv\Scripts\python.exe scripts/social_trials.py
.\.venv\Scripts\python.exe scripts/personalization.py
.\.venv\Scripts\python.exe scripts/vision_profile.py
.\.venv\Scripts\python.exe scripts/stage_profile.py 0.6
```

Linux 复现可用 Python 3.11 虚拟环境，先从 PyTorch 的 CPU wheel 索引安装 `torch==2.8.0`，再 `python -m pip install -r requirements.txt`。运行研究脚本前设置 `export PYTHONPATH=src:scripts QT_QPA_PLATFORM=offscreen`。全局键盘、前台窗口和系统空闲采集适配 Windows。

- [V0.6.1 认知与屏幕修复报告](reports/v0.6.1.md)。
- [全版本集成验收](reports/integration.md)、[CPU 与内存](reports/resources.md)、[Windows 11 实机清单](reports/windows-acceptance.md)、[已知限制](reports/limitations.md)。
- [持续学习四组对照及原始 CSV](reports/v06-comparison.md)。三种模拟用户、三个种子、独立测试流，分别衡量接受率、误打扰、遗忘与资源成本。
- [V0.1 原始三模型研究](reports/experiments.md)。基础网络实验保留 `scripts/train.py`、`scripts/experiments.py` 和九份历史权重。
- [阶段性配置与数据恢复](ROLLBACK.md)。V0.1 的使用说明可在 `v0.1.0` 标签查看。

这些指标描述程序的计算状态和合成任务表现。真实用户的体验与长期泛化需要独立验证。
