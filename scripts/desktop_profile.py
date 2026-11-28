"""Exercise the real Qt event loop in an isolated data directory for 30 seconds."""
import csv
import platform
import statistics
import tempfile
import time
from pathlib import Path

import psutil
import torch
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from liquidcompanion.desktop import Pet
from liquidcompanion.runtime import Brain, StateStore
from liquidcompanion.settings import Settings

ROOT = Path(__file__).resolve().parents[1]


def main():
    torch.set_num_threads(1)
    app = QApplication([])
    settings = Settings.load(ROOT / "config/default.toml")
    process = psutil.Process()
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        pet = Pet(Brain(settings.weights), StateStore(Path(tmp) / "state.sqlite3"), settings)
        pet.show()
        process.cpu_percent()
        start = time.monotonic()

        def sample():
            rows.append((time.monotonic() - start, process.cpu_percent(),
                         process.memory_info().rss / 2**20))
            if len(rows) == 30:
                pet.close()

        timer = QTimer()
        timer.timeout.connect(sample)
        timer.start(1000)
        app.exec()
        timer.stop()
    with (ROOT / "reports/desktop.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("elapsed_s", "one_core_cpu_percent", "rss_mib"))
        writer.writerows(rows)
    scope = ("Linux 无头结果未覆盖 Windows 输入消息、桌面合成、真实电源策略和长期内存趋势。"
             if app.platformName() == "offscreen" and platform.system() == "Linux"
             else "此短时采样仅覆盖当前机器与 Qt 后端，续航和长期内存趋势需要单独测量。")
    report = (
        "# 桌面进程采样\n\n"
        f"{platform.system()} {platform.machine()}，Qt 平台为 {app.platformName()}，"
        f"默认 LTC、动画与推理计时器开启，调试面板关闭。测量启动后的 {rows[-1][0]:.1f} 秒，"
        f"每秒按 psutil 进程指标采样一次。CPU 百分比以一个逻辑核为 100%。\n\n"
        f"- 平均 CPU 占用 {statistics.mean(r[1] for r in rows):.2f}%\n"
        f"- 最大采样 RSS {max(r[2] for r in rows):.1f} MiB\n\n"
        f"{scope}测量包含 Python、PyTorch 与 Qt。详见 [原始数据](desktop.csv)。\n")
    (ROOT / "reports/desktop.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
