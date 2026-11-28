"""Sample an isolated desktop event loop for each release (no personal desktop data)."""

import argparse
import csv
import platform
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


def main(version):
    app = QApplication([])
    torch.set_num_threads(1)
    config = Settings.load("config/default.toml")
    rows = []
    proc = psutil.Process()
    with tempfile.TemporaryDirectory() as tmp:
        pet = Pet(Brain(config.weights), StateStore(Path(tmp) / "state.sqlite3"), config)
        pet.show()
        proc.cpu_percent()
        start = time.monotonic()

        def sample():
            rows.append(
                (time.monotonic() - start, proc.cpu_percent(), proc.memory_info().rss / 2**20)
            )
            if len(rows) == 12:
                pet.close()

        timer = QTimer()
        timer.timeout.connect(sample)
        timer.start(500)
        app.exec()
        timer.stop()
    with Path(f"reports/v{version}-resources.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["elapsed_s", "one_core_cpu_percent", "rss_mib"])
        writer.writerows(rows)
    print(
        f"{platform.system()} {app.platformName()} 默认桌面循环，{rows[-1][0]:.1f} 秒，"
        f"单核平均 CPU {sum(r[1] for r in rows) / len(rows):.2f}%，采样峰值 RSS "
        f"{max(r[2] for r in rows):.1f} MiB。"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("version")
    main(parser.parse_args().version)
