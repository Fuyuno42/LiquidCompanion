import argparse
import sqlite3
import sys
from pathlib import Path

import torch
from PySide6.QtCore import QStandardPaths
from PySide6.QtWidgets import QApplication, QMessageBox

from .desktop import Pet
from .runtime import Brain, StateStore
from .settings import Settings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).resolve().parents[2] / "config/default.toml")
    parser.add_argument("--state-dir", type=Path)
    args = parser.parse_args()
    app = QApplication(sys.argv[:1])
    app.setApplicationName("LiquidCompanion")
    try:
        settings = Settings.load(args.config)
        torch.set_num_threads(1)
        brain = Brain(settings.weights)
        if (settings.kind, settings.width) != (brain.network.kind, brain.network.hidden_size):
            raise ValueError("配置与权重的架构或隐藏层大小不一致。")
        folder = args.state_dir or Path(QStandardPaths.writableLocation(
            QStandardPaths.StandardLocation.AppLocalDataLocation))
        store = StateStore(folder / "state.sqlite3")
        try:
            store.restore(brain)
        except (ValueError, TypeError, RuntimeError) as error:
            QMessageBox.warning(None, "状态恢复失败", f"已从初始状态启动。\n{error}")
        pet = Pet(brain, store, settings)
    except (OSError, KeyError, RuntimeError, ValueError, sqlite3.Error) as error:
        QMessageBox.critical(None, "LiquidCompanion 启动失败", str(error))
        return 1
    area = app.primaryScreen().availableGeometry()
    pet.move(area.right() - pet.width() - 24, area.bottom() - pet.height() - 24)
    pet.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
