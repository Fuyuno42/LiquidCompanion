"""Boot every actual tag with its own projected copy of a synthetic recent-version profile."""

import csv
import os
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path
from liquidcompanion.memory import Memory
from liquidcompanion.runtime import Brain, StateStore
from liquidcompanion.settings import Settings
from release_tools import TAGS, SCHEMAS, restore

ROOT = Path(__file__).resolve().parents[1]
BOOT = """
import sys
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from liquidcompanion.__main__ import main
real=QApplication.exec
def run():
    QTimer.singleShot(1600, lambda: next(w for w in QApplication.topLevelWidgets()
                                        if w.windowTitle()=='LiquidCompanion').close())
    return real()
QApplication.exec=staticmethod(run)
raise SystemExit(main())
"""


def main():
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        profile = work / "original"
        store = StateStore(profile / "state.sqlite3")
        brain = Brain(Settings.load(ROOT / "config/default.toml").weights)
        brain.step([0.5] * 7, 1.0)
        store.save(brain)
        Memory(store.db).feedback("reading", True, 1000.0)
        count = store.db.execute("SELECT count(*) FROM memory").fetchone()[0]
        store.close()
        for tag in TAGS:
            out = work / tag
            sha = restore(tag, profile, out)
            env = dict(os.environ, PYTHONPATH=str(out / "source/src"))
            if sys.platform != "win32":
                env["QT_QPA_PLATFORM"] = "offscreen"
            subprocess.run(
                [sys.executable, "-c", BOOT, "--state-dir", str(out / "data")],
                cwd=out / "source",
                env=env,
                timeout=35,
                check=True,
            )
            with sqlite3.connect(out / "data/state.sqlite3") as copy:
                version = copy.execute("PRAGMA user_version").fetchone()[0]
                assert copy.execute("SELECT count(*) FROM checkpoint").fetchone()[0] == 1
            copy.close()
            with sqlite3.connect(out / "backup/state.sqlite3") as backup:
                assert backup.execute("SELECT count(*) FROM memory").fetchone()[0] == count
            backup.close()
            assert version == SCHEMAS[tag]
            rows.append((tag, sha, version, "booted_and_saved", count))
        with sqlite3.connect(profile / "state.sqlite3") as db:
            assert db.execute("SELECT count(*) FROM memory").fetchone()[0] == count
        db.close()
    with (ROOT / "reports/rollback-trials.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["tag", "commit", "database_user_version", "desktop_result", "memories_in_full_backup"]
        )
        w.writerows(rows)


if __name__ == "__main__":
    main()
