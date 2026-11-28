"""Windows CI smoke test. Draw a known color, capture monitor 1 via MSS and verify the pixels in RAM."""

import time
from pathlib import Path
import tomllib

import cv2
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QWidget

from liquidcompanion.sensors import Sampler
from liquidcompanion.vision import Perception
from liquidcompanion.windows import WindowsActivity


def main():
    app = QApplication([])
    target = QWidget(None, Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
    target.setStyleSheet("background-color: rgb(29, 187, 93)")
    target.resize(360, 240)
    target.move(app.primaryScreen().availableGeometry().center() - target.rect().center())
    target.show()
    target.raise_()
    target.activateWindow()
    system = WindowsActivity(int(target.winId()), Sampler())
    with (Path(__file__).resolve().parents[1] / "config/vision.toml").open("rb") as f:
        options = tomllib.load(f)
    perception = Perception(options, system.window_info, sensitive_visible=system.sensitive_visible)
    try:
        deadline = time.monotonic() + 7
        while time.monotonic() < deadline:
            QTest.qWait(150)
            item = perception.capture(manual=True)
            if item:
                window, frame = item
                mask = cv2.inRange(frame[:, :, :3], (89, 183, 25), (97, 191, 33))
                if window[0] == int(target.winId()) and cv2.countNonZero(mask) > 12000:
                    print(
                        f"MSS captured Qt foreground marker on {frame.shape[1]}x{frame.shape[0]} monitor"
                    )
                    return
        raise RuntimeError("Windows marker/foreground verification failed: " + perception.status)
    finally:
        system.close()
        target.close()


if __name__ == "__main__":
    main()
