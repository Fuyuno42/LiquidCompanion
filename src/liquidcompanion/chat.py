"""Qt requests run outside the inference/UI thread; responses contain text and one bounded signal."""

import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
from mss.exception import ScreenShotError
from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
)
from .cognition import reason


class Chat(QDialog):
    def __init__(self, pet):
        super().__init__(pet)
        self.pet = pet
        self.setWindowTitle("对话与视觉理解")
        self.resize(480, 340)
        with (Path(__file__).resolve().parents[2] / "config/cognition.toml").open("rb") as f:
            self.options = tomllib.load(f)
        for key in ("provider", "share_memory", "daily_calls", "daily_tokens"):
            self.options[key] = pet.store.preferences.get(key, self.options[key])
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cognition")
        self.future = None
        self.proactive = False
        self.history = []
        box = QVBoxLayout(self)
        self.provider = QComboBox()
        self.provider.addItems(["offline", "ollama", "openai", "compatible", "gemini"])
        self.provider.setCurrentText(self.options["provider"])
        self.provider.currentTextChanged.connect(self.switch)
        box.addWidget(self.provider)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(100)
        box.addWidget(self.log)
        self.input = QLineEdit()
        self.input.setPlaceholderText("问桌宠一个问题…")
        self.input.returnPressed.connect(self.send)
        box.addWidget(self.input)
        row = QHBoxLayout()
        box.addLayout(row)
        for label, fn in (("发送", self.send), ("询问当前屏幕", self.screen)):
            b = QPushButton(label)
            b.clicked.connect(fn)
            row.addWidget(b)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.finish)
        self.timer.start(250)

    def switch(self, name):
        self.options["provider"] = name
        self.pet.store.preferences.set("provider", name)
        self.history.clear()

    def send(self):
        text = self.input.text().strip()
        if text and self.submit(text):
            self.input.clear()

    def screen(self):
        if not self.pet.options["vision"]:
            self.log.appendPlainText("请先在设置中开启本地屏幕感知。")
            return
        self.log.appendPlainText("请切换到目标窗口，2 秒后采集所选显示器。")
        QTimer.singleShot(2000, self.capture)

    def capture(self):
        if self.future or not self.isVisible():
            return
        try:
            item = self.pet.vision.capture()
            if item is None:
                self.log.appendPlainText("当前前台被排除或采集已暂停。")
                return
            window, frame = item
            scene, _ = self.pet.vision.encoder.analyze(frame, None, window[1], 0.0)
            height, width = frame.shape[:2]
            ratio = min(1.0, 640 / max(height, width))
            small = cv2.resize(
                frame[:, :, :3], (max(1, int(width * ratio)), max(1, int(height * ratio)))
            )
            ok, data = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 65])
            if not ok:
                raise ValueError("encode")
        except (OSError, RuntimeError, ValueError, ScreenShotError, cv2.error):
            self.log.appendPlainText("当前屏幕不可用。")
            return
        name = self.options["provider"]
        consent = False
        jpeg = data.tobytes()
        if name not in ("offline", "ollama"):
            box = QMessageBox(
                QMessageBox.Icon.Question,
                "单次云端视觉授权",
                f"将这张预览图发送给 {name}？",
                QMessageBox.Yes | QMessageBox.No,
                self,
            )
            pix = QPixmap()
            pix.loadFromData(jpeg)
            box.setIconPixmap(pix.scaledToWidth(320, Qt.TransformationMode.SmoothTransformation))
            box.setDefaultButton(QMessageBox.No)
            consent = box.exec() == QMessageBox.Yes
            if not consent:
                return
        self.submit(self.input.text() or "描述当前屏幕", jpeg, consent, scene.label)

    def submit(self, question, jpeg=None, consent=False, scene=None, proactive=False):
        if self.future:
            return False
        scene = scene or self.pet.vision.scene.label
        memories = []
        if self.pet.memory_enabled:
            memories = self.pet.memory.recall(question, limit=4) or self.pet.memory.recall(
                scene, limit=4
            )
        self.proactive = proactive
        self.request_provider = self.options["provider"]
        self.question = question
        prompt = "\n".join(self.history[-2:] + [question])
        self.future = self.pool.submit(
            reason,
            self.pet.store.path,
            dict(self.options),
            prompt,
            scene,
            self.pet.brain.output[0].tolist(),
            memories,
            jpeg,
            consent,
        )
        self.log.appendPlainText("用户 · " + question if not proactive else "桌宠正在整理建议…")
        return True

    def finish(self):
        if self.future is None or not self.future.done():
            return
        try:
            result = self.future.result()
            self.log.appendPlainText(result.source + " · " + result.text)
            if self.request_provider == self.options["provider"]:
                self.history = (
                    [self.question, result.text[:250]]
                    if result.source == self.request_provider
                    else []
                )
                self.pet.social.insight = result.insight
                if self.proactive and not self.pet.social.dnd and self.pet.social.proactive:
                    self.pet.bubble.setText(result.text[:12])
                    self.pet.bubble.adjustSize()
        except Exception:
            self.log.appendPlainText("认知请求未完成，桌宠继续本地推理。")
        self.future = None

    def shutdown(self):
        self.timer.stop()
        self.pool.shutdown(wait=False, cancel_futures=True)
