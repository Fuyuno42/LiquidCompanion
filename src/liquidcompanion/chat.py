"""Asynchronous chat and single-frame preview/consent."""

import os
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
)
from .api_errors import explain, hide_secrets
from .cognition import reason
from .credentials import Credentials


class FramePreview(QDialog):
    def __init__(self, parent, jpeg, status, question, destination):
        super().__init__(parent)
        self.setWindowTitle("屏幕采集预览")
        box = QVBoxLayout(self)
        pix = QPixmap()
        if not pix.loadFromData(jpeg, "JPEG"):
            raise ValueError("无法显示待发送的 JPEG")
        picture = QLabel()
        picture.setPixmap(pix.scaled(680, 410, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        box.addWidget(picture)
        info = QLabel(status + ("\n" + destination + "\n问题：" + question if destination else ""))
        info.setTextFormat(Qt.PlainText)
        info.setWordWrap(True)
        box.addWidget(info)
        row = QHBoxLayout()
        box.addLayout(row)
        close = QPushButton("关闭")
        close.setDefault(True)
        close.clicked.connect(self.reject)
        row.addWidget(close)
        if destination:
            send = QPushButton("发送此图与问题（仅本次）")
            send.setAutoDefault(False)
            send.clicked.connect(self.accept)
            row.addWidget(send)


class Chat(QDialog):
    def __init__(self, pet):
        super().__init__(pet)
        self.pet = pet
        self.setWindowTitle("对话与屏幕理解")
        self.resize(540, 365)
        with (Path(__file__).resolve().parents[2] / "config/cognition.toml").open("rb") as f:
            self.options = tomllib.load(f)
        self.options.update(
            compatible_url=os.getenv("COMPAT_BASE_URL", ""),
            ollama_url=os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434"),
        )
        for key, default in self.options.items():
            self.options[key] = pet.store.preferences.get(key, default)
        self.credentials = Credentials(pet.store.path.parent)
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="cognition")
        self.future = self.auto_future = None
        self.requests = {}
        self.history = []
        self.snapshot = None
        box = QVBoxLayout(self)
        self.provider = QComboBox()
        self.provider.addItems(["openai", "offline", "ollama", "compatible", "gemini"])
        self.provider.setCurrentText(self.options["provider"])
        self.provider.currentTextChanged.connect(self.switch)
        box.addWidget(self.provider)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(100)
        box.addWidget(self.log)
        self.input = QLineEdit()
        self.input.setPlaceholderText("输入问题…")
        self.input.returnPressed.connect(self.send)
        box.addWidget(self.input)
        row = QHBoxLayout()
        box.addLayout(row)
        for label, fn in (
            ("发送", self.send),
            ("预览截图", lambda: self.screen(True)),
            ("询问当前屏幕", lambda: self.screen(False)),
        ):
            b = QPushButton(label)
            b.clicked.connect(fn)
            row.addWidget(b)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.finish)
        self.timer.start(250)
        self.capture_timer = QTimer(self)
        self.capture_timer.setSingleShot(True)
        self.capture_timer.timeout.connect(self.capture)

    def switch(self, name):
        self.options["provider"] = name
        self.pet.store.preferences.set("provider", name)
        self.history.clear()

    def send(self):
        text = self.input.text().strip()
        if not text:
            return
        if any(
            marker in text.lower()
            for marker in (
                "当前屏幕",
                "我的屏幕",
                "看看屏幕",
                "屏幕上",
                "屏幕里",
                "屏幕中",
                "屏幕显示",
                "screen right now",
                "现在的屏幕",
                "my screen",
                "current screen",
            )
        ):
            self.screen(False)
        elif self.submit(text):
            self.input.clear()

    def screen(self, preview_only=False):
        if self.snapshot is not None:
            return
        name = self.options["provider"]
        if not preview_only and name == "offline":
            self.log.appendPlainText("当前处于离线模式。可使用本地截图预览，或选择视觉模型后提问。")
            return
        if not self.pet.options["vision"]:
            if (
                QMessageBox.question(
                    self,
                    "单次本地采集",
                    "后台感知已关闭。仅为此次预览采集一张截图？",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.No,
                )
                != QMessageBox.Yes
            ):
                return
        question = self.input.text().strip() or "描述当前屏幕"
        windows = [
            w for w in (self.pet, self.pet.panel, self.pet.memory_dialog, self) if w.isVisible()
        ]
        self.snapshot = (preview_only, question, name, windows)
        for window in reversed(windows):
            window.hide()
        self.capture_timer.start(450)

    def capture(self):
        if self.snapshot is None:
            return
        preview, question, name, windows = self.snapshot
        self.snapshot = None
        try:
            item = self.pet.vision.capture(manual=True)
            if item is None:
                self.log.appendPlainText(self.pet.vision.status)
                return
            window, frame = item
            height, width = frame.shape[:2]
            scale = min(1.0, 1280 / max(width, height))
            small = cv2.resize(
                frame,
                (max(1, round(width * scale)), max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )[:, :, :3]
            ok, data = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if not ok:
                raise ValueError("JPEG 编码失败")
            jpeg = data.tobytes()
            try:
                scene, _ = self.pet.vision.encoder.analyze(frame, None, window[1], 0.0)
                label = scene.label
            except (ValueError, cv2.error):
                label = "unknown"
            status = f"{self.pet.vision.status} · 本地分类 {label}"
        except (ValueError, RuntimeError, cv2.error, OSError) as error:
            self.log.appendPlainText("图像预览失败 · " + explain(error))
            return
        finally:
            for widget in windows:
                widget.show()
        destination = (
            ""
            if preview
            else f"接收服务：{name} / "
            + self.options["vision_model" if name == "openai" else name + "_model"]
        )
        if destination and name in ("compatible", "ollama"):
            destination += " · " + self.options[name + "_url"]
        dialog = FramePreview(self, jpeg, status, question, destination)
        accepted = dialog.exec() == QDialog.Accepted
        dialog.deleteLater()
        if not preview and accepted and self.options["provider"] == name:
            if self.submit(question, jpeg, True, label):
                self.input.clear()

    def submit(self, question, jpeg=None, consent=False, scene=None, proactive=False):
        if proactive and (self.future or self.auto_future):
            return False
        if not proactive and self.future:
            self.log.appendPlainText("上一条手动请求仍在进行中。")
            return False
        scene = scene or self.pet.vision.scene.label
        memories = []
        if self.pet.memory_enabled:
            memories = self.pet.memory.recall(question, limit=4) or self.pet.memory.recall(
                scene, limit=4
            )
        name = self.options["provider"]
        try:
            key = self.credentials.read(name, self.options)
        except ValueError as error:
            self.log.appendPlainText(name + " · " + explain(error))
            return False
        question = hide_secrets(question, key)
        prompt = (
            question
            if jpeg or proactive or name == "offline"
            else "\n".join(self.history[-2:] + [question])
        )
        job = self.pool.submit(
            reason,
            self.pet.store.path,
            dict(self.options),
            prompt,
            scene,
            self.pet.brain.output[0].tolist(),
            memories,
            jpeg,
            consent,
            proactive=proactive,
            key_override=key,
        )
        self.requests[job] = (name, question, proactive)
        if proactive:
            self.auto_future = job
        else:
            self.future = job
        self.log.appendPlainText("桌宠正在整理建议…" if proactive else "用户 · " + question)
        return True

    def finish(self):
        for job, (name, question, proactive) in list(self.requests.items()):
            if not job.done():
                continue
            del self.requests[job]
            if proactive:
                self.auto_future = None
            else:
                self.future = None
            try:
                result = job.result()
                self.log.appendPlainText(result.source + " · " + result.text)
                if not result.ok or name != self.options["provider"]:
                    continue
                if not proactive:
                    self.history = [question, result.text[:250]]
                self.pet.social.insight = result.insight
                if proactive and not self.pet.social.dnd and self.pet.social.proactive:
                    self.pet.bubble.setText(result.text[:12])
                    self.pet.bubble.adjustSize()
            except Exception as error:
                self.log.appendPlainText(name + " · " + explain(error))

    def shutdown(self):
        self.timer.stop()
        self.capture_timer.stop()
        self.snapshot = None
        self.pool.shutdown(wait=False, cancel_futures=True)
