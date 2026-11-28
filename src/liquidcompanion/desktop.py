import math
import sqlite3
import sys
import time
import tomllib
from pathlib import Path
from datetime import datetime

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QLabel,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QVBoxLayout,
    QWidget,
    QInputDialog,
)

from .character import draw_character
from .features import ENV, TRAITS, normalize
from .social import Social
from .chat import Chat
from .cognition import eligible, usage
from .adaptation import Adaptation
from .control import Resources, SettingsDialog
from .behavior import NAMES
from .memory import Memory
from .memory_ui import MemoryDialog
from .sensors import Sampler


class DebugPanel(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("LiquidCompanion · 开发者面板")
        self.setMinimumSize(440, 385)
        layout = QVBoxLayout(self)
        self.scores = QLabel()
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        layout.addWidget(self.scores)
        layout.addWidget(self.details)

    def refresh(self, brain, seconds):
        self.scores.setText(
            "  ·  ".join((brain.network.kind.upper(), brain.behavior, f"Δt {seconds:.2f} s"))
            + "\n"
            + "\n".join(
                f"{label}    {value:.3f}" for label, value in zip(TRAITS, brain.output[0].tolist())
            )
        )

        def rows(vector):
            values = vector[0].tolist()
            return "\n".join(
                "  ".join(f"{v: .3f}" for v in values[i : i + 8]) for i in range(0, len(values), 8)
            )

        tau = brain.tau()
        features = (
            "暂无"
            if brain.inputs is None
            else "  ".join(f"{key}={val:.2f}" for key, val in zip(ENV, brain.inputs[0].tolist()))
        )
        self.details.setPlainText(
            "归一化环境输入\n"
            + features
            + "\n\n隐藏状态 h\n"
            + rows(brain.hidden)
            + "\n\n有效时间常数 τ (s)\n"
            + ("暂无" if tau is None else rows(tau))
        )


class Pet(QWidget):
    def __init__(self, brain, store, settings):
        super().__init__(
            None,
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setWindowTitle("LiquidCompanion")
        self.setToolTip("拖动以移动 · 点击互动 · 右键设置")
        self.setFixedSize(160, 125)
        self.brain, self.store = brain, store
        self.sampler = Sampler()
        self.system = None
        if sys.platform == "win32":
            from .windows import WindowsActivity

            self.system = WindowsActivity(int(self.winId()), self.sampler)
            self.sampler.system = self.system
            QApplication.instance().installNativeEventFilter(self.system)
        from .vision import Perception

        with (Path(__file__).resolve().parents[2] / "config/vision.toml").open("rb") as f:
            self.options = tomllib.load(f)
        for key in self.options:
            self.options[key] = store.preferences.get(key, self.options[key])
        self.vision = Perception(
            self.options,
            self.system.window_info if self.system else lambda: None,
            sensitive_visible=self.system.sensitive_visible if self.system else None,
        )
        self.memory = Memory(store.db)
        self.memory_enabled = store.preferences.get("memory", True)
        self.memory_dialog = MemoryDialog(self.memory, self)
        self.social = Social(store.preferences)
        self.chat = Chat(self)
        self.resources = Resources()
        self.adapt = Adaptation(self, settings.weights)
        self.visual_check = 0.0
        self.panel = DebugPanel(self)
        self.panel.context = QLabel()
        self.panel.layout().addWidget(self.panel.context)
        self.bubble = QLabel("休息一下？", self)
        self.bubble.setStyleSheet("background:#fff5dc;color:#352e28;border-radius:6px;padding:2px")
        self.bubble.hide()
        self.drag_start = None
        self.dragged = False
        self.animate = True
        self.phase = 0.0
        self.last = time.monotonic()
        self.seconds = 0.0
        self.frame_timer = QTimer(self)
        self.frame_timer.timeout.connect(self.frame)
        self.frame_timer.start(settings.animation_ms)
        self.brain_timer = QTimer(self)
        self.brain_timer.timeout.connect(self.tick)
        self.brain_timer.start(settings.inference_ms)

    def frame(self):
        pos = QCursor.pos()
        self.sampler.poll(pos.x(), pos.y())
        if self.animate:
            self.phase = (self.phase + 0.24) % math.tau
            self.update()

    def tick(self):
        now = time.monotonic()
        self.seconds = max(now - self.last, 1e-6)
        self.last = now
        clock = datetime.now()
        sample = self.sampler.take()
        self.resources.sample(now)
        if not self.resources.pressure or now >= self.visual_check:
            scene = self.vision.poll(now, sample.idle_seconds)
            self.visual_check = now + 30
        else:
            if self.vision.allowed() != self.vision.window:
                self.vision.clear()
            scene = self.vision.scene
        self.adapt.tick(now, sample.idle_seconds)
        values = normalize(
            sample, self.seconds, clock.hour + clock.minute / 60 + clock.second / 3600
        )
        fused = scene.fuse(values)
        context = self.social.context(fused, scene.label, self.seconds, sample.interactions)
        if self.memory_enabled:
            wall = time.time()
            pref, familiar, routine = self.memory.signals(scene.label, wall)
            context[4], context[3] = pref, max(context[3], familiar)
            context[0] = max(context[0], max(0.0, routine - 0.5))
            app = self.vision.window[1] if self.vision.window else ""
            self.memory.observe(scene.label, app, context[0], wall)
        if self.adapt.learner.enabled:
            context[1] = min(1.0, max(0.0, context[1] + self.adapt.bias))
        started = time.perf_counter_ns()
        output = self.adapt.step(fused, self.seconds, context)
        self.resources.latency = (time.perf_counter_ns() - started) / 1e6
        if self.social.decide(output, now):
            self.adapt.invitation = self.adapt.snapshot()
            self.bubble.setText("休息一下？")
            self.bubble.adjustSize()
            self.bubble.show()
            if (
                not self.resources.pressure
                and eligible(output)
                and self.chat.options["provider"] != "offline"
                and self.chat.options["auto_cognition"]
            ):
                self.chat.submit("根据现在的状态提供一条简短建议。", proactive=True)
        if now >= self.social.until:
            self.bubble.hide()
        self.panel.context.setText(
            f"{self.vision.status} · 活动 {scene.label} · 置信度 {scene.confidence:.2f} · 画面变化 {scene.change:.2f}"
        )
        if self.panel.isVisible():
            _, (calls, tokens, _) = usage(self.store.db)
            self.panel.context.setText(
                self.panel.context.text()
                + f"\nCPU {self.resources.cpu:.1f}% · RSS {self.resources.rss:.0f} MiB · "
                f"推理 {self.resources.latency:.2f} ms · 调用 {calls} · Tokens {tokens}\n"
                f"学习 {self.adapt.status} · 权重 {self.brain.identity[:10]}"
            )
            self.panel.refresh(self.brain, self.seconds)
        self.update()

    def paintEvent(self, event):
        draw_character(self, self.brain.behavior, self.phase)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.drag_start = event.globalPosition().toPoint()
            self.start_position = self.pos()
            self.dragged = False

    def mouseMoveEvent(self, event):
        if self.drag_start is not None:
            delta = event.globalPosition().toPoint() - self.drag_start
            if self.dragged or delta.manhattanLength() >= QApplication.startDragDistance():
                self.dragged = True
                self.move(self.start_position + delta)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.drag_start is not None:
            if not self.dragged:
                self.sampler.activity.interactions += 1
                self.respond(True)
                self.bubble.hide()
            self.drag_start = None

    def respond(self, accepted):
        self.adapt.feedback(
            "positive"
            if accepted and self.adapt.invitation
            else "active"
            if accepted
            else "refused"
        )
        self.social.respond(accepted)
        if self.memory_enabled:
            self.memory.feedback(self.vision.scene.label, accepted, time.time())

    def toggle_panel(self):
        self.panel.refresh(self.brain, self.seconds)
        self.panel.setVisible(not self.panel.isVisible())

    def reset_state(self):
        self.store.clear()
        self.brain.reset()
        self.panel.refresh(self.brain, self.seconds)
        self.update()

    def apply_options(self, values):
        self.store.preferences.update(values)
        self.options.update({k: values[k] for k in self.options if k in values})
        self.vision.clear()
        self.vision.next = 0
        for key in ("proactive", "outgoing", "cooldown_s", "dnd"):
            setattr(self.social, key, values[key])
        self.chat.history.clear()
        self.memory_enabled = values["memory"]
        self.chat.provider.setCurrentText(values["provider"])
        for key in self.chat.options.keys() & values.keys():
            self.chat.options[key] = values[key]
        self.adapt.epoch += 1
        self.adapt.learner.enabled = values["learning"]
        self.adapt.learner.idle = values["idle_learning"]
        if self.social.dnd or not self.social.proactive:
            self.bubble.hide()
            self.adapt.invitation = None

    def contextMenuEvent(self, event):
        menu = QMenu(self)
        animate = menu.addAction("角色动画")
        animate.setCheckable(True)
        animate.setChecked(self.animate)
        vision = menu.addAction("本地屏幕感知")
        vision.setCheckable(True)
        vision.setChecked(self.options["vision"])
        dnd = menu.addAction("勿扰模式")
        dnd.setCheckable(True)
        dnd.setChecked(self.social.dnd)
        settings_action = menu.addAction("统一设置")
        feedback_menu = menu.addMenu("个性化学习")
        feedback = {
            feedback_menu.addAction(label): kind
            for label, kind in (
                ("喜欢当前行为", "positive"),
                ("不喜欢当前行为", "negative"),
                ("修正当前行为", "corrected"),
            )
        }
        train = feedback_menu.addAction("立即训练候选")
        initial = feedback_menu.addAction("恢复初始权重")
        chat = menu.addAction("对话与屏幕理解")
        memories = menu.addAction("长期记忆")
        reject = menu.addAction("暂时不互动")
        debug = menu.addAction("开发者面板")
        save = menu.addAction("保存当前状态")
        restore = menu.addAction("恢复已保存状态")
        reset = menu.addAction("重置内部状态")
        menu.addSeparator()
        quit_action = menu.addAction("退出")
        action = menu.exec(event.globalPos())
        try:
            if action == animate:
                self.animate = animate.isChecked()
            elif action == vision:
                self.options["vision"] = vision.isChecked()
                self.store.preferences.set("vision", vision.isChecked())
                self.vision.clear()
            elif action == dnd:
                self.social.dnd = dnd.isChecked()
                self.store.preferences.set("dnd", self.social.dnd)
                self.bubble.hide()
            elif action == reject:
                self.respond(False)
                self.bubble.hide()
            elif action == settings_action:
                dialog = SettingsDialog(self)
                dialog.exec()
                dialog.deleteLater()
            elif action in feedback:
                kind = feedback[action]
                if kind == "corrected":
                    choice, ok = QInputDialog.getItem(
                        self, "修正行为", "期望的行为", NAMES, editable=False
                    )
                    if ok:
                        self.adapt.feedback(kind, choice)
                else:
                    self.adapt.feedback(kind)
                    if self.memory_enabled:
                        self.memory.feedback(
                            self.vision.scene.label, kind == "positive", time.time()
                        )
            elif action == train:
                self.adapt.start()
                self.panel.show()
            elif action == initial:
                self.adapt.reset()
            elif action == chat:
                self.chat.show()
            elif action == memories:
                self.memory_dialog.refresh()
                self.memory_dialog.show()
            elif action == debug:
                self.toggle_panel()
            elif action == save:
                self.store.save(self.brain)
            elif action == restore:
                if not self.store.restore(self.brain):
                    QMessageBox.information(self, "LiquidCompanion", "当前模型还没有存档。")
                self.panel.refresh(self.brain, self.seconds)
                self.update()
            elif action == reset:
                self.reset_state()
            elif action == quit_action:
                self.close()
        except (OSError, sqlite3.Error, ValueError) as error:
            QMessageBox.warning(self, "状态存储", str(error))
        finally:
            menu.deleteLater()

    def closeEvent(self, event):
        self.adapt.shutdown()
        self.chat.shutdown()
        self.frame_timer.stop()
        self.brain_timer.stop()
        if self.system:
            QApplication.instance().removeNativeEventFilter(self.system)
            self.system.close()
        try:
            self.store.save(self.brain)
        except (OSError, sqlite3.Error, ValueError) as error:
            QMessageBox.warning(self, "无法保存退出状态", str(error))
        self.store.close()
        self.panel.close()
        super().closeEvent(event)
        QApplication.instance().quit()
