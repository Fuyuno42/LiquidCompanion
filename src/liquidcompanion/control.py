"""Desktop resource sampling and unified, persistent feature switches."""

import os
import sys
import tomllib
from PySide6.QtCore import QTimer, Qt
from .api_errors import explain
from .diagnostics import MODEL_CHOICES, VISION_MODELS, diagnose
from .providers import validate_endpoint
from pathlib import Path

import psutil
from PySide6.QtWidgets import (
    QCheckBox,
    QLabel,
    QTabWidget,
    QVBoxLayout,
    QWidget,
    QHBoxLayout,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QLineEdit,
    QPushButton,
    QSpinBox,
)

ROOT = Path(__file__).resolve().parents[2] / "config"


def initial_options():
    result = {"memory": True}
    for name in ("vision", "social", "cognition", "learning"):
        with (ROOT / (name + ".toml")).open("rb") as f:
            result.update(tomllib.load(f))
    result.update(
        compatible_url=os.getenv("COMPAT_BASE_URL", ""),
        ollama_url=os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434"),
    )
    return result


class Resources:
    def __init__(self):
        self.process = psutil.Process()
        self.process.cpu_percent()
        self.next = 0.0
        self.cpu = self.rss = self.latency = 0.0
        self.pressure = False

    def sample(self, now):
        if now >= self.next:
            self.cpu = self.process.cpu_percent()
            self.rss = self.process.memory_info().rss / 2**20
            self.pressure = (
                psutil.virtual_memory().available < 512 * 2**20 or psutil.cpu_percent() > 90
            )
            self.next = now + 5


FIELDS = (
    ("vision", "本地屏幕感知", bool),
    ("monitor", "显示器编号", (1, 32)),
    ("fast_s", "动态图像间隔（秒）", (0.25, 60.0)),
    ("slow_s", "静态图像间隔（秒）", (1.0, 600.0)),
    ("excluded", "排除的前台进程（逗号分隔）", list),
    ("proactive", "允许主动交互", bool),
    ("dnd", "勿扰", bool),
    ("outgoing", "基础外向程度", (0.0, 1.0)),
    ("cooldown_s", "主动交互冷却（秒）", (10, 86400)),
    ("memory", "启用长期记忆", bool),
    ("provider", "认知服务", ("offline", "ollama", "openai", "compatible", "gemini")),
    ("auto_cognition", "允许桌宠主动调用在线认知", bool),
    ("share_memory", "允许向选定云服务发送相关记忆", bool),
    ("daily_calls", "每日请求上限", (0, 10000)),
    ("daily_tokens", "每日 Token 预算", (0, 10000000)),
    ("learning", "记录反馈并允许增量训练", bool),
    ("idle_learning", "允许空闲时自动训练", bool),
)


class SettingsDialog(QDialog):
    def __init__(self, pet):
        super().__init__(pet)
        self.setWindowTitle("LiquidCompanion 设置")
        self.pet = pet
        self.fields = {}
        root = QVBoxLayout(self)
        tabs = QTabWidget(self)
        root.addWidget(tabs)
        api_page = QWidget()
        general = QWidget()
        tabs.addTab(api_page, "认知服务")
        tabs.addTab(general, "桌宠与感知")
        api = QFormLayout(api_page)
        other = QFormLayout(general)
        self.diagnostic_job = None
        self.poller = QTimer(self)
        self.poller.timeout.connect(self.show_diagnosis)
        self.poller.setInterval(100)
        for key, label, kind in FIELDS:
            if kind is bool:
                w = QCheckBox()
            elif kind is list:
                w = QLineEdit()
            elif isinstance(kind[0], str):
                w = QComboBox()
                w.addItems(kind)
            else:
                w = QSpinBox() if isinstance(kind[0], int) else QDoubleSpinBox()
                w.setRange(*kind)
            (
                api
                if key
                in ("provider", "auto_cognition", "share_memory", "daily_calls", "daily_tokens")
                else other
            ).addRow(label, w)
            self.fields[key] = w
        self.model = QComboBox()
        self.model.setEditable(True)
        self.vision_model = QComboBox()
        self.vision_model.addItems(VISION_MODELS)
        self.endpoint = QLineEdit()
        self.secret = QLineEdit()
        self.secret.setEchoMode(QLineEdit.Password)
        self.secret.setPlaceholderText("留空沿用已保存的 Key 或环境变量")
        api.addRow("对话模型", self.model)
        api.addRow("GPT 视觉模型", self.vision_model)
        api.addRow("服务地址（兼容 / Ollama）", self.endpoint)
        api.addRow("API Key", self.secret)
        if sys.platform != "win32":
            api.addRow(QLabel("本平台输入的 Key 仅保留在当前会话。"))
        probes = QHBoxLayout()
        for title, visual in (("测试 API 连接", False), ("测试视觉理解（合成图）", True)):
            button = QPushButton(title)
            button.clicked.connect(lambda checked=False, v=visual: self.test_service(v))
            probes.addWidget(button)
        api.addRow(probes)
        self.outcome = QLabel()
        self.outcome.setTextFormat(Qt.PlainText)
        self.outcome.setWordWrap(True)
        api.addRow(self.outcome)
        self.fields["provider"].currentTextChanged.connect(self.select_service)
        reset = QPushButton("恢复默认设置")
        reset.clicked.connect(lambda: self.populate(initial_options()))
        root.addWidget(reset)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Save).setText("保存配置")
        buttons.accepted.connect(self.apply)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        values = initial_options()
        for key in values:
            values[key] = pet.store.preferences.get(key, values[key])
        self.populate(values)

    def populate(self, values):
        self.drafts = dict(values)
        self.current = None
        for key, w in self.fields.items():
            v = values[key]
            if isinstance(w, QCheckBox):
                w.setChecked(v)
            elif isinstance(w, QLineEdit):
                w.setText(", ".join(v))
            elif isinstance(w, QComboBox):
                w.setCurrentText(v)
            else:
                w.setValue(v)

        self.select_service(values["provider"])
        self.vision_model.setCurrentText(values["vision_model"])

    def remember_draft(self):
        if self.current in MODEL_CHOICES:
            self.drafts[self.current + "_model"] = self.model.currentText().strip()
            if self.current in ("compatible", "ollama"):
                self.drafts[self.current + "_url"] = self.endpoint.text().strip()

    def select_service(self, name):
        self.remember_draft()
        self.current = name
        self.secret.clear()
        self.secret.setEnabled(name in ("openai", "gemini", "compatible"))
        self.model.clear()
        self.model.setEnabled(name != "offline")
        self.vision_model.setEnabled(name == "openai")
        self.endpoint.setEnabled(name in ("compatible", "ollama"))
        self.endpoint.setText(self.drafts.get(name + "_url", ""))
        if name in MODEL_CHOICES:
            self.model.addItems(MODEL_CHOICES[name])
            self.model.setCurrentText(self.drafts[name + "_model"])

    def options(self):
        self.remember_draft()
        values = {k: v for k, v in self.drafts.items() if k.endswith(("_model", "_url"))}
        values["vision_model"] = self.vision_model.currentText()
        for name in ("compatible", "ollama"):
            if values.get(name + "_url"):
                validate_endpoint(values[name + "_url"], name)
        for key, w in self.fields.items():
            if isinstance(w, QCheckBox):
                v = w.isChecked()
            elif isinstance(w, QLineEdit):
                v = [s.strip().lower() for s in w.text().split(",") if s.strip()]
            elif isinstance(w, QComboBox):
                v = w.currentText()
            else:
                v = w.value()
            values[key] = v
        values["slow_s"] = max(values["fast_s"], values["slow_s"])
        return values

    def apply(self):
        try:
            values = self.options()
            self.pet.chat.credentials.save(values["provider"], values, self.secret.text())
            self.pet.apply_options(values)
        except (OSError, ValueError) as error:
            self.outcome.setText(explain(error, self.secret.text()))
            return
        self.secret.clear()
        self.accept()

    def test_service(self, visual):
        if self.diagnostic_job:
            return
        try:
            options = {**self.pet.chat.options, **self.options()}
            self.diagnostic_job = self.pet.chat.pool.submit(
                diagnose,
                self.pet.store.path,
                options,
                self.pet.chat.credentials,
                key=self.secret.text().strip() or None,
                visual=visual,
            )
            self.outcome.setText("正在测试所选模型…")
            self.poller.start()
        except (OSError, ValueError) as error:
            self.outcome.setText(explain(error, self.secret.text()))

    def show_diagnosis(self):
        if self.diagnostic_job and self.diagnostic_job.done():
            try:
                reply = self.diagnostic_job.result()
                self.outcome.setText(f"{reply.source} · {reply.text}")
            except Exception as error:
                self.outcome.setText(explain(error, self.secret.text()))
            self.poller.stop()
            self.diagnostic_job = None
