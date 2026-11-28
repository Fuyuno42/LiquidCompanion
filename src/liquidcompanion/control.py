"""Desktop resource sampling and unified, persistent feature switches."""

import tomllib
from pathlib import Path

import psutil
from PySide6.QtWidgets import (
    QCheckBox,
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
        form = QFormLayout(self)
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
            form.addRow(label, w)
            self.fields[key] = w
        reset = QPushButton("恢复默认设置")
        reset.clicked.connect(lambda: self.populate(initial_options()))
        form.addRow(reset)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.apply)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        values = initial_options()
        for key in self.fields:
            values[key] = pet.store.preferences.get(key, values[key])
        self.populate(values)

    def populate(self, values):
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

    def apply(self):
        values = {}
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
        self.pet.apply_options(values)
        self.accept()
