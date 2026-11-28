import json
import base64
from pathlib import Path
import numpy as np
import pytest
from PySide6.QtWidgets import QDialog, QMessageBox
from liquidcompanion import chat, providers
from liquidcompanion.desktop import Pet
from liquidcompanion.runtime import Brain, StateStore
from liquidcompanion.settings import Settings
from liquidcompanion.vision import Perception
from liquidcompanion.control import initial_options


@pytest.mark.parametrize("mode", ["preview", "cancel", "send"])
def test_preview_consent_and_exact_image_question(app, tmp_path, monkeypatch, mode):
    cfg = Settings.load(Path(__file__).resolve().parents[1] / "config/default.toml")
    pet = Pet(Brain(cfg.weights), StateStore(tmp_path / "db"), cfg)
    pet.show()
    c = pet.chat
    c.show()
    pet.apply_options({**initial_options(), "proactive": False})
    assert not pet.options["vision"]
    c.credentials.save("openai", c.options, "synthetic-screen-test")
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.Yes)
    pet.vision.foreground = lambda: (3, "liquidcompanion")
    pet.vision.sensitive_visible = lambda exclusions: False
    monkeypatch.setattr(
        pet.vision.screens,
        "grab",
        lambda monitor: np.full((80, 120, 4), [0, 200, 0, 255], np.uint8),
    )
    question = "当前屏幕是什么颜色？"
    c.input.setText(question)
    previews = []

    class Preview:
        def __init__(self, parent, jpeg, status, q, dest):
            previews.append(jpeg)
            assert "120×80" in status and q == question
            assert (not dest) if mode == "preview" else c.options["vision_model"] in dest

        def exec(self):
            return QDialog.Accepted if mode == "send" else QDialog.Rejected

        def deleteLater(self):
            pass

    monkeypatch.setattr(chat, "FramePreview", Preview)
    calls = []

    def post(url, body, headers, timeout):
        content = body["messages"][0]["content"]
        assert json.loads(content[0]["text"].split("\nReturn a JSON")[0])["question"] == question
        assert base64.b64decode(content[1]["image_url"]["url"].split(",", 1)[1]) == previews[0]
        assert body["model"] == c.options["vision_model"]
        calls.append(1)
        return {"choices": [{"message": {"content": "green"}}]}

    monkeypatch.setattr(providers, "post", post)
    if mode == "preview":
        c.screen(True)
    else:
        c.send()
    c.capture_timer.stop()
    c.capture()
    assert len(previews) == 1 and c.isVisible() and not pet.options["vision"]
    if mode == "send":
        result = c.future.result(timeout=5)
        assert result.ok and result.text == "green"
        c.finish()
    assert len(calls) == (mode == "send")
    pet.close()


def test_capture_failure_states_and_manual_privacy():
    opts = {"vision": False, "monitor": 4, "excluded": ["vault.exe"], "fast_s": 1, "slow_s": 6}
    app = [(1, "vault.exe")]

    class Missing:
        def grab(self, monitor):
            raise ValueError("显示器 4 不可用")

    p = Perception(opts, lambda: app[0], Missing())
    assert p.capture() is None and "关闭" in p.status
    assert p.capture(manual=True) is None and "排除" in p.status
    app[0] = None
    assert p.capture(manual=True) is None and "前台" in p.status
    app[0] = (2, "book.exe")
    assert p.capture(manual=True) is None and "显示器 4" in p.status
    assert p.last is None and p.scene.label == "unknown"


def test_manual_chat_during_proactive_and_failed_reply(app, tmp_path, monkeypatch):
    from threading import Event
    from liquidcompanion.providers import Reply

    entered, release = Event(), Event()

    def service(*args, proactive, key_override):
        if proactive:
            entered.set()
            assert release.wait(5)
            return Reply("主动建议", 0.55, 12, "openai")
        if args[2] == "手动问题":
            return Reply("手动回答", 0.61, 9, "openai")
        return Reply("HTTP 403 · 模型权限不足", source="openai", ok=False)

    cfg = Settings.load(Path(__file__).resolve().parents[1] / "config/default.toml")
    pet = Pet(Brain(cfg.weights), StateStore(tmp_path / "db"), cfg)
    monkeypatch.setattr(chat, "reason", service)
    c = pet.chat
    try:
        assert c.submit("主动建议", proactive=True) and entered.wait(5)
        assert c.submit("手动问题") and c.future.result(timeout=5).ok
        c.finish()
        assert c.history == ["手动问题", "手动回答"] and not c.auto_future.done()
        assert c.submit("第二个问题") and not c.future.result(timeout=5).ok
        c.finish()
        assert c.history == ["手动问题", "手动回答"] and pet.social.insight == 0.61
        assert c.log.toPlainText().endswith("openai · HTTP 403 · 模型权限不足")
    finally:
        release.set()
        if c.auto_future:
            c.auto_future.result(timeout=5)
        pet.close()
