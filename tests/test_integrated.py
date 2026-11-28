from pathlib import Path
from liquidcompanion.control import SettingsDialog, initial_options
from liquidcompanion.desktop import Pet
from liquidcompanion.runtime import Brain, StateStore
from liquidcompanion.settings import Settings

ROOT = Path(__file__).resolve().parents[1]


def test_settings_and_full_offline_loop(app, tmp_path):
    cfg = Settings.load(ROOT / "config/default.toml")
    pet = Pet(Brain(cfg.weights), StateStore(tmp_path / "state.sqlite3"), cfg)
    options = initial_options()
    options.update(
        provider="offline",
        vision=False,
        learning=True,
        memory=True,
        proactive=False,
        idle_learning=False,
    )
    pet.apply_options(options)
    pet.tick()
    pet.respond(True)
    assert len(pet.adapt.learner.samples()) == 1
    pet.adapt.invitation = pet.adapt.snapshot()
    pet.adapt.tick(100000, 0.0)
    assert pet.adapt.learner.samples()[-1][3] == 0
    pet.resources.pressure = True
    pet.adapt.start()
    assert pet.adapt.future is None
    assert pet.chat.submit("当前状态")
    pet.chat.future.result(timeout=5)
    pet.chat.finish()
    assert "offline" in pet.chat.log.toPlainText()
    dialog = SettingsDialog(pet)
    dialog.populate(initial_options())
    dialog.apply()
    assert not pet.adapt.learner.enabled and pet.chat.options["provider"] == "openai"
    assert pet.social.proactive
    pet.close()


def test_manual_training_in_live_desktop_and_restart(app, tmp_path):
    from test_learning import samples

    cfg = Settings.load(ROOT / "config/default.toml")
    path = tmp_path / "state.sqlite3"
    pet = Pet(Brain(cfg.weights), StateStore(path), cfg)
    options = initial_options()
    options.update(learning=True, proactive=False)
    pet.apply_options(options)
    learner = pet.adapt.learner
    for hidden, y, _, _ in samples():
        learner.record("positive", hidden, y)
    pet.resources.pressure = False
    pet.adapt.start()
    pet.adapt.future.result(timeout=15)
    pet.adapt.tick(1500, 0.0)
    assert pet.brain.identity == learner.active() != learner.family
    ident = pet.brain.identity
    pet.close()
    restarted = Pet(Brain(cfg.weights), StateStore(path), cfg)
    assert restarted.brain.identity == ident
    restarted.adapt.reset()
    assert restarted.brain.identity == learner.family
    restarted.close()


def test_vision_memory_cognition_feedback_path(app, tmp_path, monkeypatch):
    import numpy as np
    from train_vision import frame
    from liquidcompanion import chat
    from liquidcompanion.cognition import reason, usage
    from liquidcompanion.providers import Reply

    cfg = Settings.load(ROOT / "config/default.toml")
    pet = Pet(Brain(cfg.weights), StateStore(tmp_path / "db"), cfg)
    options = initial_options()
    options.update(
        vision=True, provider="compatible", share_memory=True, learning=True, proactive=False
    )
    pet.apply_options(options)
    if pet.sampler.system:
        monkeypatch.setattr(pet.sampler.system, "idle_seconds", lambda: 0.0)
    pet.vision.foreground = lambda: (3, "code.exe")
    pet.vision.sensitive_visible = lambda _: False
    monkeypatch.setattr(
        pet.vision.screens, "grab", lambda monitor: frame("coding", np.random.default_rng(23))
    )

    class Service:
        name = "compatible"

        def generate(self, prompt, jpeg):
            assert "coding" in prompt and "interaction preference" in prompt
            return Reply("专注中", 0.83, 24, "compatible")

    monkeypatch.setattr(
        chat, "reason", lambda *args, **kwargs: reason(*args, provider=Service(), **kwargs)
    )
    pet.tick()
    assert pet.vision.scene.label == "coding"
    pet.respond(True)
    assert len(pet.adapt.learner.samples()) == 1
    assert pet.chat.submit("coding")
    assert pet.chat.future.result(timeout=5).source == "compatible"
    pet.chat.finish()
    pet.tick()
    assert abs(pet.brain.inputs[0, 12].item() - 0.83) < 1e-6
    assert usage(pet.store.db)[1][:2] == (1, 24)
    pet.close()
