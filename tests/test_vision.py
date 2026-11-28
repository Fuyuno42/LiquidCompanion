import numpy as np

from liquidcompanion.runtime import Brain
from liquidcompanion.vision import Encoder, LABELS, Perception
from train_vision import frame


def test_visual_classification():
    rng = np.random.default_rng(290)
    encoder = Encoder()
    correct = sum(
        encoder.analyze(frame(label, rng), None, "", 0)[0].label == label
        for label in LABELS
        for _ in range(10)
    )
    assert correct >= 54


def test_sampling_privacy_and_lnn(model_path):
    rng = np.random.default_rng(52)
    frames = [frame(label, rng) for label in ("reading", "coding")]
    calls = []

    class Source:
        def grab(self, monitor):
            calls.append(monitor)
            return frames[len(calls) - 1]

    window = [(1, "book.exe")]
    opts = dict(vision=True, monitor=2, excluded=["vault.exe"], fast_s=1.0, slow_s=6.0)
    p = Perception(opts, lambda: window[0], Source())
    p.poll(0, 0)
    p.poll(3, 0)
    scene = p.poll(6, 0)
    assert calls == [2, 2] and p.next == 7 and scene.change > 0.1
    a, b = Brain(model_path), Brain(model_path)
    assert a.step([0] * 7, 1.0) != b.step(scene.fuse([0] * 7), 1.0)
    window[0] = (2, "vault.exe")
    assert p.poll(7, 0).label == "unknown" and p.last is None
    opts["vision"] = False
    assert p.capture() is None and len(calls) == 2


def test_visible_sensitive_window_blocks_even_when_foreground_changes():
    options = dict(vision=True, monitor=1, excluded=["vault.exe"], fast_s=1.0, slow_s=4.0)

    class Source:
        calls = 0

        def grab(self, monitor):
            self.calls += 1
            return np.ones((20, 20, 3), dtype=np.uint8)

    source = Source()
    blocked = iter([True, False, True])
    p = Perception(options, lambda: (1, "editor.exe"), source, lambda names: next(blocked))
    assert p.capture() is None and source.calls == 0
    assert p.capture() is None and source.calls == 1 and p.last is None


def test_passive_video_and_idle_conditions():
    rng = np.random.default_rng(82)
    enc = Encoder()
    still = frame("coding", rng)
    _, previous = enc.analyze(still, None, "code.exe", 0.)
    assert enc.analyze(still, previous, "code.exe", 240.)[0].label == "idle"
    video = frame("video", rng)
    assert enc.analyze(video, previous, "vlc.exe", 240.)[0].label == "video"
