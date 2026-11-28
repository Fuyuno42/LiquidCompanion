import numpy as np

from liquidcompanion.runtime import Brain
from liquidcompanion.vision import Encoder, LABELS, Perception
from train_vision import frame


def test_visual_classification():
    rng = np.random.default_rng(290)
    encoder = Encoder()
    correct = sum(encoder.analyze(frame(label, rng), None, "", 0)[0].label == label
                  for label in LABELS for _ in range(10))
    assert correct >= 54


def test_sampling_privacy_and_lnn(model_path):
    rng = np.random.default_rng(52)
    frames = [frame(label, rng) for label in ("reading", "coding")]
    calls = []
    class Source:
        def grab(self, monitor):
            calls.append(monitor)
            return frames[len(calls)-1]
    window = [(1, "book.exe")]
    opts = dict(vision=True, monitor=2, excluded=["vault.exe"], fast_s=1., slow_s=6.)
    p = Perception(opts, lambda: window[0], Source())
    p.poll(0, 0)
    p.poll(3, 0)
    scene = p.poll(6, 0)
    assert calls == [2,2] and p.next == 7 and scene.change > .1
    a, b = Brain(model_path), Brain(model_path)
    assert a.step([0]*7, 1.) != b.step(scene.fuse([0]*7), 1.)
    window[0] = (2, "vault.exe")
    assert p.poll(7, 0).label == "unknown" and p.last is None
    opts["vision"] = False
    assert p.capture() is None and len(calls) == 2
