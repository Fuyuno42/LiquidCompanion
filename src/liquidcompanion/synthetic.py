"""Synthetic interaction curriculum; this module is never imported by the desktop."""
import numpy as np
import torch

from .behavior import ANCHORS

# Mouse activity, keyboard activity, idle, click probability, focus-change probability.
CONTEXTS = np.array([
    [.13, .03, .16, .00, .01],   # light activity
    [.22, .85, .01, .00, .02],   # typing
    [.88, .13, .01, .00, .84],   # exploring windows
    [.32, .04, .02, .90, .04],   # playing with pet
    [.00, .00, .97, .00, .00],   # extended absence
    [.02, .00, .61, .00, .00],   # short break
])


def dataset(seed, count, length=24):
    rng = np.random.default_rng(seed)
    modes = rng.integers(6, size=count)
    phases = rng.uniform(0, np.pi * 2, count)
    prev = np.full((count, 5), .5)
    env, intervals, targets = [], [], []
    for _ in range(length):
        modes = np.where(rng.random(count) < .12, rng.integers(6, size=count), modes)
        raw = CONTEXTS[modes]
        activity = np.clip(raw[:, :3] + rng.normal(0, .035, (count, 3)), 0, 1)
        events = rng.random((count, 2)) < raw[:, 3:]
        dt = rng.uniform(.3, 2.3, (count, 1))
        phases += dt[:, 0] * (2 * np.pi / 86400)
        clock = np.stack((np.sin(phases), np.cos(phases)), axis=1) * .5 + .5
        env.append(np.column_stack((activity, events, clock)))
        intervals.append(dt)
        target = np.array(ANCHORS)[modes].copy()
        target[:, 2] += .04 * (1 - 2 * clock[:, 1])
        # Hand-authored teacher with separate settling times, used only as supervision.
        prev = prev + (target - prev) * -np.expm1(-dt / np.array([1.2, 2, 4, 3, 3.5]))
        targets.append(prev)
    return tuple(torch.tensor(np.stack(stream, axis=1), dtype=torch.float32)
                 for stream in (env, intervals, targets))
