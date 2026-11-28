"""Shared feature order and normalization for aggregate desktop activity."""

import math
from dataclasses import dataclass

STATES = ("Attention", "Curiosity", "Energy", "Mood", "Social Drive")
ENV = ("mouse", "keyboard", "idle", "interaction", "window", "clock_sin", "clock_cos")
TRAITS = STATES + ("Boredom", "Familiarity", "Confidence")
CONTEXT = ("busy", "outgoing", "rejection", "familiar", "preference", "insight")
NEUTRAL = (0.0, 0.5, 0.0, 0.0, 0.5, 0.5)
INPUT_SIZE = len(ENV) + len(STATES)


@dataclass
class Activity:
    pointer_distance: float = 0.0
    keyboard_packets: int = 0
    idle_seconds: float = 0.0
    interactions: int = 0
    window_changes: int = 0


def normalize(sample: Activity, seconds: float, hour: float) -> list[float]:
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Sampling interval must be finite and positive")
    phase = hour * math.tau / 24
    values = (
        sample.pointer_distance / seconds / 700,
        sample.keyboard_packets / seconds / 14,
        math.log1p(max(0, sample.idle_seconds)) / math.log1p(300),
        float(sample.interactions > 0),
        float(sample.window_changes > 0),
        (1 + math.sin(phase)) / 2,
        (1 + math.cos(phase)) / 2,
    )
    return [min(1.0, max(0.0, value)) for value in values]
