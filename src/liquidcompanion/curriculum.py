"""Synthetic interaction targets shared by offline training and retention probes."""

import torch
from .synthetic import dataset


def social_data(seed, n, length=16):
    x, dt, basic = dataset(seed, n, length)
    rng = torch.Generator().manual_seed(seed + 30)
    contexts = torch.rand(n, 1, 6, generator=rng).expand(-1, length, -1).clone()
    contexts[:, :, 0] = (x[:, :, 1] + 0.2 * contexts[:, :, 0]).clamp(0, 1)
    c = contexts
    target = basic.clone()
    target[:, :, 4] = (
        0.33 * basic[:, :, 4]
        + 0.30 * c[:, :, 1]
        + 0.33 * c[:, :, 4]
        + 0.18 * x[:, :, 2]
        + 0.13 * c[:, :, 3]
        - 0.47 * c[:, :, 0]
        - 0.30 * c[:, :, 2]
        + 0.08 * (c[:, :, 5] - 0.5)
    ).clamp(0.02, 0.98)
    target[:, :, 3] = (0.8 * basic[:, :, 3] + 0.12 * c[:, :, 4] + 0.08 * c[:, :, 5]).clamp(0, 1)
    extra = torch.stack(
        (
            0.15 + 0.7 * x[:, :, 2] + 0.1 * (1 - x[:, :, 3]),
            c[:, :, 3],
            0.20 + 0.30 * c[:, :, 3] + 0.30 * c[:, :, 4] + 0.12 * c[:, :, 5] - 0.15 * c[:, :, 2],
        ),
        -1,
    )
    return torch.cat((x, c), -1), dt, torch.cat((target, extra.clamp(0, 1)), -1)
