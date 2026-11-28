"""Train on generated sequences and select checkpoints on an independent validation set."""
import argparse
import csv
import os
import tempfile
from pathlib import Path

import torch

from liquidcompanion.networks import KINDS, Network
from liquidcompanion.synthetic import dataset


def train(kind, width, seed, steps, root):
    torch.manual_seed(seed)
    net = Network(kind, width)
    optimizer = torch.optim.Adam(net.parameters(), lr=.008)
    train_x, train_dt, train_y = dataset(1000 + seed, 512, 20)
    val_x, val_dt, val_y = dataset(2000 + seed, 96, 24)
    history = []
    best = float("inf")
    for step in range(1, steps + 1):
        ids = torch.randint(len(train_x), (16,))
        pred = net.rollout(train_x[ids], train_dt[ids])
        loss = (pred - train_y[ids]).square().mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        if step % 30 == 0 or step == steps:
            with torch.no_grad():
                val = (net.rollout(val_x, val_dt) - val_y).square().mean().item()
            history.append((step, loss.item(), val))
            if val < best:
                best = val
                target = root / f"models/{kind}-{width}-{seed}.pt"
                with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
                    temp_path = Path(tmp.name)
                try:
                    torch.save(dict(format=1, kind=kind, hidden_size=width, seed=seed,
                                    step=step, weights=net.state_dict()), temp_path)
                    os.replace(temp_path, target)
                finally:
                    temp_path.unlink(missing_ok=True)
    with (root / f"reports/train-{kind}-{width}-{seed}.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("step", "batch_mse", "validation_mse"))
        writer.writerows(history)
    print(kind, width, seed, "validation mse", best, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", nargs="+", choices=KINDS, default=KINDS)
    parser.add_argument("--hidden-size", type=int, choices=(32, 64), default=32)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43])
    parser.add_argument("--steps", type=int, default=210)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = Path(__file__).resolve().parents[1]
    for folder in ("models", "reports"):
        (root / folder).mkdir(exist_ok=True)
    for seed in args.seeds:
        for kind in args.kind:
            train(kind, args.hidden_size, seed, args.steps, root)
