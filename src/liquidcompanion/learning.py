"""Feedback, bounded replay, isolated readout training and validated model activation."""

import copy
import hashlib
import json
import math
import os
import tempfile
import time
import tomllib
from pathlib import Path

import torch
from .behavior import ANCHORS, NAMES
from .curriculum import social_data
from .networks import load_network
from .runtime import Brain

CONFIG = Path(__file__).resolve().parents[2] / "config/learning.toml"
QUALITY = {
    "positive": 1.0,
    "negative": 1.0,
    "active": 0.55,
    "refused": 1.0,
    "ignored": 0.0,
    "corrected": 1.0,
}


def defaults():
    with CONFIG.open("rb") as f:
        return tomllib.load(f)


def example(kind, hidden, output, correction=None):
    quality = QUALITY[kind]
    target = list(output)
    mask = [0.0] * len(target)
    if kind == "corrected":
        target[:5] = ANCHORS[NAMES.index(correction)]
        mask[:5] = [1.0] * 5
    elif kind != "ignored":
        target[4] = 0.88 if kind in ("positive", "active") else 0.12
        mask[4] = 1.0
    return (list(hidden), target, mask, quality)


def loss(net, tensors, ids):
    hidden, targets, masks, weights = (t[ids] for t in tensors)
    predicted = net.readout(hidden).sigmoid()
    errors = ((predicted - targets).square() * masks).sum(1) / masks.sum(1).clamp_min(1)
    return (weights * errors).sum() / weights.sum().clamp_min(0.001)


@torch.inference_mode()
def retention(net, data):
    env, dt, target = data
    return (net.rollout(env, dt) - target).square().mean().item()


def fit(current, original, rows, opt):
    """Chronological held-outs at both ends. The middle is the replay training set."""
    rows = [r for r in rows if r[3] > 0]
    if len(rows) < opt["minimum_samples"]:
        return None, {"accepted": False, "reason": "反馈样本不足", "samples": len(rows)}
    tensors = tuple(torch.tensor(v, dtype=torch.float32) for v in zip(*rows))
    candidate = copy.deepcopy(current)
    n = len(rows)
    edge = max(3, n // 6)
    train_ids = torch.arange(edge, n - edge)
    old_ids = torch.arange(edge)
    test_ids = torch.arange(n - edge, n)
    rng = torch.Generator().manual_seed(606 + n)
    optimizer = torch.optim.Adam(candidate.readout.parameters(), lr=opt["learning_rate"])
    for _ in range(opt["updates"]):
        ids = train_ids[torch.randint(len(train_ids), (opt["batch_size"],), generator=rng)]
        penalty = sum(
            (p - q.detach()).square().mean()
            for p, q in zip(candidate.readout.parameters(), current.readout.parameters())
        )
        objective = loss(candidate, tensors, ids) + 0.03 * penalty
        optimizer.zero_grad()
        objective.backward()
        torch.nn.utils.clip_grad_norm_(candidate.readout.parameters(), 1.0)
        optimizer.step()
    neutral = social_data(6601, 32, 20)
    with torch.no_grad():
        before, after = [loss(net, tensors, test_ids).item() for net in (current, candidate)]
        old_delta = (loss(candidate, tensors, old_ids) - loss(current, tensors, old_ids)).item()
        original_error = retention(original, neutral)
        candidate_error = retention(candidate, neutral)
        current_error = retention(current, neutral)
    ok = (
        after < before - 0.0005
        and old_delta <= 0.025
        and candidate_error <= original_error + opt["retention_tolerance"]
        and all(math.isfinite(v) for v in (after, old_delta, candidate_error))
    )
    return candidate if ok else None, dict(
        accepted=ok,
        reason="通过验证" if ok else "未通过验证，保留稳定模型",
        samples=n,
        before=before,
        after=after,
        old_delta=old_delta,
        retention_base=original_error,
        retention_before=current_error,
        retention_after=candidate_error,
    )


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Learner:
    def __init__(self, store, base_path):
        self.store = store
        self.base_path = base_path
        self.family = digest(base_path)
        self.folder = store.path.parent / "learned-models"
        self.options = defaults()
        self.enabled = store.preferences.get("learning", self.options["learning"])
        self.idle = store.preferences.get("idle_learning", self.options["idle_learning"])

    def active(self):
        row = self.store.db.execute(
            "SELECT model FROM active_model WHERE family=?", (self.family,)
        ).fetchone()
        return row[0] if row else self.family

    def path(self, identity):
        if identity == self.family:
            return self.base_path
        if len(identity) != 64 or any(c not in "0123456789abcdef" for c in identity):
            raise ValueError("Invalid weight identity")
        return self.folder / (identity + ".pt")

    def checkout(self):
        identity = self.active()
        while identity != self.family:
            try:
                path = self.path(identity)
                if digest(path) != identity:
                    raise ValueError("Weight checksum mismatch")
                return Brain(path)
            except (OSError, ValueError, RuntimeError):
                identity = self.rollback(identity)
        return Brain(self.base_path)

    def rollback(self, broken):
        db = self.store.db
        db.execute("BEGIN IMMEDIATE")
        try:
            row = db.execute(
                "SELECT parent FROM model_versions WHERE model=? AND family=?",
                (broken, self.family),
            ).fetchone()
            parent = row[0] if row and row[0] != broken else self.family
            db.execute(
                "UPDATE active_model SET model=? WHERE family=? AND model=?",
                (parent, self.family, broken),
            )
            db.commit()
        except BaseException:
            db.rollback()
            raise
        return self.active()

    def reset(self):
        with self.store.db:
            self.store.db.execute("DELETE FROM active_model WHERE family=?", (self.family,))
        return Brain(self.base_path)

    def record(self, kind, hidden, output, correction=None):
        if not self.enabled or len(output) != 8:
            return
        sample = example(kind, hidden, output, correction)
        db = self.store.db
        with db:
            db.execute(
                "INSERT INTO replay(family,kind,sample,created) VALUES(?,?,?,?)",
                (self.family, kind, json.dumps(sample, allow_nan=False), time.time()),
            )
            db.execute(
                "DELETE FROM replay WHERE family=? AND id NOT IN "
                "(SELECT id FROM replay WHERE family=? ORDER BY id DESC LIMIT ?)",
                (self.family, self.family, self.options["replay_capacity"]),
            )

    def samples(self):
        return [
            json.loads(row[0])
            for row in self.store.db.execute(
                "SELECT sample FROM replay WHERE family=? ORDER BY id", (self.family,)
            )
        ]

    def prepare(self, parent, rows):
        # Worker uses immutable inputs/files and never touches the live model or SQLite connection.
        model, metrics = fit(
            load_network(self.path(parent)), load_network(self.base_path), rows, self.options
        )
        if model is None:
            return parent, None, metrics
        self.folder.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.folder, suffix=".pt")
        os.close(fd)
        path = Path(tmp)
        try:
            torch.save(
                dict(
                    format=2,
                    kind=model.kind,
                    hidden_size=model.hidden_size,
                    input_size=21,
                    outputs=8,
                    weights=model.state_dict(),
                ),
                path,
            )
            identity = digest(path)
            os.replace(path, self.path(identity))
        finally:
            path.unlink(missing_ok=True)
        return parent, identity, metrics

    def activate(self, proposal):
        parent, identity, metrics = proposal
        if not self.enabled or not metrics["accepted"] or not identity:
            return None
        candidate = Brain(self.path(identity))
        if candidate.identity != identity:
            raise ValueError("Candidate checksum mismatch")
        probe = candidate.step([0.5] * 7, 1.0)
        if not all(math.isfinite(v) for v in probe):
            raise ValueError("Candidate smoke test failed")
        candidate.reset()
        db = self.store.db
        db.execute("BEGIN IMMEDIATE")
        try:
            if self.active() != parent:
                db.rollback()
                return None
            db.execute(
                "INSERT OR IGNORE INTO model_versions VALUES(?,?,?,?,?)",
                (identity, self.family, parent, json.dumps(metrics), time.time()),
            )
            db.execute("INSERT OR REPLACE INTO active_model VALUES(?,?)", (self.family, identity))
            db.commit()
        except BaseException:
            db.rollback()
            raise
        return candidate
