"""Stateful online inference and one local, model-specific SQLite checkpoint."""

import hashlib
import io
import json
import math
import sqlite3
from pathlib import Path

import torch

from .behavior import choose
from .features import CONTEXT, ENV, NEUTRAL
from .networks import load_network


class Brain:
    def __init__(self, model_path: Path):
        weights = model_path.read_bytes()
        self.network = load_network(io.BytesIO(weights))
        self.identity = hashlib.sha256(weights).hexdigest()
        self.reset()

    def reset(self):
        self.hidden, self.output = self.network.initial()
        self.inputs = None

    @property
    def behavior(self):
        return choose(self.output[0, :5].tolist())

    @torch.inference_mode()
    def step(self, environment, seconds, context=NEUTRAL):
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("Elapsed seconds must be finite and positive")
        if len(environment) != len(ENV) or not all(0 <= x <= 1 for x in environment):
            raise ValueError("Expected seven normalized environmental features")
        if self.network.outputs == 8:
            if len(context) != len(CONTEXT) or not all(0 <= x <= 1 for x in context):
                raise ValueError("Invalid interaction context")
            environment = [*environment, *context]
        inputs = torch.cat((torch.tensor([environment], dtype=torch.float32), self.output), -1)
        self.output, self.hidden = self.network(inputs, self.hidden, torch.tensor([[seconds]]))
        self.inputs = inputs
        return self.output[0].tolist()

    @torch.inference_mode()
    def tau(self):
        if self.inputs is None:
            return None
        return self.network.effective_tau(self.inputs, self.hidden)


class StateStore:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        from .database import migrate, Preferences

        self.path = path
        migrate(self.db, path)
        self.preferences = Preferences(self.db)
        with self.db:
            self.db.execute(
                "CREATE TABLE IF NOT EXISTS checkpoint "
                "(id INTEGER PRIMARY KEY CHECK(id=1), model TEXT, payload TEXT)"
            )

    def save(self, brain):
        data = [brain.hidden.tolist(), brain.output.tolist()]
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO model_checkpoint SELECT model,payload "
                "FROM checkpoint WHERE model != ?",
                (brain.identity,),
            )
            self.db.execute(
                "INSERT OR REPLACE INTO checkpoint VALUES (1, ?, ?)",
                (brain.identity, json.dumps(data, allow_nan=False)),
            )

    def restore(self, brain):
        row = self.db.execute(
            "SELECT payload FROM checkpoint WHERE id=1 AND model=?", (brain.identity,)
        ).fetchone()
        if row is None:
            row = self.db.execute(
                "SELECT payload FROM model_checkpoint WHERE model=?", (brain.identity,)
            ).fetchone()
        if row is None:
            return False
        h, y = (torch.tensor(item, dtype=torch.float32) for item in json.loads(row[0]))
        if (
            h.shape != brain.hidden.shape
            or y.shape != brain.output.shape
            or not torch.isfinite(h).all()
            or not ((0 <= y) & (y <= 1)).all()
        ):
            raise ValueError("Invalid saved state")
        brain.hidden, brain.output, brain.inputs = h, y, None
        return True

    def clear(self):
        with self.db:
            self.db.execute("DELETE FROM checkpoint")
            self.db.execute("DELETE FROM model_checkpoint")

    def close(self):
        self.db.close()
