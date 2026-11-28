"""Local working, episodic, semantic and procedural memories with bounded influence."""

import json
import time
from datetime import datetime
from pathlib import Path

from .vision import APP_HINTS, LABELS

KINDS = ("working", "episodic", "semantic", "procedural")
HALF_LIFE = {
    "working": 1800,
    "episodic": 7 * 86400,
    "semantic": 90 * 86400,
    "procedural": 30 * 86400,
}
FIELDS = ("kind", "key", "text", "value", "importance", "count", "updated", "archived")


class Memory:
    def __init__(self, db):
        self.db = db
        self.last_scene = None
        self.last_seen = 0.0

    def remember(self, kind, key, text, value, importance, now):
        if kind not in KINDS or not (0 <= value <= 1 and 0 < importance <= 1):
            raise ValueError("Invalid memory")
        self.db.execute(
            """
            INSERT INTO memory(kind,key,text,value,importance,count,updated,archived)
            VALUES(?,?,?,?,?,1,?,0)
            ON CONFLICT(kind,key) DO UPDATE SET text=excluded.text,
              value=memory.value + (excluded.value-memory.value)/min(memory.count+1,12),
              importance=max(memory.importance,excluded.importance), count=memory.count+1,
              updated=excluded.updated,archived=0
            """,
            (kind, key, text, value, importance, now),
        )

    def observe(self, scene, app, busy, now):
        if scene not in LABELS:
            scene = "unknown"
        changed = self.last_scene != scene
        if not changed and now - self.last_seen < 60:
            return
        hour = datetime.fromtimestamp(now).hour
        # Only explicitly known software families may be persisted, never arbitrary process names.
        family = APP_HINTS.get(app, "other")
        with self.db:
            self.remember("working", "current", scene, busy, 0.3, now)
            self.remember("procedural", f"hour/{hour}", f"busy at {hour}:00", busy, 0.65, now)
            self.remember("procedural", f"app/{family}/{hour}", family, busy, 0.55, now)
            if changed:
                self.remember("episodic", f"visit/{scene}/{hour}", scene, busy, 0.35, now)
            for kind, lifetime in HALF_LIFE.items():
                self.db.execute(
                    "UPDATE memory SET archived=1 WHERE kind=? AND updated<? AND archived=0",
                    (kind, now - lifetime * 4),
                )
        self.last_scene, self.last_seen = scene, now

    def feedback(self, scene, accepted, now):
        scene = scene if scene in LABELS else "unknown"
        with self.db:
            self.remember(
                "episodic",
                f"response/{scene}/{int(accepted)}",
                "accepted" if accepted else "declined",
                float(accepted),
                0.85,
                now,
            )
            self.remember(
                "semantic",
                "preference/" + scene,
                "interaction preference",
                float(accepted),
                0.95,
                now,
            )

    def recall(self, search="", limit=30, now=None):
        now = time.time() if now is None else now
        terms = search.casefold().split()
        ranked = []
        for item in self.items(active_only=True):
            text = (item["key"] + " " + item["text"]).casefold()
            matches = sum(term in text for term in terms)
            if terms and not matches:
                continue
            age = max(0.0, now - item["updated"])
            score = item["importance"] * 0.5 ** (age / HALF_LIFE[item["kind"]])
            ranked.append((matches + score, item))
        ranked.sort(key=lambda pair: pair[0], reverse=True)
        return [row for _, row in ranked[:limit]]

    def signals(self, scene, now):
        def signal(kind, key):
            row = self.db.execute(
                "SELECT value,count,updated FROM memory WHERE kind=? AND key=? AND archived=0",
                (kind, key),
            ).fetchone()
            if not row:
                return 0.5, 0.0
            value, count, updated = row
            strength = min(1.0, count / 4) * 0.5 ** (max(0, now - updated) / HALF_LIFE[kind])
            return 0.5 + (value - 0.5) * strength, strength

        preference, familiarity = signal("semantic", "preference/" + scene)
        routine, _ = signal("procedural", f"hour/{datetime.fromtimestamp(now).hour}")
        return preference, familiarity, routine

    def items(self, active_only=False):
        sql = "SELECT " + ",".join(FIELDS) + " FROM memory"
        if active_only:
            sql += " WHERE archived=0"
        return [dict(zip(FIELDS, row)) for row in self.db.execute(sql + " ORDER BY updated DESC")]

    def edit(self, kind, key, text, value):
        if not 0 <= value <= 1:
            raise ValueError("Expected value in [0,1]")
        with self.db:
            self.db.execute(
                "UPDATE memory SET text=?,value=?,updated=?,archived=0 WHERE kind=? AND key=?",
                (text[:500], value, time.time(), kind, key),
            )

    def delete(self, kind, key):
        with self.db:
            self.db.execute("DELETE FROM memory WHERE kind=? AND key=?", (kind, key))

    def export(self, file):
        Path(file).write_text(
            json.dumps(self.items(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
