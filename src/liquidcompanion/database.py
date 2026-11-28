"""Forward-only, transactional migrations. Preserve one consistent backup before each upgrade."""

import json
import sqlite3
import uuid
from pathlib import Path

MIGRATIONS = (
    ("CREATE TABLE preferences (name TEXT PRIMARY KEY, value TEXT NOT NULL)",),
    ("CREATE TABLE model_checkpoint (model TEXT PRIMARY KEY, payload TEXT NOT NULL)",),
    (
        "CREATE TABLE memory (kind TEXT, key TEXT, text TEXT NOT NULL, value REAL NOT NULL, "
        "importance REAL NOT NULL, count INTEGER NOT NULL, updated REAL NOT NULL, "
        "archived INTEGER NOT NULL DEFAULT 0, PRIMARY KEY(kind,key))",
        "CREATE INDEX memory_age ON memory(kind,archived,updated)",
    ),
    (
        "CREATE TABLE usage (day TEXT PRIMARY KEY, calls INTEGER NOT NULL, tokens INTEGER NOT NULL, last REAL NOT NULL)",
    ),
    (
        "CREATE TABLE replay (id INTEGER PRIMARY KEY, family TEXT, kind TEXT, sample TEXT, created REAL)",
        "CREATE INDEX replay_family ON replay(family,id)",
        "CREATE TABLE model_versions (model TEXT PRIMARY KEY, family TEXT, parent TEXT, metrics TEXT, created REAL)",
        "CREATE TABLE active_model (family TEXT PRIMARY KEY, model TEXT NOT NULL)",
    ),
)


def backup(db, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    copy = sqlite3.connect(destination)
    try:
        db.backup(copy)
    finally:
        copy.close()


def migrate(db, path):
    version = db.execute("PRAGMA user_version").fetchone()[0]
    if version > len(MIGRATIONS):
        raise ValueError("Database belongs to a newer version. Use rollback.bat.")
    if version == len(MIGRATIONS):
        return
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table'").fetchone():
        backup(db, path.parent / "backups" / f"schema-{version}-{uuid.uuid4().hex}.sqlite3")
    db.execute("BEGIN IMMEDIATE")
    try:
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if version > len(MIGRATIONS):
            raise ValueError("Database was upgraded concurrently")
        for index, statements in enumerate(MIGRATIONS[version:], start=version + 1):
            for sql in statements:
                db.execute(sql)
            db.execute(f"PRAGMA user_version={index}")
        db.commit()
    except BaseException:
        db.rollback()
        raise


class Preferences:
    def __init__(self, db):
        self.db = db

    def get(self, name, default=None):
        row = self.db.execute("SELECT value FROM preferences WHERE name=?", (name,)).fetchone()
        return json.loads(row[0]) if row else default

    def set(self, name, value):
        self.update({name: value})

    def update(self, options):
        rows = [(name, json.dumps(v, allow_nan=False)) for name, v in options.items()]
        with self.db:
            self.db.executemany("INSERT OR REPLACE INTO preferences VALUES (?,?)", rows)
