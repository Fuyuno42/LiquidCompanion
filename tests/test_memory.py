import json
import sqlite3
from pathlib import Path
from liquidcompanion.memory import Memory
from liquidcompanion.runtime import Brain, StateStore


def test_memory_lifecycle_and_neural_decision(tmp_path):
    path = tmp_path / "state.sqlite3"
    store = StateStore(path)
    m = Memory(store.db)
    now = 1_750_000_000
    m.observe("reading", "private-process.exe", 0.0, now)
    for _ in range(8):
        m.feedback("reading", True, now)
        m.feedback("coding", False, now)
    assert {r["kind"] for r in m.items()} == {"working", "episodic", "semantic", "procedural"}
    assert m.recall("reading", now=now)[0]["count"] >= 1
    assert not any("private-process" in str(r) for r in m.items())
    store.close()
    store = StateStore(path)
    m = Memory(store.db)
    outcomes = []
    for scene in ("reading", "coding"):
        pref, fam, _ = m.signals(scene, now)
        brain = Brain(Path(__file__).resolve().parents[1] / "models/ltc-social-v03.pt")
        for _ in range(12):
            y = brain.step([0.05, 0, 0.7, 0, 0, 0.5, 0.5], 1.0, [0, 0.5, 0, fam, pref, 0.5])
        outcomes.append(y[4])
    assert outcomes[0] > outcomes[1] + 0.1
    m.edit("semantic", "preference/reading", "custom", 0.4)
    m.export(tmp_path / "out.json")
    assert any(r["text"] == "custom" for r in json.loads((tmp_path / "out.json").read_text()))
    m.delete("semantic", "preference/reading")
    assert m.signals("reading", now)[0] == 0.5
    m.observe("work", "", 1.0, now + 400 * 86400)
    assert any(r["archived"] for r in m.items())
    assert not m.recall("coding", now=now + 400 * 86400)
    store.close()


def test_migration_backs_up_old_checkpoint(tmp_path):
    path = tmp_path / "state.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE checkpoint (id INTEGER PRIMARY KEY, model TEXT, payload TEXT)")
        db.execute("INSERT INTO checkpoint VALUES(1,'old','[]')")
    db.close()
    store = StateStore(path)
    old = next((tmp_path / "backups").glob("*.sqlite3"))
    with sqlite3.connect(old) as copy:
        assert copy.execute("PRAGMA user_version").fetchone()[0] == 0
        assert copy.execute("SELECT model FROM checkpoint").fetchone()[0] == "old"
    store.close()
