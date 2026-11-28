import sqlite3
import subprocess
from liquidcompanion.runtime import Brain, StateStore
from liquidcompanion.memory import Memory
from release_tools import restore


def test_isolated_downgrade(tmp_path, model_path):
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=repo)

    git("init", "-b", "main")
    (repo / "config").mkdir()
    (repo / "config/default.toml").write_text('[model]\nweights="weights.pt"')
    (repo / "weights.pt").write_bytes(model_path.read_bytes())
    git("add", ".")
    git("-c", "user.name=tests", "-c", "user.email=test@example.invalid", "commit", "-m", "fixture")
    git("tag", "v0.1.0")
    head = git("rev-parse", "HEAD")
    profile = tmp_path / "profile"
    store = StateStore(profile / "state.sqlite3")
    brain = Brain(model_path)
    brain.step([0.4] * 7, 1.0)
    store.save(brain)
    Memory(store.db).feedback("coding", True, 123)
    out = tmp_path / "rollback"
    sealed = profile / "credential-test.dpapi"
    sealed.write_bytes(b"encrypted test fixture")
    restore("v0.1.0", profile, out, repository=repo)
    assert sealed.exists()
    assert not list(out.rglob("*.dpapi"))
    assert git("rev-parse", "HEAD") == head
    assert store.db.execute("SELECT count(*) FROM memory").fetchone()[0] > 0
    with (
        sqlite3.connect(out / "backup/state.sqlite3") as full,
        sqlite3.connect(out / "data/state.sqlite3") as old,
    ):
        assert full.execute("SELECT count(*) FROM memory").fetchone()[0] > 0
        assert old.execute("PRAGMA user_version").fetchone()[0] == 0
        assert old.execute("SELECT model FROM checkpoint").fetchone()[0] == brain.identity
        assert not old.execute("SELECT name FROM sqlite_master WHERE name='memory'").fetchone()
    assert '--state-dir "%~dp0data"' in (out / "run.bat").read_text()
    store.close()
