"""Create a detached release installation, full profile backup and isolated compatible data."""

import argparse
import hashlib
import json
import shutil
import sqlite3
import subprocess
import tomllib
import uuid
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REMOTE = "https://github.com/Fuyuno42/LiquidCompanion.git"
SCHEMAS = {**{f"v0.{i}.0": i - 1 for i in range(1, 7)}, "v0.6.1": 5}
TAGS = tuple(SCHEMAS)
# Schema 0 is the original checkpoint table. Later changes are additive.
INTRODUCED = (
    ("checkpoint",),
    ("preferences",),
    ("model_checkpoint",),
    ("memory",),
    ("usage",),
    ("replay", "model_versions", "active_model"),
)


def git(*args, cwd=None):
    return subprocess.check_output(["git", *map(str, args)], cwd=cwd, text=True).strip()


def snapshot(source, destination):
    destination.mkdir(parents=True, exist_ok=False)
    if not source.exists():
        return
    for path in source.iterdir():
        if (
            path.is_symlink()
            or path.suffix == ".dpapi"
            or path.name
            in (
                "state.sqlite3",
                "state.sqlite3-wal",
                "state.sqlite3-shm",
                "state.sqlite3-journal",
            )
        ):
            continue
        target = destination / path.name
        if path.is_dir():
            shutil.copytree(path, target, symlinks=True)
        else:
            shutil.copy2(path, target)
    dbfile = source / "state.sqlite3"
    if dbfile.exists():
        with (
            sqlite3.connect(dbfile.as_uri() + "?mode=ro", uri=True) as src,
            sqlite3.connect(destination / "state.sqlite3") as dst,
        ):
            src.backup(dst)
        src.close()
        dst.close()


def project(backup, dest, version, identity):
    dest.mkdir(parents=True, exist_ok=False)
    if not (backup / "state.sqlite3").exists():
        return
    shutil.copy2(backup / "state.sqlite3", dest / "state.sqlite3")
    if version >= 5 and (backup / "learned-models").is_dir():
        shutil.copytree(backup / "learned-models", dest / "learned-models")
    db = sqlite3.connect(dest / "state.sqlite3")
    try:
        old = db.execute("PRAGMA user_version").fetchone()[0]
        if old >= len(INTRODUCED):
            raise ValueError("Unknown database schema; the complete backup is available")
        if old <= version:
            return  # target's normal startup handles forward migration
        with db:
            if (
                old >= 2
                and db.execute("SELECT 1 FROM checkpoint WHERE model=?", (identity,)).fetchone()
                is None
            ):
                db.execute("DELETE FROM checkpoint")
                db.execute(
                    "INSERT INTO checkpoint SELECT 1,model,payload FROM model_checkpoint WHERE model=?",
                    (identity,),
                )
            for tables in INTRODUCED[version + 1 : old + 1]:
                for table in tables:
                    db.execute(f"DROP TABLE IF EXISTS {table}")
            db.execute(f"PRAGMA user_version={version}")
    finally:
        db.close()


def restore(tag, source_data, out, repository=ROOT):
    if tag not in TAGS:
        raise ValueError("Unknown release")
    source_data, out = source_data.resolve(), out.resolve()
    if out.exists() or out.is_relative_to(source_data):
        raise ValueError("Choose a new directory outside your profile")
    out.mkdir(parents=True, exist_ok=False)
    snapshot(source_data, out / "backup")
    checkout = out / "source"
    clone_source = str(repository) if (repository / ".git").exists() else REMOTE
    git("clone", "--no-checkout", "--no-hardlinks", clone_source, checkout)
    ref = f"refs/tags/{tag}"
    try:
        sha = git("rev-parse", "--verify", ref + "^{commit}", cwd=checkout)
    except subprocess.CalledProcessError:
        git("fetch", REMOTE, ref + ":" + ref, cwd=checkout)
        sha = git("rev-parse", "--verify", ref + "^{commit}", cwd=checkout)
    manifest = repository / "VERSION_MANIFEST.json"
    if manifest.exists():
        record = json.loads(manifest.read_text(encoding="utf-8"))["versions"].get(tag)
        if record and record["commit"] != sha:
            raise ValueError("Release tag does not match the manifest")
    git("checkout", "--detach", sha, cwd=checkout)
    with (checkout / "config/default.toml").open("rb") as stream:
        weights = tomllib.load(stream)["model"]["weights"]
    identity = hashlib.sha256((checkout / weights).read_bytes()).hexdigest()
    project(out / "backup", out / "data", SCHEMAS[tag], identity)
    (out / "install.bat").write_text(
        '@echo off\ncall "%~dp0source\\install.bat"\n', encoding="ascii", newline="\r\n"
    )
    (out / "run.bat").write_text(
        '@echo off\ncall "%~dp0source\\run.bat" --state-dir "%~dp0data"\n',
        encoding="ascii",
        newline="\r\n",
    )
    print(f"{tag} {sha}\nBackup: {out / 'backup'}\nInstall and launch from: {out}")
    return sha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", choices=TAGS)
    parser.add_argument("--state-dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    tag = args.version
    if not tag:
        print("  ".join(f"{i + 1}. {t}" for i, t in enumerate(TAGS)))
        index = int(input(f"Version (1-{len(TAGS)}): "))
        if not 1 <= index <= len(TAGS):
            raise ValueError("Unknown release")
        tag = TAGS[index - 1]
    data = args.state_dir
    if data is None:
        from PySide6.QtCore import QCoreApplication, QStandardPaths

        app = QCoreApplication([])
        app.setApplicationName("LiquidCompanion")
        data = Path(QStandardPaths.writableLocation(QStandardPaths.AppLocalDataLocation))
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    restore(tag, data, args.output or ROOT.parent / f"LiquidCompanion-{tag}-{stamp}")


if __name__ == "__main__":
    main()
