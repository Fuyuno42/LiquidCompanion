"""Generate a verifiable manifest after tagging. The manifest commit follows the release."""

import argparse
import hashlib
import json
import subprocess
import tomllib
from pathlib import Path
from release_tools import TAGS, SCHEMAS

ROOT = Path(__file__).resolve().parents[1]


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def generate(through=len(TAGS)):
    versions = {}
    previous = None
    for index, tag in enumerate(TAGS[:through], 1):
        ref = "refs/tags/" + tag
        sha = git("rev-parse", ref + "^{commit}").decode().strip()
        if previous:
            git("merge-base", "--is-ancestor", previous, sha)
        previous = sha

        def files(folder):
            names = git("ls-tree", "-r", "--name-only", sha, folder).decode().splitlines()
            return {
                name: hashlib.sha256(git("show", f"{sha}:{name}")).hexdigest() for name in names
            }

        config = tomllib.loads(git("show", f"{sha}:config/default.toml").decode())
        versions[tag] = dict(
            commit=sha,
            default_weights=config["model"]["weights"],
            model_weights_sha256=files("models"),
            config_version=tag,
            config_tree=git("rev-parse", sha + ":config").decode().strip(),
            config_files_sha256=files("config"),
            database_user_version=SCHEMAS[tag],
            acceptance="user_accepted_v0.1" if index == 1 else "automated_passed",
            linux_pytest_count=[22, 24, 26, 28, 34, 43, 56][index - 1],
            windows_11="user_accepted" if index == 1 else "physical_acceptance_pending",
            report="reports/validation.md"
            if index == 1
            else "reports/v0.6.1.md"
            if tag == "v0.6.1"
            else f"reports/v0.{index}.md",
        )
    return {
        "schema": 1,
        "hash_algorithm": "SHA-256 for file bytes; Git object IDs for commits/trees",
        "versions": versions,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--through", type=int, choices=range(1, len(TAGS) + 1), default=len(TAGS))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = ROOT / "VERSION_MANIFEST.json"
    result = generate(args.through)
    if args.check:
        if json.loads(path.read_text(encoding="utf-8")) != result:
            raise SystemExit("Manifest does not match tagged artifacts")
        print("Verified", len(result["versions"]), "releases")
    else:
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
