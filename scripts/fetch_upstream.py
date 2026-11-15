#!/usr/bin/env python3
"""Fetch pinned upstream source without installing or executing its code."""

import json
from pathlib import Path
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True).strip()


def main() -> None:
    lock = json.loads((ROOT / "third_party/sources.lock.json").read_text())
    for source in lock["sources"]:
        destination = ROOT / source["path"]
        revision = source["commit"]
        if destination.exists():
            actual = git("-C", str(destination), "rev-parse", "HEAD")
            origin = git("-C", str(destination), "remote", "get-url", "origin")
            dirty = git("-C", str(destination), "status", "--porcelain")
            if actual != revision or origin != source["url"] or dirty:
                raise SystemExit(
                    f"{destination}: existing checkout differs from the lock or has "
                    "local changes; left untouched."
                )
            print(f"Verified {source['name']} at {revision}")
            continue

        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=f".{source['name']}-", dir=destination.parent
        ) as temporary:
            staging = Path(temporary) / "checkout"
            git("clone", "--quiet", "--no-checkout", "--depth", "1", source["url"], str(staging))
            git("-C", str(staging), "fetch", "--quiet", "--depth", "1", "origin", revision)
            git("-C", str(staging), "checkout", "--quiet", "--detach", revision)
            if git("-C", str(staging), "rev-parse", "HEAD") != revision:
                raise SystemExit(f"Unexpected revision for {source['name']}")
            staging.rename(destination)
        print(f"Fetched {source['name']} at {revision}")


if __name__ == "__main__":
    main()
