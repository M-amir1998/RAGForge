#!/usr/bin/env python
"""Release gate: refuse to publish unless everything lines up.

Checks, in order: the working tree is clean; the version is a final release
(not a development version); the current commit carries the tag
``v<version>``; the changelog has a section for the version; ``dist/`` holds
exactly the wheel and sdist of that version. Publishing itself is a separate,
manually approved step.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def main() -> int:
    problems: list[str] = []
    version_file = (ROOT / "src" / "ragforge" / "_version.py").read_text(encoding="utf-8")
    match = re.search(r'__version__ = "([^"]+)"', version_file)
    version = match.group(1) if match else ""
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        problems.append(f"version {version!r} is not a final release version (expected X.Y.Z)")
    if git("status", "--porcelain"):
        problems.append("the working tree has uncommitted changes")
    tags = git("tag", "--points-at", "HEAD").split()
    if f"v{version}" not in tags:
        problems.append(f"HEAD is not tagged v{version} (tags here: {tags or 'none'})")
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    if f"## [{version}]" not in changelog:
        problems.append(f"CHANGELOG.md has no section for [{version}]")
    dist = ROOT / "dist"
    names = sorted(path.name for path in dist.glob("*")) if dist.is_dir() else []
    expected = sorted(
        [f"ragforge_amir-{version}-py3-none-any.whl", f"ragforge_amir-{version}.tar.gz"]
    )
    if names != expected:
        problems.append(f"dist/ should contain exactly {expected}, found {names}")
    if problems:
        print("release check FAILED:")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print(f"release check passed for version {version}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
