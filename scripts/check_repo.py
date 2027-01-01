#!/usr/bin/env python
"""Pre-push hygiene check over the files tracked (or staged) in Git.

Fails when a file looks like it contains a credential or a machine-specific
path, is larger than the size limit, or is of a kind that must never be
committed (virtualenvs, model weights, databases, ``.env`` files).

This is a small pattern scan written for this repository. It complements, and
does not replace, a dedicated scanner such as gitleaks.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAX_BYTES = 1_000_000

FORBIDDEN_NAMES = re.compile(
    r"(^|/)(\.env(\..+)?|.*\.(pem|key|p12|pfx|sqlite3|db|bin|safetensors|onnx|pt|pth|npy|npz"
    r"|parquet|whl))$|(^|/)(\.venv|venv|node_modules|__pycache__)/"
)
ALLOWED_NAMES = {".env.example"}

SECRET_PATTERNS: dict[str, re.Pattern[str]] = {
    "private key block": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "AWS access key id": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "GitHub token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"),
    "OpenAI-style key": re.compile(r"\bsk-[A-Za-z0-9_-]{24,}\b"),
    "Anthropic key": re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b"),
    "Hugging Face token": re.compile(r"\bhf_[A-Za-z0-9]{30,}\b"),
    "Slack token": re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b"),
    "bearer token literal": re.compile(r"Bearer\s+[A-Za-z0-9._-]{32,}"),
    "Windows user path": re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+(?!<|runner|example)[\w.-]+"),
    "Unix home path": re.compile(r"/(?:home|Users)/(?!<|runner|example|user\b)[\w.-]+/"),
}


def tracked_files() -> list[Path]:
    listed = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=ROOT,
        check=True,
        capture_output=True,
    ).stdout.decode("utf-8")
    return [ROOT / name for name in listed.split("\0") if name]


def main() -> int:
    problems: list[str] = []
    files = tracked_files()
    for path in files:
        relative = path.relative_to(ROOT).as_posix()
        if not path.is_file():
            continue
        if path.name not in ALLOWED_NAMES and FORBIDDEN_NAMES.search(relative):
            problems.append(f"{relative}: file type must not be committed")
            continue
        size = path.stat().st_size
        if size > MAX_BYTES:
            problems.append(f"{relative}: {size} bytes exceeds the {MAX_BYTES} byte limit")
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue  # binary asset under the size limit (for example a PNG plot)
        for number, line in enumerate(text.splitlines(), start=1):
            for label, pattern in SECRET_PATTERNS.items():
                if pattern.search(line):
                    problems.append(f"{relative}:{number}: looks like a {label}")
    if problems:
        print("repository hygiene check FAILED:")
        for problem in problems:
            print(f"  {problem}")
        return 1
    print(f"repository hygiene check passed ({len(files)} files scanned)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
