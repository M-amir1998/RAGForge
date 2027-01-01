"""Process and environment measurements for benchmark manifests."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

from ragforge._util import module_available
from ragforge._version import __version__

_TRACKED_PACKAGES = (
    "numpy",
    "pydantic",
    "PyYAML",
    "sentence-transformers",
    "transformers",
    "torch",
    "qdrant-client",
    "psutil",
)


def rss_bytes() -> int | None:
    """Current resident set size, or None without psutil."""
    if not module_available("psutil"):
        return None
    import psutil

    return int(psutil.Process().memory_info().rss)


def peak_rss_bytes() -> int | None:
    """Peak resident set size of this process so far.

    Windows reports the peak working set; Linux and macOS report ``ru_maxrss``.
    Both include memory used before the benchmark started (interpreter,
    imports), so this is an upper bound on what the benchmark itself needed.
    """
    if sys.platform == "win32":
        if not module_available("psutil"):
            return None
        import psutil

        return int(getattr(psutil.Process().memory_info(), "peak_wset", 0)) or None
    else:
        import resource  # POSIX only

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(peak if sys.platform == "darwin" else peak * 1024)


def directory_bytes(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def git_revision(cwd: Path | None = None) -> dict[str, Any] | None:
    """Commit hash and dirty flag of the working tree, if this is a Git checkout."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, timeout=10
        )
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=cwd, capture_output=True, text=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if sha.returncode != 0:
        return None
    return {"commit": sha.stdout.strip(), "dirty": bool(status.stdout.strip())}


def environment() -> dict[str, Any]:
    """Facts needed to interpret timings: interpreter, OS, CPU, memory, versions."""
    packages: dict[str, str] = {}
    for name in _TRACKED_PACKAGES:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    memory_gb = None
    if module_available("psutil"):
        import psutil

        memory_gb = round(psutil.virtual_memory().total / 1e9, 1)
    return {
        "ragforge": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "memory_gb": memory_gb,
        "device": "cpu",
        "packages": packages,
    }
