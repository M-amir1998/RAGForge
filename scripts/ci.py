#!/usr/bin/env python
"""Portable CI runner used by the Jenkinsfile and by contributors locally.

Every stage is plain ``python -m ...`` so the same command works on Windows
and Linux agents:

    python scripts/ci.py lint types test        # run selected stages in order
    python scripts/ci.py all                    # everything a merge needs
    python scripts/ci.py --list

The runner stops at the first failing stage and exits with its return code.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import venv
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYTHON = sys.executable


def run(*command: str, cwd: Path = ROOT) -> None:
    print(f"\n$ {' '.join(command)}", flush=True)
    completed = subprocess.run(command, cwd=cwd, check=False)
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)


LINT_PATHS = [
    name for name in ("src", "tests", "scripts", "benchmarks", "examples") if (ROOT / name).is_dir()
]


def stage_lint() -> None:
    run(PYTHON, "-m", "ruff", "format", "--check", *LINT_PATHS)
    run(PYTHON, "-m", "ruff", "check", *LINT_PATHS)


def stage_types() -> None:
    run(PYTHON, "-m", "mypy")


def stage_test() -> None:
    """Unit, property, contract, integration and end-to-end tests (offline)."""
    reports = ROOT / "build" / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    run(
        PYTHON,
        "-m",
        "pytest",
        "-m",
        "not packaging and not real_model and not ollama and not hosted "
        "and not qdrant_server and not neo4j",
        "--cov=ragforge",
        "--cov-report=term",
        f"--cov-report=xml:{reports / 'coverage.xml'}",
        f"--junitxml={reports / 'junit.xml'}",
    )


def stage_build() -> None:
    dist = ROOT / "dist"
    shutil.rmtree(dist, ignore_errors=True)
    run(PYTHON, "-m", "build", "--outdir", str(dist))
    artifacts = sorted(str(path) for path in dist.iterdir())
    run(PYTHON, "-m", "twine", "check", *artifacts)


def stage_package() -> None:
    """Install the built wheel and sdist into fresh environments outside the
    source tree and run the offline demo with the installed console script."""
    run(PYTHON, "-m", "pytest", "-m", "packaging", "tests/packaging", "-q")


def stage_secrets() -> None:
    run(PYTHON, "scripts/check_repo.py")


def stage_audit() -> None:
    """Report known vulnerabilities in the installed dependency set.

    Needs network access to the advisory database, so it is not part of
    ``all``; findings are informational and documented in SECURITY.md.
    """
    run(PYTHON, "-m", "pip_audit", "--progress-spinner", "off")


def stage_bench() -> None:
    """Benchmark smoke test on the bundled fixture (metric and report schema)."""
    with tempfile.TemporaryDirectory(prefix="ragforge-bench-") as work:
        run(
            PYTHON,
            "-m",
            "ragforge",
            "benchmark",
            "run",
            "--config",
            "configs/benchmarks/quick.yaml",
            "--output",
            str(Path(work) / "run"),
        )
        run(PYTHON, "-m", "ragforge", "benchmark", "report", "--run", str(Path(work) / "run"))


STAGES: dict[str, Callable[[], None]] = {
    "lint": stage_lint,
    "types": stage_types,
    "test": stage_test,
    "build": stage_build,
    "package": stage_package,
    "secrets": stage_secrets,
    "bench": stage_bench,
    "audit": stage_audit,
}
#: Stages required before merging; ``audit`` needs the network and is separate.
DEFAULT = ("lint", "types", "test", "secrets", "build", "package", "bench")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("stages", nargs="*", help="stage names, or 'all'")
    parser.add_argument("--list", action="store_true", help="list stages and exit")
    args = parser.parse_args()
    if args.list or not args.stages:
        for name, function in STAGES.items():
            summary = (function.__doc__ or "").strip().splitlines()[0:1]
            print(f"{name:<9}{summary[0] if summary else ''}")
        print(f"all      {' '.join(DEFAULT)}")
        return 0
    selected = list(DEFAULT) if args.stages == ["all"] else args.stages
    unknown = [name for name in selected if name not in STAGES]
    if unknown:
        parser.error(f"unknown stage(s): {', '.join(unknown)}")
    for name in selected:
        print(f"\n===== stage: {name} =====", flush=True)
        STAGES[name]()
    print("\nall selected stages passed")
    return 0


# Kept importable for tests/packaging, which reuses the venv helper.
def create_venv(directory: Path) -> Path:
    """Create a virtual environment with pip and return its Python executable."""
    venv.EnvBuilder(with_pip=True, clear=True).create(directory)
    scripts = directory / ("Scripts" if sys.platform == "win32" else "bin")
    return scripts / ("python.exe" if sys.platform == "win32" else "python")


if __name__ == "__main__":
    sys.exit(main())
