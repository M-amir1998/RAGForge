"""Build the wheel and sdist, then use them from clean environments.

Opt-in (``pytest -m packaging`` or ``python scripts/ci.py package``): the
tests create virtual environments and install dependencies, which takes a
minute and needs either network access or a warm package cache.

Everything after the build runs with the *installed* package from a working
directory outside the repository, so an accidental import of the source tree
would be caught.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

pytestmark = [pytest.mark.packaging, pytest.mark.network]

ROOT = Path(__file__).resolve().parents[2]
CORE_REQUIREMENTS = {"numpy", "pydantic", "pyyaml"}
EXTRAS = {
    "embeddings",
    "local-llm",
    "pdf",
    "qdrant",
    "neo4j",
    "serve",
    "telemetry",
    "eval",
    "cpu",
    "dev",
}


#: Runs inside the clean environment that has the light extras installed.
EXTRAS_SCRIPT = """
import pathlib
import tempfile
from importlib import resources

import psutil, pyarrow, pypdf  # the pdf and eval extras

from ragforge import PipelineConfig, RAGPipeline
from ragforge.indexing.qdrant import QdrantDenseIndex, make_client
from ragforge.serving.app import create_app
from ragforge.telemetry.otel import OpenTelemetryExporter
from ragforge.telemetry.prometheus import PrometheusMetrics

demo = resources.files("ragforge.resources").joinpath("demo", "documents")
with tempfile.TemporaryDirectory() as workdir:
    index = {"path": workdir + "/i", "dense_backend": "qdrant", "qdrant": {"path": workdir + "/q"}}
    pipeline = RAGPipeline.from_config(PipelineConfig.from_dict({"index": index}))
    pipeline.ingest([pathlib.Path(str(demo))])
    metrics = PrometheusMetrics()
    pipeline.add_observer(metrics.observe)
    app = create_app(pipeline, metrics_body=metrics.render, close_pipeline=False)
    result = pipeline.ask("How often is a full backup of the Ledger database taken?")
    backend = pipeline.manifest.dense_backend
    pipeline.close()
print(result.status.value, backend, len(app.routes) > 4)
"""


def run(*command: str, cwd: Path, env: dict[str, str] | None = None) -> str:
    completed = subprocess.run(
        command, cwd=cwd, capture_output=True, text=True, encoding="utf-8", env=env, check=False
    )
    if completed.returncode != 0:
        raise AssertionError(
            f"command failed ({completed.returncode}): {' '.join(command)}\n"
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )
    return completed.stdout


def clean_env() -> dict[str, str]:
    """Environment without anything that could leak the source tree or venv."""
    env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "VIRTUAL_ENV"}}
    env["PYTHONUTF8"] = "1"
    return env


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Freshly built wheel and sdist (never stale files from ``dist/``)."""
    out = tmp_path_factory.mktemp("dist")
    run(sys.executable, "-m", "build", "--outdir", str(out), cwd=ROOT)
    wheels = list(out.glob("*.whl"))
    sdists = list(out.glob("*.tar.gz"))
    assert len(wheels) == 1, list(out.iterdir())
    assert len(sdists) == 1, list(out.iterdir())
    return {"wheel": wheels[0], "sdist": sdists[0]}


def make_venv(directory: Path) -> Path:
    """Create a virtual environment and return its Python executable."""
    uv = shutil.which("uv")
    if uv:
        version = f"{sys.version_info.major}.{sys.version_info.minor}"
        run(uv, "venv", str(directory), "--python", version, "--seed", cwd=directory.parent)
    else:
        run(sys.executable, "-m", "venv", str(directory), cwd=directory.parent)
    scripts = directory / ("Scripts" if sys.platform == "win32" else "bin")
    return scripts / ("python.exe" if sys.platform == "win32" else "python")


def install(python: Path, requirement: str, cwd: Path) -> None:
    uv = shutil.which("uv")
    if uv:
        run(uv, "pip", "install", "--python", str(python), requirement, cwd=cwd)
    else:
        run(str(python), "-m", "pip", "install", "--quiet", requirement, cwd=cwd)


def console_script(python: Path) -> str:
    return str(python.parent / ("ragforge.exe" if sys.platform == "win32" else "ragforge"))


def metadata_of(wheel: Path) -> str:
    with zipfile.ZipFile(wheel) as bundle:
        name = next(n for n in bundle.namelist() if n.endswith(".dist-info/METADATA"))
        return bundle.read(name).decode("utf-8")


def test_metadata_is_valid_and_names_the_right_distribution(artifacts: dict[str, Path]) -> None:
    out = run(
        sys.executable,
        "-m",
        "twine",
        "check",
        str(artifacts["wheel"]),
        str(artifacts["sdist"]),
        cwd=ROOT,
    )
    assert out.count("PASSED") == 2
    metadata = metadata_of(artifacts["wheel"])
    assert "\nName: ragforge-amir\n" in metadata
    assert "\nLicense-Expression: MIT\n" in metadata
    assert "\nRequires-Python: >=3.11\n" in metadata
    required = {
        line.split(":", 1)[1].strip().split(";")[0]
        for line in metadata.splitlines()
        if line.startswith("Requires-Dist:") and "extra ==" not in line
    }
    names = {
        requirement.split(">")[0].split("<")[0].split("=")[0].strip().lower()
        for requirement in required
    }
    assert names == CORE_REQUIREMENTS  # nothing heavy in the core install
    provided = {
        line.split(":", 1)[1].strip()
        for line in metadata.splitlines()
        if line.startswith("Provides-Extra:")
    }
    assert provided == EXTRAS
    description = metadata.split("\n\n", 1)[1]
    targets = re.findall(r"\]\(([^)\s]+)\)", description)
    assert targets  # the README is the long description
    assert all(t.startswith(("https://", "#")) for t in targets)  # none relative
    assert "POSIX :: Linux" not in metadata  # never run there, so not claimed
    assert artifacts["wheel"].name.startswith("ragforge_amir-")
    assert artifacts["wheel"].name.endswith("-py3-none-any.whl")


def test_wheel_contains_the_package_data_and_nothing_else(artifacts: dict[str, Path]) -> None:
    with zipfile.ZipFile(artifacts["wheel"]) as bundle:
        names = bundle.namelist()
        sizes = {info.filename: info.file_size for info in bundle.infolist()}
        entry_points = bundle.read(
            next(n for n in names if n.endswith("entry_points.txt"))
        ).decode()
    assert "ragforge/py.typed" in names
    assert "ragforge/resources/demo/questions.jsonl" in names
    assert "ragforge/resources/demo/ragforge.yaml" in names
    assert sum(1 for n in names if n.startswith("ragforge/resources/demo/documents/")) == 12
    assert "ragforge = ragforge.cli.main:main" in entry_points
    top_level = {name.split("/")[0] for name in names}
    assert top_level == {"ragforge", next(n.split("/")[0] for n in names if ".dist-info/" in n)}
    forbidden = (".sqlite3", ".npy", ".safetensors", ".bin", ".env", ".pyc", ".parquet")
    assert not [name for name in names if name.endswith(forbidden)]
    assert max(sizes.values()) < 200_000  # no bundled weights, corpora or large artifacts
    assert sum(sizes.values()) < 2_000_000


def test_sdist_contains_sources_tests_and_docs_but_no_local_state(
    artifacts: dict[str, Path],
) -> None:
    with tarfile.open(artifacts["sdist"]) as bundle:
        names = [name.split("/", 1)[1] for name in bundle.getnames() if "/" in name]
    for expected in (
        "pyproject.toml",
        "README.md",
        "LICENSE",
        "CHANGELOG.md",
        "src/ragforge/__init__.py",
        "tests/conftest.py",
        "docs/guides/getting-started.md",
        "configs/benchmarks/quick.yaml",
        "Jenkinsfile",
    ):
        assert expected in names, expected
    leaked = [n for n in names if n.startswith((".venv", "runs/", ".ragforge", "dist/", ".git/"))]
    assert leaked == []


def _exercise_installed_package(python: Path, work: Path) -> None:
    """Import, CLI and the offline demo, run from outside the source tree."""
    env = clean_env()
    location = run(
        str(python),
        "-c",
        "import ragforge, sys; print(ragforge.__file__); print(ragforge.__version__)",
        cwd=work,
        env=env,
    ).splitlines()
    assert str(ROOT) not in location[0], "imported the source tree instead of the installed package"
    assert "site-packages" in location[0]
    version = location[1]
    ragforge = console_script(python)
    assert run(ragforge, "--version", cwd=work, env=env).strip() == f"ragforge {version}"
    doctor = json.loads(run(ragforge, "doctor", "--json", cwd=work, env=env))
    assert doctor["ragforge_version"] == version
    assert doctor["extras"]["embeddings"]["installed"] is False  # core install only

    run(ragforge, "init", "--directory", "demo", cwd=work, env=env)
    config = str(Path("demo") / "ragforge.yaml")
    ingested = json.loads(
        run(
            ragforge,
            "ingest",
            "-c",
            config,
            "-i",
            str(Path("demo") / "documents"),
            "--json",
            cwd=work,
            env=env,
        )
    )
    assert len(ingested["report"]["added"]) == 12
    answer = json.loads(
        run(
            ragforge,
            "ask",
            "-c",
            config,
            "--json",
            "What does the error code LEDGER-409 mean?",
            cwd=work,
            env=env,
        )
    )
    assert answer["status"] == "answered"
    assert answer["citations"][0]["source"] == "documents/ledger.md"
    abstained = json.loads(
        run(
            ragforge,
            "ask",
            "-c",
            config,
            "--json",
            "Which cloud provider hosts the Helios platform?",
            cwd=work,
            env=env,
        )
    )
    assert abstained["status"] == "abstained"
    strategies = json.loads(run(ragforge, "strategies", "list", "--json", cwd=work, env=env))
    assert len(strategies) == 10
    multi = json.loads(
        run(
            ragforge,
            "ask",
            "-c",
            config,
            "--json",
            "-s",
            "multi-hop",
            "Who leads the team that maintains the Ledger database?",
            cwd=work,
            env=env,
        )
    )
    assert "Ines Okafor" in multi["answer"]
    # The Python API of the installed package, via python -m as well.
    run(str(python), "-m", "ragforge", "index", "info", "-c", config, cwd=work, env=env)
    # Optional features fail with an actionable message, not an ImportError.
    failed = subprocess.run(
        [ragforge, "serve", "-c", config],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert failed.returncode == 1
    assert 'pip install "ragforge-amir[serve]"' in failed.stderr


def test_wheel_installs_and_runs_in_a_clean_environment(
    artifacts: dict[str, Path], tmp_path: Path
) -> None:
    python = make_venv(tmp_path / "venv")
    install(python, str(artifacts["wheel"]), tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    _exercise_installed_package(python, work)


def test_sdist_installs_and_runs_in_a_clean_environment(
    artifacts: dict[str, Path], tmp_path: Path
) -> None:
    python = make_venv(tmp_path / "venv")
    install(python, str(artifacts["sdist"]), tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    _exercise_installed_package(python, work)


def test_light_extras_install_and_their_features_import(
    artifacts: dict[str, Path], tmp_path: Path
) -> None:
    """serve, telemetry, qdrant, pdf and eval (no PyTorch) in one clean environment."""
    python = make_venv(tmp_path / "venv")
    install(python, f"{artifacts['wheel']}[serve,telemetry,qdrant,pdf,eval]", tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    env = clean_env()
    out = run(str(python), "-c", EXTRAS_SCRIPT, cwd=work, env=env)
    assert out.strip() == "answered qdrant True"
    doctor = json.loads(run(console_script(python), "doctor", "--json", cwd=work, env=env))
    for extra in ("serve", "telemetry", "qdrant", "pdf", "eval"):
        assert doctor["extras"][extra]["installed"] is True, extra
    assert "usage: ragforge serve" in run(
        console_script(python), "serve", "--help", cwd=work, env=env
    )
