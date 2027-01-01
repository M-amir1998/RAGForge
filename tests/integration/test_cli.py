"""The CLI, driven in-process through ``main(argv)``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ragforge._version import __version__
from ragforge.cli.main import main


@pytest.fixture
def project(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> Path:
    """A demo project created and ingested through the CLI itself."""
    target = tmp_path / "demo"
    assert main(["init", "--directory", str(target)]) == 0
    config = str(target / "ragforge.yaml")
    assert main(["ingest", "--config", config, "--input", str(target / "documents")]) == 0
    capsys.readouterr()
    return target


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_version_and_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as info:
        main(["--version"])
    assert info.value.code == 0
    assert capsys.readouterr().out.strip() == f"ragforge {__version__}"
    code, out, _ = run(capsys)
    assert code == 2
    assert "ragforge init --directory demo" in out
    with pytest.raises(SystemExit) as info:
        main(["no-such-command"])
    assert info.value.code == 2


def test_init_creates_files_and_refuses_to_overwrite(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = tmp_path / "demo"
    code, out, _ = run(capsys, "init", "--directory", str(target))
    assert code == 0
    assert (target / "ragforge.yaml").is_file()
    assert (target / "questions.jsonl").is_file()
    assert len(list((target / "documents").glob("*.md"))) == 12
    assert "ragforge ingest --config" in out
    code, _, err = run(capsys, "init", "--directory", str(target))
    assert code == 2
    assert "pass --force" in err
    assert run(capsys, "init", "--directory", str(target), "--force")[0] == 0


def test_ingest_ask_retrieve_flow(project: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = str(project / "ragforge.yaml")
    assert (project / ".ragforge" / "index" / "manifest.json").is_file()  # next to the config

    code, out, _ = run(capsys, "ask", "-c", config, "What does the error code LEDGER-409 mean?")
    assert code == 0
    assert "another transaction changed the same row" in out
    assert "documents/ledger.md" in out
    assert "not a language model" in out

    code, out, _ = run(
        capsys, "ask", "-c", config, "--json", "--strategy", "bm25", "What does LEDGER-409 mean?"
    )
    payload = json.loads(out)
    assert code == 0
    assert payload["status"] == "answered"
    assert payload["strategy"] == "bm25"
    assert payload["citations"][0]["source"] == "documents/ledger.md"
    assert payload["generator"]["kind"] == "test"
    assert "trace" not in payload
    code, out, _ = run(capsys, "ask", "-c", config, "--json", "--trace", "What is LEDGER-409?")
    assert json.loads(out)["trace"][0]["kind"] == "retrieve"

    code, out, _ = run(capsys, "ask", "-c", config, "Which cloud provider hosts Helios?")
    assert code == 0
    assert "[abstained] reason: insufficient_evidence" in out

    code, out, _ = run(capsys, "retrieve", "-c", config, "-r", "bm25", "-k", "2", "LEDGER-409")
    assert code == 0
    assert out.splitlines()[0] == "2 passages from 'bm25':"
    code, out, _ = run(capsys, "retrieve", "-c", config, "--json", "-s", "advanced", "LEDGER-409")
    assert json.loads(out)["retriever"] == "advanced"


def test_ask_show_evidence_and_trace_output(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = str(project / "ragforge.yaml")
    code, out, _ = run(
        capsys, "ask", "-c", config, "--show-evidence", "--trace", "What is LEDGER-409?"
    )
    assert code == 0
    assert "Evidence shown to the generator:" in out
    assert "Trace:" in out
    assert "citation_integrity=True" in out


def test_ingest_exit_code_signals_partial_failure(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = str(project / "ragforge.yaml")
    extra = project / "extra"
    extra.mkdir()
    (extra / "ok.md").write_text("# Ok\n\nA fine document.", encoding="utf-8")
    (extra / "logo.png").write_bytes(b"\x89PNG")
    code, out, _ = run(capsys, "ingest", "-c", config, "--input", str(extra), "--json")
    assert code == 3
    payload = json.loads(out)
    assert len(payload["report"]["added"]) == 1
    assert payload["report"]["failures"][0]["error_type"] == "UnsupportedDocumentError"
    assert payload["index"]["document_count"] == 13
    code, out, _ = run(capsys, "ingest", "-c", config, "--input", str(extra / "ok.md"))
    assert code == 0
    assert "unchanged 1" not in out  # a file given directly has a different source name


def test_index_commands(project: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = str(project / "ragforge.yaml")
    code, out, _ = run(capsys, "index", "info", "-c", config)
    assert code == 0
    assert "documents        12" in out
    assert "ragforge/hashing-embedder@v1:384 (test)" in out
    manifest = json.loads(run(capsys, "index", "info", "-c", config, "--json")[1])
    assert manifest["chunking"]["name"] == "markdown"

    listing = json.loads(run(capsys, "index", "documents", "-c", config, "--json")[1])
    ids = [entry["document_id"] for entry in listing["documents"]]
    assert len(ids) == 12
    assert run(capsys, "index", "rebuild", "-c", config)[0] == 0
    code, out, _ = run(capsys, "index", "delete", "-c", config, ids[0], "missing-id")
    assert code == 3
    assert "deleted 1" in out
    assert "FAILED missing-id" in out
    assert (
        json.loads(run(capsys, "index", "info", "-c", config, "--json")[1])["document_count"] == 11
    )


def test_strategies_and_doctor(project: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(capsys, "strategies", "list", "--json")
    names = {entry["name"] for entry in json.loads(out)}
    assert code == 0
    assert {"naive", "hybrid", "advanced"} <= names
    code, out, _ = run(capsys, "doctor", "--json", "-c", str(project / "ragforge.yaml"))
    report = json.loads(out)
    assert code == 0
    assert report["ragforge_version"] == __version__
    assert report["index"]["exists"] is True
    assert set(report["extras"]) >= {"embeddings", "qdrant", "serve"}
    assert "Optional extras:" in run(capsys, "doctor")[1]


def test_errors_map_to_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, _, err = run(capsys, "ask", "-c", str(tmp_path / "none.yaml"), "question")
    assert code == 2
    assert "cannot read config file" in err
    config = tmp_path / "ragforge.yaml"
    config.write_text("index:\n  path: idx\n", encoding="utf-8")
    code, _, err = run(capsys, "ask", "-c", str(config), "question")
    assert code == 1
    assert "IndexStateError: no index found" in err
    config.write_text("retrieval:\n  top_k: 0\n", encoding="utf-8")
    code, _, err = run(capsys, "ingest", "-c", str(config), "--input", str(tmp_path))
    assert code == 2
    assert "retrieval.top_k" in err
