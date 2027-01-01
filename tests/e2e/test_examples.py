"""The scripts in ``examples/`` must keep working as written."""

from __future__ import annotations

import runpy
from pathlib import Path

import pytest

from ragforge import registry

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def test_quickstart_example(capsys: pytest.CaptureFixture[str]) -> None:
    runpy.run_path(str(EXAMPLES / "quickstart.py"), run_name="__main__")
    out = capsys.readouterr().out
    assert "indexed 12 documents" in out
    assert "every 6 hours" in out
    assert "Ines Okafor" in out
    assert "abstained (insufficient_retrieval)" in out
    assert "documents/ledger.md" in out


def test_custom_strategy_example(capsys: pytest.CaptureFixture[str]) -> None:
    try:
        runpy.run_path(str(EXAMPLES / "custom_strategy.py"), run_name="__main__")
        out = capsys.readouterr().out
    finally:
        registry.strategies.unregister("two-pass")
        registry.generators.unregister("first-sentence")
    assert "answered: `LEDGER-409` means that a write was rejected" in out
    assert "'retrieve:bm25', 'decide:fallback', 'retrieve:dense'" in out
