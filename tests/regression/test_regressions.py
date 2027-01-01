"""One test per defect found during development, so none of them returns."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from typing import Any

import pytest

from ragforge import PipelineConfig, RAGPipeline
from ragforge.evaluation.runner import BenchmarkConfig, run_benchmark
from ragforge.strategies import create_strategy

ROOT = Path(__file__).resolve().parents[2]


def _load_replay_batches() -> Any:
    spec = importlib.util.spec_from_file_location(
        "replay_batches", ROOT / "benchmarks" / "scripts" / "replay_batches.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_graph_strategy_keeps_a_lower_ranked_seed_that_is_the_bridge(
    pipeline: RAGPipeline,
) -> None:
    """Graph slots once displaced the seed that held the bridging fact."""
    question = "Who leads the team that maintains the Ledger database?"
    result = pipeline.retrieve(question, strategy="graph")
    texts = " ".join(hit.chunk.text for hit in result.hits)
    assert "Team Lyra is led by Ines Okafor." in texts
    assert len(result.hits) == pipeline.config.retrieval.top_k


def test_resumed_run_keeps_the_original_index_statistics(tmp_path: Path) -> None:
    """A resume used to replace the index-build record with 'reused'."""
    config = BenchmarkConfig.model_validate(
        {
            "name": "resume-stats",
            "mode": "retrieval",
            "dataset": {"name": "demo"},
            "k_values": [1, 5],
            "latency_repeats": 0,
            "systems": [{"name": "bm25", "retriever": "bm25"}],
        }
    )
    first = run_benchmark(config, tmp_path / "run")
    assert first["index"]["reused_existing_index"] is False
    assert first["passes"] == 1
    second = run_benchmark(config, tmp_path / "run", resume=True)
    assert second["index"] == first["index"]  # still the original build
    assert second["passes"] == 2
    stats = second["systems"]["bm25"]
    assert stats["passes"] == 2
    assert stats["queries_run"] == 0
    assert stats["queries_run_total"] == 32


def test_replay_batches_never_mix_purposes_and_import_by_line_number(tmp_path: Path) -> None:
    """A draft to verify once shared a batch with the answer task for the same question."""
    batches = _load_replay_batches()
    recording = tmp_path / "rec.jsonl"
    pending = [
        {"key": "a1", "purpose": "answer", "max_output_tokens": 64, "system": "s",
         "prompt": "<evidence>x</evidence>\n\nQuestion: Who leads Team Lyra?\nAnswer:"},
        {"key": "v1", "purpose": "verify", "max_output_tokens": 32, "system": "s",
         "prompt": "<evidence>x</evidence>\n\nAnswer sentences:\n1. Ines Okafor leads Team Lyra."},
        {"key": "a2", "purpose": "answer", "max_output_tokens": 64, "system": "s",
         "prompt": "<evidence>y</evidence>\n\nQuestion: Who leads Team Lyra?\nAnswer:"},
        {"key": "a3", "purpose": "answer", "max_output_tokens": 64, "system": "s",
         "prompt": "<evidence>z</evidence>\n\nQuestion: Who leads Team Vega?\nAnswer:"},
    ]  # fmt: skip
    recording.with_suffix(".pending.jsonl").write_text(
        "".join(json.dumps(entry) + "\n" for entry in pending), encoding="utf-8"
    )
    work = tmp_path / "work"
    assert batches.split(recording, work, size=10) == 0
    groups = []
    for path in sorted(work.glob("batch-*.jsonl")):
        lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        assert "key" not in lines[0]  # keys stay in the index file
        assert len({line["purpose"] for line in lines}) == 1
        questions = [
            line["prompt"].split("Question: ")[-1] for line in lines if "Question" in line["prompt"]
        ]
        assert len(questions) == len(set(questions))  # no question twice in a batch
        groups.append([line["purpose"] for line in lines])
    assert sorted(map(tuple, groups)) == [("answer",), ("answer", "answer"), ("verify",)]

    # Answer every batch by line number; one reply is missing, one is malformed.
    for path in sorted(work.glob("batch-*.jsonl")):
        number = path.stem.split("-")[1]
        count = len(path.read_text(encoding="utf-8").splitlines())
        replies = [
            json.dumps({"n": n, "text": f" reply {number}-{n} "}) for n in range(1, count + 1)
        ]
        if count == 2:
            replies[1] = "not json"
        (work / f"answers-{number}.jsonl").write_text("\n".join(replies) + "\n", encoding="utf-8")
    assert batches.merge(recording, work, model="test-model") == 1  # incomplete round
    stored = [json.loads(line) for line in recording.read_text(encoding="utf-8").splitlines()]
    assert len(stored) == 3
    assert {entry["model"] for entry in stored} == {"test-model"}
    assert all(entry["text"].startswith("reply ") for entry in stored)  # stripped
    assert batches.split(recording, work, size=10) == 0  # only the missing one is re-queued
    assert len(list(work.glob("batch-*.jsonl"))) == 1


@pytest.mark.parametrize(
    "path", sorted((ROOT / "configs" / "strategies").glob("*.yaml")), ids=lambda p: p.stem
)
def test_strategy_presets_are_valid_and_select_their_strategy(path: Path) -> None:
    config = PipelineConfig.from_file(path)
    assert config.strategy.name == path.stem
    strategy = create_strategy(config.strategy.name, config.strategy.params)
    assert strategy.name == path.stem
    assert Path(config.index.path) == (ROOT / ".ragforge" / "index").resolve()


def test_there_is_a_preset_for_each_of_the_nine_strategies() -> None:
    names = {path.stem for path in (ROOT / "configs" / "strategies").glob("*.yaml")}
    assert names == {
        "naive", "hybrid", "advanced", "graph", "corrective",
        "self-eval", "adaptive", "agentic", "multi-hop",
    }  # fmt: skip


def test_readme_links_are_absolute_so_they_work_on_a_package_index() -> None:
    # A package index renders the README away from the repository, where a
    # relative link is dead and a relative image is not shown.
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    targets = re.findall(r"\]\(([^)\s]+)\)", readme)
    assert len(targets) > 20
    relative = [t for t in targets if not t.startswith(("https://", "#", "mailto:"))]
    assert relative == []
