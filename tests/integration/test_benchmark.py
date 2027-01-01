"""Benchmark runner, report and comparison on the bundled fixture."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ragforge.cli.main import main
from ragforge.contracts.errors import ConfigError, EvaluationError
from ragforge.evaluation import metrics
from ragforge.evaluation.report import compare_runs, summarize, write_report
from ragforge.evaluation.runner import (
    BenchmarkConfig,
    default_run_directory,
    read_records,
    run_benchmark,
)
from ragforge.generation.replay import load_recording

PIPELINE: dict[str, Any] = {
    "chunking": {"strategy": "markdown", "chunk_tokens": 120, "overlap_tokens": 20},
    "graph": {"enabled": True},
}


def retrieval_config(**changes: Any) -> BenchmarkConfig:
    data: dict[str, Any] = {
        "name": "test-retrieval",
        "mode": "retrieval",
        "dataset": {"name": "demo"},
        "pipeline": PIPELINE,
        "k_values": [1, 3, 5],
        "retrieval_depth": 15,
        "latency_repeats": 1,
        "systems": [
            {"name": "bm25", "retriever": "bm25"},
            {"name": "hybrid", "retriever": "hybrid"},
            {"name": "graph", "strategy": "graph"},
        ],
    }
    data.update(changes)
    return BenchmarkConfig.model_validate(data)


def answer_config(**changes: Any) -> BenchmarkConfig:
    data: dict[str, Any] = {
        "name": "test-answers",
        "mode": "answer",
        "dataset": {"name": "demo"},
        "pipeline": PIPELINE,
        "systems": [
            {"name": "hybrid", "strategy": "hybrid"},
            {"name": "adaptive", "strategy": "adaptive"},
            {"name": "multi-hop", "strategy": "multi-hop"},
        ],
    }
    data.update(changes)
    return BenchmarkConfig.model_validate(data)


@pytest.fixture(scope="module")
def retrieval_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    output = tmp_path_factory.mktemp("bench") / "retrieval"
    run_benchmark(retrieval_config(), output)
    return output


@pytest.fixture(scope="module")
def answer_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    output = tmp_path_factory.mktemp("bench") / "answers"
    run_benchmark(answer_config(), output)
    return output


# --------------------------------------------------------------------------- run directory


def test_manifest_records_what_is_needed_to_reproduce(retrieval_run: Path) -> None:
    manifest = json.loads((retrieval_run / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "completed"
    assert manifest["mode"] == "retrieval"
    assert len(manifest["query_ids"]) == 32
    assert manifest["dataset"]["name"] == "ragforge-demo"
    assert manifest["dataset"]["content_hash"]
    assert manifest["index"]["embedding"]["kind"] == "test"
    assert manifest["index"]["chunks"] == 37
    assert manifest["index"]["ingest_seconds"] > 0
    assert manifest["index"]["index_bytes"] > 0
    assert manifest["environment"]["python"].startswith("3.")
    assert manifest["environment"]["device"] == "cpu"
    assert manifest["config"]["systems"][0]["name"] == "bm25"
    assert manifest["fingerprint"] == retrieval_config().fingerprint()
    assert set(manifest["systems"]) == {"bm25", "hybrid", "graph"}
    assert manifest["systems"]["bm25"]["index_load_seconds"] >= 0
    assert "perf_counter" in manifest["timing_method"]


def test_raw_records_are_complete_and_metrics_are_derived_from_them(retrieval_run: Path) -> None:
    records = read_records(retrieval_run / "records" / "bm25.jsonl")
    assert len(records) == 32
    record = next(r for r in records if r["query_id"] == "id-02")
    assert record["system"] == "bm25"
    assert record["latency_ms"] > 0
    assert len(record["repeat_latency_ms"]) == 1
    assert len(record["doc_ids"]) == len(set(record["doc_ids"]))  # documents, not chunks
    assert record["chunk_hits"] >= len(record["doc_ids"])
    gold = next(iter(record["relevant"]))
    assert record["doc_ids"][0] == gold  # LEDGER-409 is an exact-identifier question

    summary = summarize(retrieval_run)
    bm25 = summary["systems"]["bm25"]
    judged = [r for r in records if r["relevant"]]
    by_hand = sum(metrics.recall_at_k(r["doc_ids"], r["relevant"], 5) for r in judged) / len(judged)
    assert bm25["metrics"]["recall@5"] == pytest.approx(by_hand)
    assert bm25["judged_queries"] == len(judged) == 28
    assert bm25["queries"] == 32
    assert bm25["latency_ms"]["n"] == 32
    assert bm25["repeat_latency_ms"]["n"] == 32
    assert 0.0 <= bm25["metrics"]["ndcg@5"] <= 1.0
    assert "vs_baseline" not in bm25
    comparison = summary["systems"]["hybrid"]["vs_baseline"]
    assert comparison["baseline"] == "bm25"
    assert comparison["metric"] == "ndcg@5"
    assert comparison["paired_queries"] == 28
    assert set(bm25["by_category"]) >= {"multi_hop", "paraphrase", "exact_identifier"}


def test_report_files_are_written_from_the_records(retrieval_run: Path) -> None:
    paths = write_report(retrieval_run)
    markdown = paths["markdown"].read_text(encoding="utf-8")
    assert markdown.startswith("# Benchmark report: test-retrieval")
    assert "| bm25 | 28 |" in markdown
    assert "deterministic hashing test embedder, not a semantic model" in markdown
    assert "Paired comparison with `bm25` on ndcg@5" in markdown
    assert "![recall](charts/recall.svg)" in markdown
    for chart in ("recall", "ndcg", "latency", "quality-vs-latency"):
        assert (
            (retrieval_run / "charts" / f"{chart}.svg")
            .read_text(encoding="utf-8")
            .startswith("<svg")
        )
    page = paths["html"].read_text(encoding="utf-8")
    assert page.startswith("<!DOCTYPE html>")
    assert page.count("<svg") == 4
    assert "<script" not in page
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    assert summary["systems"]["bm25"]["metrics"]["recall@5"] == pytest.approx(
        summarize(retrieval_run)["systems"]["bm25"]["metrics"]["recall@5"]
    )


def test_answer_run_reports_quality_cost_abstention_and_routing(answer_run: Path) -> None:
    summary = summarize(answer_run)
    hybrid = summary["systems"]["hybrid"]
    assert hybrid["answerable_queries"] == 27
    assert sum(hybrid["status_counts"].values()) == 32
    assert hybrid["citation_integrity_rate"] == 1.0
    assert hybrid["citation_coverage"] == 1.0
    assert hybrid["support_methods"] == ["lexical-overlap-v1"]
    assert 0 < hybrid["metrics"]["contains"] < 1
    assert hybrid["abstention"]["recall"] is not None
    assert hybrid["usage"]["llm_calls"] == 1.0
    assert hybrid["usage"]["share_with_estimated_tokens"] == 1.0  # the demo generator reports none
    assert hybrid["forbidden_violations"] == 0
    assert hybrid["routes"] == {}

    adaptive = summary["systems"]["adaptive"]
    assert sum(adaptive["routes"].values()) == 32
    assert adaptive["routes"]["multi_step"] >= 4
    multi = summary["systems"]["multi-hop"]
    assert multi["mean_hops"] > 0
    assert multi["usage"]["retrieval_calls"] > hybrid["usage"]["retrieval_calls"]
    assert multi["metrics"]["evidence_all_gold"] >= hybrid["metrics"]["evidence_all_gold"]

    record = next(
        r
        for r in read_records(answer_run / "records" / "multi-hop.jsonl")
        if r["query_id"] == "hop-01"
    )
    assert "Ines Okafor" in record["answer"]
    assert record["references"] == ["Ines Okafor"]
    assert len(record["cited_doc_ids"]) == 2
    assert record["hops"] == 2

    markdown = write_report(answer_run)["markdown"].read_text(encoding="utf-8")
    assert "extractive demo generator, which copies sentences" in markdown
    assert "### Abstention" in markdown
    assert "### Cost per question (means)" in markdown
    for chart in (
        "answer-quality",
        "evidence",
        "outcomes",
        "quality-vs-calls",
        "routes",
        "latency",
    ):
        assert (answer_run / "charts" / f"{chart}.svg").is_file()


# --------------------------------------------------------------------------- safety


def test_a_finished_run_is_never_overwritten(retrieval_run: Path) -> None:
    with pytest.raises(EvaluationError, match="already contains a run"):
        run_benchmark(retrieval_config(), retrieval_run)
    with pytest.raises(EvaluationError, match="configuration has changed"):
        run_benchmark(retrieval_config(k_values=[1, 10]), retrieval_run, resume=True)


def test_resume_skips_recorded_queries(tmp_path: Path) -> None:
    config = retrieval_config(systems=[{"name": "bm25", "retriever": "bm25"}])
    output = tmp_path / "run"
    run_benchmark(config, output)
    path = output / "records" / "bm25.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines[:10]) + "\n", encoding="utf-8")  # simulate an interruption
    messages: list[str] = []
    manifest = run_benchmark(config, output, resume=True, progress=messages.append)
    assert "bm25: 22 queries to run (10 already recorded)" in messages
    assert manifest["systems"]["bm25"]["queries_run"] == 22
    records = read_records(path)
    assert len(records) == 32
    assert [r["query_id"] for r in records][:10] == [
        json.loads(line)["query_id"] for line in lines[:10]
    ]


def test_index_cache_is_reused_between_runs(tmp_path: Path) -> None:
    config = retrieval_config(
        systems=[{"name": "bm25", "retriever": "bm25"}], index_cache=str(tmp_path / "cache")
    )
    first = run_benchmark(config, tmp_path / "one")
    second = run_benchmark(config, tmp_path / "two")
    assert first["index"]["reused_existing_index"] is False
    assert second["index"]["reused_existing_index"] is True
    assert second["index"]["documents_embedded"] == 0
    assert not (tmp_path / "two" / "index").exists()
    assert (
        summarize(tmp_path / "one")["systems"]["bm25"]["metrics"]
        == summarize(tmp_path / "two")["systems"]["bm25"]["metrics"]
    )


def test_replay_runs_converge_over_rounds(tmp_path: Path) -> None:
    """A model that is answered out of process: misses are queued, then replayed."""
    recording = tmp_path / "answers.jsonl"
    config = answer_config(
        pipeline={
            **PIPELINE,
            "generation": {
                "provider": "replay",
                "model": "external-model",
                "replay_path": str(recording),
            },
        },
        systems=[{"name": "hybrid", "strategy": "hybrid"}],
    )
    output = tmp_path / "run"
    run_benchmark(config, output)
    first = summarize(output)["systems"]["hybrid"]
    assert first["status_counts"] == {"error": 32}
    assert first["errors"] == {"ReplayMissError": 32}

    pending_path = recording.with_suffix(".pending.jsonl")
    pending = [json.loads(line) for line in pending_path.read_text(encoding="utf-8").splitlines()]
    assert len(pending) == 32
    assert all(
        item["purpose"] == "answer" and "<evidence label=" in item["prompt"] for item in pending
    )
    with recording.open("w", encoding="utf-8") as handle:
        for item in pending:  # stand-in for the external model
            reply = {"key": item["key"], "text": "INSUFFICIENT_EVIDENCE", "completion_tokens": 3}
            handle.write(json.dumps(reply) + "\n")
    assert len(load_recording(recording)) == 32

    run_benchmark(config, output, resume=True)
    second = summarize(output)["systems"]["hybrid"]
    assert second["status_counts"] == {"abstained": 32}  # every miss was retried and replayed
    assert second["errors"] == {}
    report = write_report(output)["markdown"].read_text(encoding="utf-8")
    assert "recorded model responses replayed from a file" in report


# --------------------------------------------------------------------------- comparison and config


def test_compare_runs_pairs_identical_query_sets(retrieval_run: Path, tmp_path: Path) -> None:
    other = tmp_path / "other"
    run_benchmark(retrieval_config(), other)
    text = compare_runs([retrieval_run, other])
    assert text.startswith("# Benchmark comparison")
    assert text.count("| bm25 |") >= 2
    assert "Paired difference on ndcg@5" in text
    assert "| bm25 | 28 | 0.000 | [0.000, 0.000] |" in text  # deterministic: identical runs
    with pytest.raises(EvaluationError, match="at least two runs"):
        compare_runs([retrieval_run])


def test_compare_refuses_mixed_modes(retrieval_run: Path, answer_run: Path) -> None:
    with pytest.raises(EvaluationError, match="cannot compare retrieval runs with answer runs"):
        compare_runs([retrieval_run, answer_run])
    with pytest.raises(EvaluationError, match="not a benchmark run directory"):
        summarize(retrieval_run / "records")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"systems": [{"name": "x"}]}, "exactly one of 'retriever' or 'strategy'"),
        ({"systems": [{"name": "x", "retriever": "bm25", "strategy": "hybrid"}]}, "exactly one"),
        ({"systems": [{"name": "Bad Name", "retriever": "bm25"}]}, "pattern"),
        (
            {"systems": [{"name": "a", "retriever": "bm25"}, {"name": "a", "retriever": "dense"}]},
            "unique",
        ),
        (
            {"systems": [{"name": "a", "retriever": "bm25", "overrides": {"embedding": {}}}]},
            "overrides may only change",
        ),
        ({"baseline": "missing"}, "not one of the systems"),
        ({"k_values": [0]}, "k_values must be positive"),
        ({"mode": "answer"}, "answer mode needs a strategy"),
        ({"schema_version": 9}, "unsupported schema_version"),
        ({"unknown_key": 1}, "Extra inputs are not permitted"),
    ],
)
def test_invalid_benchmark_configs_are_rejected(change: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        retrieval_config(**change)


def test_config_file_errors_and_default_run_directory(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="cannot read benchmark config"):
        BenchmarkConfig.from_file(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: x\nmode: retrieval\n", encoding="utf-8")
    with pytest.raises(
        ConfigError, match=r"invalid benchmark config .*\n  dataset: Field required"
    ):
        BenchmarkConfig.from_file(bad)
    first = default_run_directory("demo", tmp_path)
    second = default_run_directory("demo", tmp_path)
    assert first != second  # never the same directory twice
    assert first.name.startswith("demo-")


def test_missing_public_dataset_points_at_the_fetch_command(tmp_path: Path) -> None:
    config = retrieval_config(dataset={"name": "scifact"})
    with pytest.raises(EvaluationError, match="ragforge data fetch scifact"):
        run_benchmark(config, tmp_path / "run", data_dir=tmp_path / "no-data")


# --------------------------------------------------------------------------- CLI


def test_benchmark_cli_round_trip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = tmp_path / "bench.yaml"
    config.write_text(
        "name: cli-bench\nmode: retrieval\ndataset: {name: demo}\nk_values: [1, 5]\n"
        "latency_repeats: 0\nsystems:\n  - {name: bm25, retriever: bm25}\n",
        encoding="utf-8",
    )
    run_dir = tmp_path / "run"
    assert main(["benchmark", "run", "-c", str(config), "-o", str(run_dir)]) == 0
    out = capsys.readouterr().out
    assert "ndcg@5=" in out
    assert (run_dir / "report.md").is_file()
    assert main(["benchmark", "run", "-c", str(config), "-o", str(run_dir)]) == 1
    assert "already contains a run" in capsys.readouterr().err

    assert main(["benchmark", "report", "--run", str(run_dir), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["systems"]["bm25"]["queries"] == 32

    second = tmp_path / "second"
    assert (
        main(["benchmark", "run", "-c", str(config), "-o", str(second), "--no-report", "--json"])
        == 0
    )
    assert json.loads(capsys.readouterr().out)["name"] == "cli-bench"
    assert not (second / "report.md").exists()
    target = tmp_path / "compare.md"
    assert (
        main(["benchmark", "compare", "--runs", str(run_dir), str(second), "-o", str(target)]) == 0
    )
    assert "Benchmark comparison" in target.read_text(encoding="utf-8")

    assert main(["data", "list"]) == 0
    listing = capsys.readouterr().out
    assert "scifact" in listing
    assert "CC BY-SA 4.0" in listing
    assert main(["benchmark", "run", "-c", str(tmp_path / "absent.yaml")]) == 2
