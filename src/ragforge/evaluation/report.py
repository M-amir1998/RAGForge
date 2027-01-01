"""Turn the raw records of a run into metrics, tables and charts.

Everything in a report is computed here from ``records/*.jsonl`` and
``manifest.json``. Values that could not be measured are ``None`` and are
printed as "n/a"; nothing is filled in.
"""

from __future__ import annotations

import html
import json
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from ragforge._util import atomic_write_json, atomic_write_text
from ragforge.contracts.errors import EvaluationError
from ragforge.evaluation import metrics as m
from ragforge.evaluation import svg
from ragforge.evaluation.runner import read_records, safe_name

Block = tuple[Any, ...]
_SMALL_SAMPLE = 30


def load_manifest(run: Path) -> dict[str, Any]:
    path = run / "manifest.json"
    if not path.is_file():
        raise EvaluationError(f"{run} is not a benchmark run directory (no manifest.json)")
    manifest: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return manifest


# --------------------------------------------------------------------------- aggregation


def _latency(values: Sequence[float]) -> dict[str, float | int | None]:
    return {
        "n": len(values),
        "mean": m.mean(values),
        "p50": m.percentile(values, 50),
        "p95": m.percentile(values, 95),
        "p99": m.percentile(values, 99),
    }


def _mean_of(records: Sequence[dict[str, Any]], key: str) -> float | None:
    values = [float(record[key]) for record in records if record.get(key) is not None]
    return m.mean(values)


def _retrieval_scores(record: dict[str, Any], k_values: Sequence[int]) -> dict[str, float]:
    ranked = record.get("doc_ids", [])
    qrels = record["relevant"]
    gold = [doc for doc, grade in qrels.items() if grade > 0]
    scores: dict[str, float] = {}
    for k in k_values:
        for name, function in m.RETRIEVAL_METRICS.items():
            scores[f"{name}@{k}"] = function(ranked, qrels, k)
        scores[f"all_gold@{k}"] = m.all_gold_at_k(ranked, gold, k)
    return scores


def _answer_scores(record: dict[str, Any]) -> dict[str, float]:
    references = record.get("references", [])
    answered = record.get("status") in {"answered", "partial"}
    prediction = _plain(record.get("answer", "")) if answered else ""
    gold = [doc for doc, grade in record["relevant"].items() if grade > 0]
    precision, recall, f1 = m.set_precision_recall_f1(record.get("cited_doc_ids", []), gold)
    return {
        "em": m.exact_match(prediction, references),
        "f1": m.token_f1(prediction, references),
        "contains": m.contains_reference(prediction, references),
        "cited_precision": precision,
        "cited_recall": recall,
        "cited_f1": f1,
        "evidence_recall": m.recall_at_k(record.get("doc_ids", []), record["relevant"], 1000),
        "evidence_all_gold": m.all_gold_at_k(record.get("doc_ids", []), gold, 1000),
    }


def _plain(answer: str) -> str:
    from ragforge.grounding.citations import strip_markers

    return strip_markers(answer)


def summarize_system(
    records: Sequence[dict[str, Any]], mode: str, k_values: Sequence[int]
) -> tuple[dict[str, Any], dict[str, dict[str, float]]]:
    """Aggregate one system. Also returns per-query scores for paired tests."""
    failed = [record for record in records if "error" in record and "status" not in record]
    usable = [record for record in records if record not in failed]
    judged = [record for record in usable if any(g > 0 for g in record["relevant"].values())]
    per_query: dict[str, dict[str, float]] = {}
    summary: dict[str, Any] = {
        "queries": len(records),
        "failed": len(failed),
        "errors": dict(Counter(record["error"] for record in records if "error" in record)),
        "latency_ms": _latency([record["latency_ms"] for record in usable]),
    }
    if mode == "retrieval":
        for record in judged:
            per_query[record["query_id"]] = _retrieval_scores(record, k_values)
        repeats = [value for record in usable for value in record.get("repeat_latency_ms", [])]
        summary["repeat_latency_ms"] = _latency(repeats)
        summary["judged_queries"] = len(judged)
    else:
        # Answer quality is defined for questions that have a reference answer.
        judged = [r for r in usable if r.get("answerable") and r.get("references")]
        for record in judged:
            per_query[record["query_id"]] = _answer_scores(record)
        summary.update(_answer_summary(usable, judged))
    names = sorted({name for scores in per_query.values() for name in scores})
    summary["metrics"] = {
        name: m.mean([scores[name] for scores in per_query.values()]) for name in names
    }
    categories = sorted({record["category"] for record in judged})
    if len(categories) > 1:
        primary = primary_metric(mode, k_values)
        summary["by_category"] = {
            category: {
                "queries": sum(1 for r in judged if r["category"] == category),
                primary: m.mean(
                    [per_query[r["query_id"]][primary] for r in judged if r["category"] == category]
                ),
            }
            for category in categories
        }
    return summary, per_query


def _answer_summary(
    usable: Sequence[dict[str, Any]], judged: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    statuses = Counter(record["status"] for record in usable)
    answered = [record for record in usable if record["status"] in {"answered", "partial"}]
    cited = [record for record in answered if record.get("cited_doc_ids")]
    outcomes = [(bool(r["answerable"]), r["status"] == "abstained") for r in usable]
    has_unanswerable = any(not answerable for answerable, _ in outcomes)
    checked = [r for r in answered if r.get("citation_integrity") is not None]
    violations = sum(
        1
        for record in answered
        if any(
            text.lower() in record.get("answer", "").lower() for text in record.get("forbidden", [])
        )
    )
    estimated = sum(1 for record in usable if record.get("tokens_estimated"))
    return {
        "answerable_queries": len(judged),
        "status_counts": dict(statuses),
        "answered_rate": len(answered) / len(usable) if usable else None,
        "citation_coverage": len(cited) / len(answered) if answered else None,
        "citation_integrity_rate": (
            sum(1 for r in checked if r["citation_integrity"]) / len(checked) if checked else None
        ),
        "support_score": _mean_of(answered, "support_score"),
        "support_methods": sorted(
            {r["support_method"] for r in answered if r.get("support_method")}
        ),
        "abstention": m.abstention_metrics(outcomes) if has_unanswerable else None,
        "forbidden_violations": violations,
        "usage": {
            "llm_calls": _mean_of(usable, "llm_calls"),
            "retrieval_calls": _mean_of(usable, "retrieval_calls"),
            "tool_calls": _mean_of(usable, "tool_calls"),
            "prompt_tokens": _mean_of(usable, "prompt_tokens"),
            "completion_tokens": _mean_of(usable, "completion_tokens"),
            "retrieved_tokens": _mean_of(usable, "retrieved_tokens"),
            "total_prompt_tokens": sum(int(r.get("prompt_tokens") or 0) for r in usable),
            "total_completion_tokens": sum(int(r.get("completion_tokens") or 0) for r in usable),
            "share_with_estimated_tokens": estimated / len(usable) if usable else None,
        },
        "routes": dict(Counter(r["route"] for r in usable if r.get("route"))),
        "mean_hops": _mean_of(usable, "hops"),
    }


def primary_metric(mode: str, k_values: Sequence[int]) -> str:
    # Sentence-long answers are penalized by token F1 against short references,
    # so answer runs are compared on "contains reference".
    return f"ndcg@{max(k_values)}" if mode == "retrieval" else "contains"


def summarize(run: Path) -> dict[str, Any]:
    """Compute the summary of a run from its raw records."""
    manifest = load_manifest(run)
    config = manifest["config"]
    mode, k_values = manifest["mode"], config["k_values"]
    primary = primary_metric(mode, k_values)
    systems: dict[str, Any] = {}
    scores: dict[str, dict[str, dict[str, float]]] = {}
    for spec in config["systems"]:
        name = spec["name"]
        records = read_records(run / "records" / f"{name}.jsonl")
        summary, per_query = summarize_system(records, mode, k_values)
        summary["run_stats"] = manifest.get("systems", {}).get(name, {})
        systems[name], scores[name] = summary, per_query
    baseline = config.get("baseline") or config["systems"][0]["name"]
    for name, per_query in scores.items():
        if name == baseline:
            continue
        shared = sorted(set(per_query) & set(scores[baseline]))
        differences = [per_query[q][primary] - scores[baseline][q][primary] for q in shared]
        interval = m.bootstrap_mean_ci(differences)
        systems[name]["vs_baseline"] = {
            "baseline": baseline,
            "metric": primary,
            "paired_queries": len(shared),
            "mean_difference": m.mean(differences),
            "ci95": list(interval) if interval else None,
        }
    return {
        "run_id": manifest["run_id"],
        "name": manifest["name"],
        "description": manifest.get("description", ""),
        "mode": mode,
        "status": manifest["status"],
        "started_at": manifest.get("started_at"),
        "completed_at": manifest.get("completed_at"),
        "k_values": k_values,
        "primary_metric": primary,
        "baseline": baseline,
        "dataset": manifest["dataset"],
        "index": manifest.get("index", {}),
        "environment": manifest["environment"],
        "git": manifest.get("git"),
        "peak_rss_bytes": manifest.get("peak_rss_bytes"),
        "timing_method": manifest.get("timing_method"),
        "systems": systems,
    }


# --------------------------------------------------------------------------- formatting


def fmt(value: Any, kind: str = "score") -> str:
    """Format a number for a table; ``None`` becomes "n/a"."""
    if value is None:
        return "n/a"
    if kind == "score":
        return f"{float(value):.3f}"
    if kind == "percent":
        return f"{float(value) * 100:.1f}%"
    if kind == "ms":
        return f"{float(value):.1f}"
    if kind == "count":
        return f"{float(value):.2f}"
    if kind == "mb":
        return f"{float(value) / 1e6:.1f}"
    return str(value)


def _subtitle(summary: dict[str, Any], count_key: str = "queries") -> str:
    dataset = summary["dataset"]
    counts = {info.get(count_key) for info in summary["systems"].values()}
    n = "/".join(str(c) for c in sorted(c for c in counts if c is not None))
    embedding = summary["index"].get("embedding", {})
    return (
        f"{dataset['name']} ({dataset['split']}), n={n} queries, "
        f"embedding {embedding.get('name', 'n/a')}, run {summary['run_id']}"
    )


def _metric(name: str) -> Callable[[dict[str, Any]], Any]:
    return lambda system: system["metrics"].get(name)


def _status_count(status: str) -> Callable[[dict[str, Any]], Any]:
    return lambda system: system["status_counts"].get(status, 0)


def _charts(summary: dict[str, Any]) -> dict[str, str]:
    systems = summary["systems"]
    names = list(systems)
    sub = _subtitle(summary)
    charts: dict[str, str] = {}

    def values(getter: Callable[[dict[str, Any]], Any]) -> list[float | None]:
        return [getter(systems[name]) for name in names]

    latency = [
        svg.Series("p50", values(lambda s: s["latency_ms"]["p50"])),
        svg.Series("p95", values(lambda s: s["latency_ms"]["p95"])),
    ]
    if summary["mode"] == "retrieval":
        ks = summary["k_values"]
        shown = sorted({ks[0], ks[len(ks) // 2], ks[-1]})
        top = max(ks)
        charts["recall"] = svg.bar_chart(
            "Recall@k by system (document level)",
            sub,
            names,
            [svg.Series(f"Recall@{k}", values(_metric(f"recall@{k}"))) for k in shown],
            unit="%",
            maximum=1.0,
            axis_label="share of relevant documents retrieved",
        )
        charts["ndcg"] = svg.bar_chart(
            f"nDCG@{top} by system (document level)",
            sub,
            names,
            [svg.Series(f"nDCG@{top}", values(lambda s: s["metrics"].get(f"ndcg@{top}")))],
            maximum=1.0,
            axis_label=f"nDCG@{top} (0-1, higher is better)",
        )
        points = [
            (
                name,
                float(systems[name]["latency_ms"]["p50"]),
                float(systems[name]["metrics"][f"ndcg@{top}"]),
            )
            for name in names
            if systems[name]["latency_ms"]["p50"] is not None
            and f"ndcg@{top}" in systems[name]["metrics"]
        ]
        if points:
            charts["quality-vs-latency"] = svg.scatter_chart(
                f"nDCG@{top} against query latency",
                sub,
                points,
                x_label="median retrieval latency (ms, first call per query)",
                y_label=f"nDCG@{top}",
                y_maximum=1.0,
            )
    else:
        charts["answer-quality"] = svg.bar_chart(
            "Answer quality by strategy",
            _subtitle(summary, "answerable_queries") + " (answerable only)",
            names,
            [
                svg.Series("token F1", values(lambda s: s["metrics"].get("f1"))),
                svg.Series("contains reference", values(lambda s: s["metrics"].get("contains"))),
            ],
            unit="%",
            maximum=1.0,
            axis_label="mean over answerable questions",
        )
        charts["evidence"] = svg.bar_chart(
            "Gold evidence in the final context",
            _subtitle(summary, "answerable_queries") + " (answerable only)",
            names,
            [
                svg.Series(
                    "gold documents found", values(lambda s: s["metrics"].get("evidence_recall"))
                ),
                svg.Series(
                    "all gold documents found",
                    values(lambda s: s["metrics"].get("evidence_all_gold")),
                ),
            ],
            unit="%",
            maximum=1.0,
            axis_label="share of questions / of gold documents",
        )
        order = ["answered", "partial", "abstained", "error"]
        charts["outcomes"] = svg.stacked_bar_chart(
            "Outcome of each run by strategy",
            sub,
            names,
            [svg.Series(status, values(_status_count(status))) for status in order],
            axis_label="number of questions",
        )
        points = [
            (
                name,
                float(systems[name]["usage"]["llm_calls"] or 0),
                float(systems[name]["metrics"]["contains"]),
            )
            for name in names
            if "contains" in systems[name]["metrics"]
        ]
        if points:
            charts["quality-vs-calls"] = svg.scatter_chart(
                "Answers containing the reference against model calls per question",
                sub,
                points,
                x_label="mean model calls per question",
                y_label="contains reference",
                y_maximum=1.0,
            )
        routes = sorted({route for name in names for route in systems[name].get("routes", {})})
        routed = [name for name in names if systems[name].get("routes")]
        if routes and routed:
            charts["routes"] = svg.stacked_bar_chart(
                "Routing decisions",
                sub,
                routed,
                [
                    svg.Series(route, [systems[name]["routes"].get(route, 0) for name in routed])
                    for route in routes
                ],
                axis_label="number of questions",
            )
    charts["latency"] = svg.bar_chart(
        "Latency per query by system",
        sub,
        names,
        latency,
        unit=" ms",
        axis_label="milliseconds (first call per query, single process)",
    )
    return charts


# --------------------------------------------------------------------------- report blocks


def _sampling(dataset: dict[str, Any]) -> str:
    sampled = any("Seeded sample" in note for note in dataset.get("notes", []))
    if not sampled:
        return "all judged queries of the split"
    return f"seeded sample, seed {dataset.get('sampling_seed')}"


def _environment_rows(summary: dict[str, Any]) -> list[list[str]]:
    env, index, dataset = summary["environment"], summary["index"], summary["dataset"]
    git = summary.get("git") or {}
    embedding = index.get("embedding", {})
    generator = index.get("generator", {})
    commit = git.get("commit", "n/a")
    rows = [
        ["Dataset", f"{dataset['name']} / {dataset['split']} ({dataset['license']})"],
        ["Dataset revision", str(dataset.get("revision") or "n/a")],
        [
            "Corpus",
            f"{dataset['document_count']} documents, content hash {dataset['content_hash']}",
        ],
        ["Queries", f"{dataset['query_count']} ({_sampling(dataset)})"],
        [
            "Embedding model",
            f"{embedding.get('name')} @ {embedding.get('revision')} "
            f"({embedding.get('dimension')} dimensions, kind: {embedding.get('kind')})",
        ],
        [
            "Generator",
            f"{generator.get('provider')}/{generator.get('model')} (kind: {generator.get('kind')})",
        ],
        ["Chunking", json.dumps(index.get("chunking", {}), sort_keys=True)],
        [
            "Index",
            f"{index.get('documents')} documents, {index.get('chunks')} chunks, "
            f"{fmt(index.get('index_bytes'), 'mb')} MB on disk",
        ],
        [
            "Index build",
            "reused an existing index (no embedding in this run)"
            if index.get("reused_existing_index")
            else f"{index.get('ingest_seconds')} s for {index.get('documents_embedded')} documents "
            f"({index.get('documents_per_second')} documents/s)",
        ],
        [
            "Peak process memory",
            f"{fmt(summary.get('peak_rss_bytes'), 'mb')} MB (upper bound, whole process)",
        ],
        [
            "Machine",
            f"{env['platform']}, {env['cpu_count']} logical "
            f"CPUs, {env['memory_gb']} GB RAM, CPU only",
        ],
        [
            "Software",
            f"ragforge {env['ragforge']}, Python {env['python']}, "
            + ", ".join(f"{k} {v}" for k, v in env["packages"].items()),
        ],
        ["Code", f"{commit}{' (uncommitted changes present)' if git.get('dirty') else ''}"],
        ["Timing", str(summary.get("timing_method"))],
    ]
    return rows


def _blocks(summary: dict[str, Any], charts: dict[str, str]) -> list[Block]:
    systems = summary["systems"]
    mode = summary["mode"]
    primary = summary["primary_metric"]
    blocks: list[Block] = [
        ("h1", f"Benchmark report: {summary['name']}"),
        ("p", summary["description"] or "No description."),
        (
            "p",
            f"Run `{summary['run_id']}`, mode `{mode}`, status `{summary['status']}`, "
            f"started {summary['started_at']}, completed {summary.get('completed_at') or 'n/a'}.",
        ),
        ("h2", "Setup"),
        ("table", ["Item", "Value"], _environment_rows(summary)),
    ]
    for note in summary["dataset"].get("notes", []):
        blocks.append(("p", f"Dataset note: {note}"))

    blocks.append(("h2", "Results"))
    if mode == "retrieval":
        ks = summary["k_values"]
        top = max(ks)
        headers = [
            "System",
            "Queries",
            *[f"Recall@{k}" for k in ks],
            f"Precision@{top}",
            f"MRR@{top}",
            f"nDCG@{top}",
            f"MAP@{top}",
        ]
        rows = []
        for name, info in systems.items():
            metrics = info["metrics"]
            rows.append(
                [
                    name,
                    str(info.get("judged_queries", info["queries"])),
                    *[fmt(metrics.get(f"recall@{k}")) for k in ks],
                    fmt(metrics.get(f"precision@{top}")),
                    fmt(metrics.get(f"mrr@{top}")),
                    fmt(metrics.get(f"ndcg@{top}")),
                    fmt(metrics.get(f"map@{top}")),
                ]
            )
        blocks.append(("table", headers, rows))
        blocks.append(
            (
                "p",
                "Metrics are document level: chunk hits are "
                "collapsed to their documents in rank order. "
                "Unjudged documents count as not relevant.",
            )
        )
        for key in ("recall", "ndcg"):
            blocks.append(("chart", key))
    else:
        headers = [
            "Strategy",
            "Answerable",
            "EM",
            "Token F1",
            "Contains ref.",
            "Answered",
            "Citation coverage",
            "Citation integrity",
            "Support",
            "Evidence recall",
            "All gold found",
        ]
        rows = []
        for name, info in systems.items():
            metrics = info["metrics"]
            rows.append(
                [
                    name,
                    str(info["answerable_queries"]),
                    fmt(metrics.get("em")),
                    fmt(metrics.get("f1")),
                    fmt(metrics.get("contains")),
                    fmt(info["answered_rate"], "percent"),
                    fmt(info["citation_coverage"], "percent"),
                    fmt(info["citation_integrity_rate"], "percent"),
                    fmt(info["support_score"]),
                    fmt(metrics.get("evidence_recall")),
                    fmt(metrics.get("evidence_all_gold")),
                ]
            )
        blocks.append(("table", headers, rows))
        blocks.append(
            (
                "p",
                "EM, token F1 and 'contains reference' are "
                "means over answerable questions; an abstention "
                "scores 0. Citation integrity is a mechanical "
                "check of ids and quotes. 'Support' is a "
                "heuristic score and not a measure of correctness.",
            )
        )
        for key in ("answer-quality", "evidence", "outcomes"):
            blocks.append(("chart", key))
        if any(info.get("abstention") for info in systems.values()):
            headers = [
                "Strategy",
                "Abstention precision",
                "Abstention recall",
                "False-answer rate",
                "Missed-answer rate",
                "Forbidden strings in answers",
            ]
            rows = []
            for name, info in systems.items():
                a = info.get("abstention") or {}
                rows.append(
                    [
                        name,
                        fmt(a.get("precision"), "percent"),
                        fmt(a.get("recall"), "percent"),
                        fmt(a.get("false_answer_rate"), "percent"),
                        fmt(a.get("missed_answer_rate"), "percent"),
                        str(info["forbidden_violations"]),
                    ]
                )
            blocks.extend([("h3", "Abstention"), ("table", headers, rows)])
        headers = [
            "Strategy",
            "Model calls",
            "Retrievals",
            "Tool calls",
            "Prompt tokens",
            "Completion tokens",
            "Estimated token counts",
            "Mean hops",
        ]
        rows = []
        for name, info in systems.items():
            usage = info["usage"]
            rows.append(
                [
                    name,
                    fmt(usage["llm_calls"], "count"),
                    fmt(usage["retrieval_calls"], "count"),
                    fmt(usage["tool_calls"], "count"),
                    fmt(usage["prompt_tokens"], "ms"),
                    fmt(usage["completion_tokens"], "ms"),
                    fmt(usage["share_with_estimated_tokens"], "percent"),
                    fmt(info["mean_hops"], "count"),
                ]
            )
        blocks.extend([("h3", "Cost per question (means)"), ("table", headers, rows)])
        blocks.append(
            (
                "p",
                "Strategies differ in how many model calls "
                "and how much context they use; compare quality "
                "together with this table, not in isolation.",
            )
        )
        for key in ("quality-vs-calls", "routes"):
            if key in charts:
                blocks.append(("chart", key))

    blocks.append(("h3", "Latency"))
    headers = ["System", "n", "mean ms", "p50 ms", "p95 ms", "p99 ms", "Index load s", "Warm-up s"]
    rows = []
    for name, info in systems.items():
        lat, stats = info["latency_ms"], info.get("run_stats", {})
        rows.append(
            [
                name,
                str(lat["n"]),
                fmt(lat["mean"], "ms"),
                fmt(lat["p50"], "ms"),
                fmt(lat["p95"], "ms"),
                fmt(lat["p99"], "ms"),
                str(stats.get("index_load_seconds", "n/a")),
                str(stats.get("warmup_seconds", "n/a")),
            ]
        )
    blocks.append(("table", headers, rows))
    if mode == "retrieval":
        headers = ["System", "n", "repeat p50 ms", "repeat p95 ms"]
        rows = [
            [
                name,
                str(info["repeat_latency_ms"]["n"]),
                fmt(info["repeat_latency_ms"]["p50"], "ms"),
                fmt(info["repeat_latency_ms"]["p95"], "ms"),
            ]
            for name, info in systems.items()
        ]
        blocks.append(("p", "Immediate repeats of the same query (query-embedding cache warm):"))
        blocks.append(("table", headers, rows))
        blocks.append(("chart", "quality-vs-latency"))
    blocks.append(("chart", "latency"))

    compared = [
        (name, info["vs_baseline"]) for name, info in systems.items() if "vs_baseline" in info
    ]
    if compared:
        blocks.append(("h3", f"Paired comparison with `{summary['baseline']}` on {primary}"))
        rows = []
        for name, cmp in compared:
            interval = cmp["ci95"]
            verdict = "n/a"
            if interval:
                verdict = (
                    "interval excludes 0"
                    if interval[0] > 0 or interval[1] < 0
                    else "interval includes 0"
                )
            rows.append(
                [
                    name,
                    str(cmp["paired_queries"]),
                    fmt(cmp["mean_difference"]),
                    f"[{fmt(interval[0])}, {fmt(interval[1])}]" if interval else "n/a",
                    verdict,
                ]
            )
        blocks.append(
            (
                "table",
                [
                    "System",
                    "Paired queries",
                    "Mean difference",
                    "95% bootstrap interval",
                    "Reading",
                ],
                rows,
            )
        )
        blocks.append(
            (
                "p",
                "Percentile bootstrap over per-query "
                "differences (2,000 resamples). An interval that "
                "includes 0 means this run cannot distinguish the two systems on this metric.",
            )
        )

    if any("by_category" in info for info in systems.values()):
        categories = sorted({c for info in systems.values() for c in info.get("by_category", {})})
        headers = ["System", *categories]
        rows = []
        for name, info in systems.items():
            by = info.get("by_category", {})
            rows.append(
                [
                    name,
                    *[
                        f"{fmt(by[c][primary])} (n={by[c]['queries']})" if c in by else "n/a"
                        for c in categories
                    ],
                ]
            )
        blocks.extend([("h3", f"{primary} by category"), ("table", headers, rows)])

    blocks.append(("h2", "Limitations of this run"))
    blocks.append(("list", _limitations(summary)))
    blocks.append(("h2", "Reproduce"))
    blocks.append(
        (
            "code",
            "ragforge benchmark run --config <the config of "
            f"this run> --output runs/{summary['name']}-repro\n"
            f"ragforge benchmark report --run runs/{summary['name']}-repro",
        )
    )
    blocks.append(
        (
            "p",
            "The exact configuration, query ids, dataset "
            "hash and environment are in `manifest.json`; "
            "raw per-query records are in `records/`.",
        )
    )
    return blocks


def _limitations(summary: dict[str, Any]) -> list[str]:
    notes: list[str] = []
    index = summary["index"]
    counts = [info["queries"] for info in summary["systems"].values()]
    if counts and min(counts) < _SMALL_SAMPLE:
        notes.append(
            f"Small sample ({min(counts)} queries): "
            "differences between systems are indicative only."
        )
    if index.get("embedding", {}).get("kind") == "test":
        notes.append(
            "The embedder is the deterministic hashing "
            "test embedder, not a semantic model. Dense and "
            "hybrid numbers say nothing about real embedding models."
        )
    generators = {
        info.get("run_stats", {}).get("generator", {}).get("kind")
        for info in summary["systems"].values()
    }
    if summary["mode"] == "answer" and "test" in generators:
        notes.append(
            "Answers come from the extractive demo generator, "
            "which copies sentences. Answer-quality "
            "numbers describe that component, not a language model."
        )
    if summary["mode"] == "answer" and "replay" in generators:
        notes.append(
            "Answers are recorded model responses replayed "
            "from a file. The run is reproducible only with "
            "that recording; the model itself was called outside this package. Latency and "
            "token counts do not include the model: replayed calls return instantly and token "
            "counts are tokenizer estimates."
        )
    failed = sum(info["failed"] for info in summary["systems"].values())
    if failed:
        notes.append(
            f"{failed} queries failed and are excluded from "
            "quality metrics; see the `errors` field per system."
        )
    if summary["status"] != "completed":
        notes.append("The run did not complete; results cover only the recorded queries.")
    notes.append(
        "Latency is measured in a single process on the "
        "machine listed above, with other programs running; "
        "it is not a load test."
    )
    notes.append(
        "Peak memory is the whole-process peak reported by "
        "the operating system, including the interpreter "
        "and imported libraries."
    )
    return notes


# --------------------------------------------------------------------------- rendering


def _markdown(blocks: Sequence[Block]) -> str:
    out: list[str] = []
    for block in blocks:
        kind = block[0]
        if kind in {"h1", "h2", "h3"}:
            out.append(f"{'#' * int(kind[1])} {block[1]}")
        elif kind == "p":
            out.append(str(block[1]))
        elif kind == "list":
            out.append("\n".join(f"- {item}" for item in block[1]))
        elif kind == "code":
            out.append(f"```bash\n{block[1]}\n```")
        elif kind == "chart":
            out.append(f"![{block[1]}](charts/{block[1]}.svg)")
        elif kind == "table":
            headers, rows = block[1], block[2]
            lines = [
                "| " + " | ".join(headers) + " |",
                "|" + "|".join("---" for _ in headers) + "|",
            ]
            lines.extend(
                "| " + " | ".join(cell.replace("|", "\\|") for cell in row) + " |" for row in rows
            )
            out.append("\n".join(lines))
    return "\n\n".join(out) + "\n"


_STYLE = (
    "body{font-family:system-ui,-apple-system,'Segoe "
    "UI',sans-serif;color:#191919;background:#f9f9f9;"
    "max-width:1040px;margin:2rem auto;padding:0 1rem;line-height:1.5}"
    "table{border-collapse:collapse;margin:1rem 0;"
    "font-size:.875rem;background:#fff;display:block;overflow-x:auto}"
    "th,td{border:1px solid #e7e7e7;padding:.35rem .6rem;"
    "text-align:left;font-variant-numeric:tabular-nums}"
    "th{color:#666;font-weight:600}pre{background:#fff;"
    "border:1px solid #e7e7e7;padding:.75rem;overflow-x:auto}"
    "figure{margin:1.25rem 0;overflow-x:auto}code{font-size:.9em}"
)


def _html(blocks: Sequence[Block], charts: dict[str, str], title: str) -> str:
    def inline(text: str) -> str:
        escaped = html.escape(text)
        parts = escaped.split("`")
        return "".join(f"<code>{part}</code>" if i % 2 else part for i, part in enumerate(parts))

    out = [
        "<!DOCTYPE html>",
        f'<html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title>',
        f"<style>{_STYLE}</style></head><body>",
    ]
    for block in blocks:
        kind = block[0]
        if kind in {"h1", "h2", "h3"}:
            out.append(f"<{kind}>{inline(block[1])}</{kind}>")
        elif kind == "p":
            out.append(f"<p>{inline(block[1])}</p>")
        elif kind == "list":
            out.append("<ul>" + "".join(f"<li>{inline(item)}</li>" for item in block[1]) + "</ul>")
        elif kind == "code":
            out.append(f"<pre>{html.escape(block[1])}</pre>")
        elif kind == "chart":
            out.append(f"<figure>{charts[block[1]]}</figure>")
        elif kind == "table":
            head = "".join(f"<th>{html.escape(cell)}</th>" for cell in block[1])
            body = "".join(
                "<tr>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in row) + "</tr>"
                for row in block[2]
            )
            out.append(f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>")
    out.append("</body></html>")
    return "\n".join(out) + "\n"


def write_report(run: Path) -> dict[str, Path]:
    """Write ``summary.json``, ``report.md``, ``report.html`` and ``charts/*.svg``."""
    summary = summarize(run)
    if not any(info["queries"] for info in summary["systems"].values()):
        raise EvaluationError(f"{run} has no records to report on")
    charts = _charts(summary)
    blocks = [
        block for block in _blocks(summary, charts) if block[0] != "chart" or block[1] in charts
    ]
    paths = {
        "summary": run / "summary.json",
        "markdown": run / "report.md",
        "html": run / "report.html",
    }
    atomic_write_json(paths["summary"], summary)
    for name, content in charts.items():
        atomic_write_text(run / "charts" / f"{safe_name(name)}.svg", content)
    atomic_write_text(paths["markdown"], _markdown(blocks))
    atomic_write_text(
        paths["html"], _html(blocks, charts, f"RAGForge benchmark: {summary['name']}")
    )
    return paths


# --------------------------------------------------------------------------- comparison


def compare_runs(runs: Sequence[Path]) -> str:
    """Markdown comparison of several runs.

    Systems are listed per run. Where two runs contain a system with the same
    name evaluated on the same query ids, the paired difference of the
    primary metric (second run minus first) is reported with a bootstrap
    interval.
    """
    if len(runs) < 2:
        raise EvaluationError("compare needs at least two runs")
    summaries = [summarize(run) for run in runs]
    modes = {summary["mode"] for summary in summaries}
    if len(modes) != 1:
        raise EvaluationError("cannot compare retrieval runs with answer runs")
    primary = summaries[0]["primary_metric"]
    if any(summary["primary_metric"] != primary for summary in summaries):
        raise EvaluationError("runs use different k values; their primary metrics differ")
    blocks: list[Block] = [("h1", "Benchmark comparison")]
    rows = []
    for summary in summaries:
        for name, info in summary["systems"].items():
            rows.append(
                [
                    summary["run_id"],
                    summary["dataset"]["name"],
                    name,
                    str(info["queries"]),
                    fmt(info["metrics"].get(primary)),
                    fmt(info["latency_ms"]["p50"], "ms"),
                    fmt(info["latency_ms"]["p95"], "ms"),
                ]
            )
    blocks.append(
        ("table", ["Run", "Dataset", "System", "Queries", primary, "p50 ms", "p95 ms"], rows)
    )

    first, second = runs[0], runs[1]
    k_values = summaries[0]["k_values"]
    mode = summaries[0]["mode"]
    paired_rows = []
    for name in summaries[0]["systems"]:
        if name not in summaries[1]["systems"]:
            continue
        _, a = summarize_system(read_records(first / "records" / f"{name}.jsonl"), mode, k_values)
        _, b = summarize_system(read_records(second / "records" / f"{name}.jsonl"), mode, k_values)
        shared = sorted(set(a) & set(b))
        if not shared or set(a) != set(b):
            paired_rows.append([name, str(len(shared)), "n/a", "query sets differ; no paired test"])
            continue
        differences = [b[q][primary] - a[q][primary] for q in shared]
        interval = m.bootstrap_mean_ci(differences)
        paired_rows.append(
            [
                name,
                str(len(shared)),
                fmt(m.mean(differences)),
                f"[{fmt(interval[0])}, {fmt(interval[1])}]" if interval else "n/a",
            ]
        )
    if paired_rows:
        blocks.append(
            (
                "h2",
                f"Paired difference on {primary}: "
                f"`{summaries[1]['run_id']}` minus `{summaries[0]['run_id']}`",
            )
        )
        blocks.append(
            (
                "table",
                ["System", "Paired queries", "Mean difference", "95% bootstrap interval"],
                paired_rows,
            )
        )
    if summaries[0]["dataset"]["content_hash"] != summaries[1]["dataset"]["content_hash"]:
        blocks.append(
            (
                "p",
                "Warning: the runs use different corpora; "
                "their numbers are not directly comparable.",
            )
        )
    return _markdown(blocks)
