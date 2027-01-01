"""Benchmark runner: one dataset, one index, several systems, raw per-query records.

A run directory contains everything needed to re-derive the report::

    <run>/manifest.json            configuration, dataset and environment
    <run>/records/<system>.jsonl   one line per query, appended as it finishes
    <run>/index/                   the index (unless ``index_cache`` is set)

Records are raw observations (ranked document ids, answers, timings, usage).
Metrics are computed from them by :mod:`ragforge.evaluation.report`, never
stored as the only copy. A run can be resumed: queries that already have a
record are skipped, and records that ended in a replay miss are retried.
"""

from __future__ import annotations

import json
import re
import secrets
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from ragforge._util import atomic_write_json
from ragforge.config.schema import PipelineConfig
from ragforge.contracts.errors import ConfigError, EvaluationError, RAGForgeError
from ragforge.contracts.ids import stable_hash
from ragforge.contracts.models import AnswerResult, MetadataValue
from ragforge.evaluation import acquire, resources
from ragforge.evaluation.datasets import (
    EvalDataset,
    EvalQuery,
    load_beir,
    load_demo_fixture,
    load_hotpotqa_distractor,
)
from ragforge.evaluation.metrics import unique_in_order
from ragforge.orchestration.pipeline import RAGPipeline

BENCHMARK_SCHEMA_VERSION = 1
_OVERRIDABLE = frozenset({"retrieval", "reranking", "context", "generation", "graph", "budget"})
#: Errors that a resumed run should try again instead of keeping.
_RETRY_ERRORS = frozenset({"ReplayMissError"})

Progress = Callable[[str], None]


class _Spec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DatasetSpec(_Spec):
    #: "demo" is bundled; "scifact" and "hotpotqa" must be fetched first;
    #: "beir" loads any BEIR-format directory given in ``path``.
    name: Literal["demo", "scifact", "hotpotqa", "beir"]
    path: str | None = None
    split: str = "test"
    max_queries: int | None = Field(default=None, ge=1)
    max_documents: int | None = Field(default=None, ge=1)
    seed: int = 0


class SystemSpec(_Spec):
    """One row of the comparison: a retriever or a strategy plus overrides."""

    name: str = Field(pattern=r"^[a-z0-9][a-z0-9._+-]{0,63}$")
    description: str = ""
    retriever: Literal["bm25", "dense", "hybrid"] | None = None
    strategy: str | None = None
    params: dict[str, MetadataValue] = Field(default_factory=dict)
    #: Pipeline sections to change for this system, e.g. ``{"reranking": {...}}``.
    #: Index-defining sections (embedding, chunking) cannot be overridden.
    overrides: dict[str, dict[str, Any]] = Field(default_factory=dict)
    #: Timed repetitions for this system only (retrieval mode). Set to 0 for
    #: expensive systems such as cross-encoder reranking.
    latency_repeats: int | None = Field(default=None, ge=0, le=20)

    @model_validator(mode="after")
    def _one_target(self) -> SystemSpec:
        if (self.retriever is None) == (self.strategy is None):
            raise ValueError("set exactly one of 'retriever' or 'strategy'")
        illegal = set(self.overrides) - _OVERRIDABLE
        if illegal:
            raise ValueError(
                f"overrides may only change {sorted(_OVERRIDABLE)}, not {sorted(illegal)}"
            )
        return self


class BenchmarkConfig(_Spec):
    schema_version: int = BENCHMARK_SCHEMA_VERSION
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]{0,63}$")
    description: str = ""
    #: "retrieval" scores ranked documents and needs no generator;
    #: "answer" runs the full strategies and scores answers and citations.
    mode: Literal["retrieval", "answer"]
    dataset: DatasetSpec
    pipeline: dict[str, Any] = Field(default_factory=dict)
    systems: list[SystemSpec] = Field(min_length=1)
    k_values: list[int] = Field(default=[1, 3, 5, 10], min_length=1)
    #: Chunks retrieved per query in retrieval mode; must yield at least
    #: ``max(k_values)`` distinct documents.
    retrieval_depth: int = Field(default=30, ge=1, le=1000)
    warmup_queries: int = Field(default=2, ge=0, le=50)
    #: Extra timed repetitions per query in retrieval mode (query cache warm).
    latency_repeats: int = Field(default=2, ge=0, le=20)
    #: Directory for indexes shared between runs (keyed by corpus and settings).
    index_cache: str | None = None
    #: System that paired comparisons are made against (default: the first).
    baseline: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> BenchmarkConfig:
        if self.schema_version != BENCHMARK_SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version {self.schema_version}")
        names = [system.name for system in self.systems]
        if len(set(names)) != len(names):
            raise ValueError("system names must be unique")
        if self.baseline is not None and self.baseline not in names:
            raise ValueError(f"baseline {self.baseline!r} is not one of the systems")
        if any(k <= 0 for k in self.k_values):
            raise ValueError("k_values must be positive")
        if self.mode == "answer" and any(system.strategy is None for system in self.systems):
            raise ValueError("answer mode needs a strategy for every system")
        return self

    @classmethod
    def from_file(cls, path: str | Path) -> BenchmarkConfig:
        try:
            raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        except OSError as exc:
            raise ConfigError(f"cannot read benchmark config {path}: {exc}") from exc
        except yaml.YAMLError as exc:
            raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
        try:
            return cls.model_validate(raw or {})
        except ValidationError as exc:
            lines = [f"invalid benchmark config {path}:"]
            lines.extend(
                f"  {'.'.join(str(part) for part in error['loc']) or '<root>'}: {error['msg']}"
                for error in exc.errors()
            )
            raise ConfigError("\n".join(lines)) from exc

    def fingerprint(self) -> str:
        """Hash of everything that affects results (used to guard resuming)."""
        return stable_hash(json.dumps(self.model_dump(mode="json"), sort_keys=True))[:16]


# --------------------------------------------------------------------------- dataset loading


def load_dataset(spec: DatasetSpec, data_dir: Path | None = None) -> EvalDataset:
    """Load the dataset named in the config. Never downloads anything."""
    if spec.name == "demo":
        dataset = load_demo_fixture()
        if spec.max_queries is not None:
            raise EvaluationError("the demo dataset is always run in full")
        return dataset
    directory = acquire.data_directory(data_dir)
    if spec.name == "beir":
        if spec.path is None:
            raise EvaluationError("dataset.path is required for a BEIR directory")
        path = Path(spec.path)
        return load_beir(
            path,
            name=path.name,
            split=spec.split,
            license="see the dataset's own terms",
            source=str(path.name),
            max_queries=spec.max_queries,
            max_documents=spec.max_documents,
            seed=spec.seed,
        )
    source = acquire.SOURCES[spec.name]
    path = Path(spec.path) if spec.path else acquire.dataset_path(spec.name, directory)
    if not path.exists():
        raise EvaluationError(
            f"dataset {spec.name!r} not found at {path}. Download it first with: "
            f"ragforge data fetch {spec.name}"
        )
    checksum_file = directory / f"{source.filename}.{source.checksum_algorithm}"
    revision = None
    if checksum_file.is_file():
        digest = checksum_file.read_text(encoding="utf-8").strip()
        revision = f"{source.checksum_algorithm}:{digest}"
    if spec.name == "scifact":
        return load_beir(
            path,
            name="scifact",
            split=spec.split,
            license=source.license,
            source=source.url,
            revision=revision,
            max_queries=spec.max_queries,
            max_documents=spec.max_documents,
            seed=spec.seed,
        )
    return load_hotpotqa_distractor(
        path, max_queries=spec.max_queries or 100, seed=spec.seed, revision=revision
    )


# --------------------------------------------------------------------------- records


def _append(path: Path, record: dict[str, Any]) -> None:
    """Append one record and flush it, so an interrupted run loses at most the
    query that was in flight."""
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()


def read_records(path: Path) -> list[dict[str, Any]]:
    """Records of one system; the last record for a query id wins."""
    if not path.is_file():
        return []
    latest: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise EvaluationError(f"{path}:{number}: corrupt record: {exc}") from exc
            latest[record["query_id"]] = record
    return list(latest.values())


def _base_record(system: SystemSpec, query: EvalQuery) -> dict[str, Any]:
    return {
        "system": system.name,
        "query_id": query.query_id,
        "category": query.category,
        "answerable": query.answerable,
        "relevant": query.qrels,
    }


def _retrieval_record(
    pipeline: RAGPipeline, system: SystemSpec, query: EvalQuery, depth: int, repeats: int
) -> dict[str, Any]:
    def once() -> tuple[list[str], float]:
        started = time.perf_counter()
        if system.retriever is not None:
            result = pipeline.retrieve(query.text, retriever=system.retriever, k=depth)
        else:
            result = pipeline.retrieve(query.text, strategy=system.strategy, params=system.params)
        elapsed = (time.perf_counter() - started) * 1000.0
        return [hit.chunk.document_id for hit in result.hits], elapsed

    record = _base_record(system, query)
    documents, first = once()
    record["chunk_hits"] = len(documents)
    record["doc_ids"] = unique_in_order(documents)
    record["latency_ms"] = round(first, 3)
    record["repeat_latency_ms"] = [round(once()[1], 3) for _ in range(repeats)]
    return record


def _route_of(result: AnswerResult) -> str | None:
    for event in result.trace:
        if event.kind == "decide" and event.name == "route":
            return str(event.data.get("route"))
    return None


def _answer_record(pipeline: RAGPipeline, system: SystemSpec, query: EvalQuery) -> dict[str, Any]:
    started = time.perf_counter()
    result = pipeline.ask(query.text, strategy=system.strategy, params=system.params)
    elapsed = (time.perf_counter() - started) * 1000.0
    record = _base_record(system, query)
    record.update(
        {
            "references": list(query.reference_answers),
            "forbidden": list(query.forbidden),
            "status": result.status.value,
            "reason": result.reason,
            "termination": result.termination,
            "answer": result.answer,
            "cited_doc_ids": unique_in_order([c.document_id for c in result.citations]),
            "doc_ids": unique_in_order([e.document_id for e in result.evidence]),
            "citation_integrity": result.quality.citation_integrity,
            "support_score": result.quality.support_score,
            "support_method": result.quality.support_method,
            "retrieval_grade": result.quality.retrieval_grade,
            "llm_calls": result.usage.llm_calls,
            "retrieval_calls": result.usage.retrieval_calls,
            "tool_calls": result.usage.tool_calls,
            "prompt_tokens": result.usage.prompt_tokens,
            "completion_tokens": result.usage.completion_tokens,
            "tokens_estimated": result.usage.tokens_estimated,
            "retrieved_tokens": result.usage.retrieved_tokens,
            "latency_ms": round(elapsed, 3),
            "timings_ms": {name: round(value, 3) for name, value in result.timings_ms.items()},
            "route": _route_of(result),
            "hops": sum(1 for event in result.trace if event.kind == "hop"),
        }
    )
    if result.termination == "provider_error" and result.reason:
        record["error"] = result.reason.split(":", 1)[0]
    return record


# --------------------------------------------------------------------------- run


def _index_key(dataset: EvalDataset, base: PipelineConfig) -> str:
    return stable_hash(
        dataset.content_hash(),
        base.embedding.model_dump_json(),
        base.chunking.model_dump_json(),
    )[:16]


def default_run_directory(name: str, root: Path = Path("runs")) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return root / f"{name}-{stamp}-{secrets.token_hex(3)}"


def run_benchmark(
    config: BenchmarkConfig,
    output: Path,
    *,
    resume: bool = False,
    data_dir: Path | None = None,
    progress: Progress = lambda message: None,
) -> dict[str, Any]:
    """Execute a benchmark and return the final manifest."""
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and not resume:
        raise EvaluationError(
            f"{output} already contains a run; choose another --output or pass --resume"
        )
    dataset = load_dataset(config.dataset, data_dir)
    if not dataset.queries:
        raise EvaluationError("the dataset has no queries to evaluate")
    (output / "records").mkdir(parents=True, exist_ok=True)

    previous: dict[str, Any] = {}
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous.get("fingerprint") != config.fingerprint():
            raise EvaluationError("cannot resume: the benchmark configuration has changed")
        if previous.get("dataset", {}).get("content_hash") != dataset.content_hash():
            raise EvaluationError("cannot resume: the dataset content has changed")

    pipeline_data = {key: value for key, value in config.pipeline.items() if key != "index"}
    probe = PipelineConfig.from_dict(pipeline_data)
    if config.index_cache:
        index_dir = Path(config.index_cache) / _index_key(dataset, probe)
    else:
        index_dir = output / "index"
    base = PipelineConfig.from_dict({**pipeline_data, "index": {"path": str(index_dir)}})

    manifest: dict[str, Any] = {
        "schema_version": BENCHMARK_SCHEMA_VERSION,
        "run_id": previous.get("run_id") or output.name,
        "name": config.name,
        "description": config.description,
        "mode": config.mode,
        "status": "running",
        "started_at": previous.get("started_at") or datetime.now(UTC).isoformat(timespec="seconds"),
        "fingerprint": config.fingerprint(),
        "config": config.model_dump(mode="json"),
        "pipeline": base.model_dump(mode="json", exclude={"index"}),
        "dataset": {**dataset.info.__dict__, "content_hash": dataset.content_hash()},
        "query_ids": dataset.query_ids(),
        "environment": resources.environment(),
        "git": resources.git_revision(),
        "timing_method": (
            "time.perf_counter around each call, single process, sequential queries; "
            "first call per query reported as latency, immediate repeats separately"
        ),
        "systems": previous.get("systems", {}),
    }
    atomic_write_json(manifest_path, manifest)

    progress(f"indexing {len(dataset.documents)} documents")
    index_stats = _build_index(base, dataset, index_dir)
    # A resumed run finds the index already built; keep the original build
    # statistics instead of replacing them with "reused".
    manifest["index"] = previous.get("index") or index_stats
    manifest["passes"] = int(previous.get("passes", 0)) + 1
    atomic_write_json(manifest_path, manifest)

    for system in config.systems:
        stats = _run_system(config, system, base, dataset, output, progress)
        earlier = manifest["systems"].get(system.name, {})
        stats["passes"] = int(earlier.get("passes", 0)) + 1
        stats["queries_run_total"] = int(earlier.get("queries_run_total", 0)) + stats["queries_run"]
        stats["wall_seconds_total"] = round(
            float(earlier.get("wall_seconds_total", 0.0)) + stats["wall_seconds"], 3
        )
        manifest["systems"][system.name] = stats
        atomic_write_json(manifest_path, manifest)

    manifest["status"] = "completed"
    manifest["completed_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    manifest["peak_rss_bytes"] = resources.peak_rss_bytes()
    atomic_write_json(manifest_path, manifest)
    return manifest


def _build_index(base: PipelineConfig, dataset: EvalDataset, index_dir: Path) -> dict[str, Any]:
    before = resources.rss_bytes()
    started = time.perf_counter()
    with RAGPipeline.from_config(base) as pipeline:
        report = pipeline.ingest_documents(dataset.documents)
        seconds = time.perf_counter() - started
        manifest = pipeline.manifest
        after = resources.rss_bytes()
        generator = pipeline.toolbox.generator.identity.model_dump()
    if report.failures:
        first = report.failures[0]
        raise EvaluationError(
            f"{len(report.failures)} documents could not be indexed "
            f"(first: {first.source}: {first.message})"
        )
    written = len(report.added) + len(report.updated)
    return {
        "documents": manifest.document_count,
        "chunks": manifest.chunk_count,
        "content_version": manifest.content_version,
        "embedding": manifest.embedding.model_dump(),
        "chunking": manifest.chunking.model_dump(),
        "generator": generator,
        "ingest_seconds": round(seconds, 3),
        "documents_embedded": written,
        "reused_existing_index": written == 0,
        "documents_per_second": round(written / seconds, 2) if written and seconds > 0 else None,
        "index_bytes": resources.directory_bytes(index_dir),
        "rss_before_bytes": before,
        "rss_after_bytes": after,
    }


def _system_config(
    config: BenchmarkConfig, system: SystemSpec, base: PipelineConfig
) -> PipelineConfig:
    overrides: dict[str, Any] = {key: dict(value) for key, value in system.overrides.items()}
    if config.mode == "retrieval":
        # Strategies return ``top_k`` chunks; make that deep enough for the
        # largest k after collapsing chunks to documents.
        retrieval = overrides.setdefault("retrieval", {})
        retrieval.setdefault("top_k", config.retrieval_depth)
        retrieval.setdefault("candidate_k", max(config.retrieval_depth, base.retrieval.candidate_k))
    return base.with_overrides(**overrides)


def _run_system(
    config: BenchmarkConfig,
    system: SystemSpec,
    base: PipelineConfig,
    dataset: EvalDataset,
    output: Path,
    progress: Progress,
) -> dict[str, Any]:
    path = output / "records" / f"{system.name}.jsonl"
    done = {
        record["query_id"]
        for record in read_records(path)
        if record.get("error") not in _RETRY_ERRORS
    }
    pending = [query for query in dataset.queries if query.query_id not in done]
    progress(f"{system.name}: {len(pending)} queries to run ({len(done)} already recorded)")
    started = time.perf_counter()
    load_started = time.perf_counter()
    with RAGPipeline.open(_system_config(config, system, base)) as pipeline:
        load_seconds = time.perf_counter() - load_started
        warm_started = time.perf_counter()
        if config.mode == "retrieval":
            for query in dataset.queries[: config.warmup_queries]:
                _retrieval_record(pipeline, system, query, config.retrieval_depth, 0)
            pipeline.clear_caches()
        warmup_seconds = time.perf_counter() - warm_started
        repeats = (
            config.latency_repeats if system.latency_repeats is None else system.latency_repeats
        )
        errors = 0
        for query in pending:
            try:
                if config.mode == "retrieval":
                    record = _retrieval_record(
                        pipeline, system, query, config.retrieval_depth, repeats
                    )
                else:
                    record = _answer_record(pipeline, system, query)
            except RAGForgeError as exc:
                record = {
                    **_base_record(system, query),
                    "error": type(exc).__name__,
                    "message": str(exc),
                }
            errors += 1 if "error" in record else 0
            _append(path, record)
        generator = pipeline.toolbox.generator.identity.model_dump()
    return {
        "description": system.description,
        "target": system.retriever or system.strategy,
        "params": system.params,
        "overrides": system.overrides,
        "generator": generator,
        "queries_run": len(pending),
        "errors_in_this_pass": errors,
        "index_load_seconds": round(load_seconds, 3),
        "warmup_seconds": round(warmup_seconds, 3),
        "wall_seconds": round(time.perf_counter() - started, 3),
        "rss_bytes": resources.rss_bytes(),
    }


def safe_name(text: str) -> str:
    """File-system safe slug for chart and file names."""
    return re.sub(r"[^a-z0-9._-]+", "-", text.lower()).strip("-") or "item"
