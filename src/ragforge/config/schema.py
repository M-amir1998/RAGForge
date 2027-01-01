"""Versioned pipeline configuration.

The schema is strict: unknown keys are rejected so a misspelt option fails
loudly instead of silently falling back to a default. ``schema_version`` lets
future releases migrate or refuse old files explicitly.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from ragforge.contracts.errors import ConfigError
from ragforge.contracts.models import MetadataValue
from ragforge.contracts.runtime import Budget

CONFIG_SCHEMA_VERSION = 1


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class QdrantConfig(_Section):
    """Qdrant connection. Exactly one of ``path`` (embedded local mode) or
    ``url`` (server) is used; with neither, an in-memory instance is created."""

    path: str | None = None
    url: str | None = None
    collection: str = "ragforge"
    api_key_env: str | None = None


class IndexConfig(_Section):
    path: str = ".ragforge/index"
    dense_backend: Literal["numpy", "qdrant"] = "numpy"
    qdrant: QdrantConfig = Field(default_factory=QdrantConfig)


class LimitsConfig(_Section):
    """Hard caps that protect a small machine from runaway inputs."""

    max_file_bytes: int = Field(default=5_000_000, gt=0)
    max_documents: int = Field(default=50_000, gt=0)
    max_chunks: int = Field(default=250_000, gt=0)
    max_query_chars: int = Field(default=2_000, gt=0)
    max_answer_chars: int = Field(default=8_000, gt=0)


class ChunkingConfig(_Section):
    strategy: Literal["fixed", "recursive", "markdown", "semantic"] = "recursive"
    chunk_tokens: int = Field(default=200, ge=8, le=4096)
    overlap_tokens: int = Field(default=30, ge=0)
    #: "regex" (built-in, dependency-free) or "hf:<tokenizer name>".
    tokenizer: str = "regex"
    #: Semantic chunking only: split where neighbouring sentence similarity
    #: falls below this cosine value.
    semantic_threshold: float = Field(default=0.35, ge=-1.0, le=1.0)

    @model_validator(mode="after")
    def _overlap_smaller_than_chunk(self) -> ChunkingConfig:
        if self.overlap_tokens >= self.chunk_tokens:
            raise ValueError("overlap_tokens must be smaller than chunk_tokens")
        return self


class EmbeddingConfig(_Section):
    #: "hashing" is a deterministic test/demo embedder, not a semantic model.
    provider: str = "hashing"
    model: str | None = None
    revision: str | None = None
    dimension: int = Field(default=384, ge=8, le=8192)
    batch_size: int = Field(default=32, ge=1, le=1024)
    threads: int = Field(default=4, ge=1, le=64)
    query_prefix: str = ""
    document_prefix: str = ""
    #: Number of query vectors kept in an in-memory LRU cache (0 disables it).
    query_cache_size: int = Field(default=1024, ge=0, le=1_000_000)


class BM25Config(_Section):
    k1: float = Field(default=1.2, ge=0.0, le=10.0)
    b: float = Field(default=0.75, ge=0.0, le=1.0)
    remove_stopwords: bool = True


class RetrievalConfig(_Section):
    top_k: int = Field(default=5, ge=1, le=1000)
    #: Candidates fetched from each first-stage retriever before fusion/reranking.
    candidate_k: int = Field(default=20, ge=1, le=5000)
    rrf_k: int = Field(default=60, ge=1)
    sparse_weight: float = Field(default=1.0, ge=0.0)
    dense_weight: float = Field(default=1.0, ge=0.0)
    bm25: BM25Config = Field(default_factory=BM25Config)


class RerankingConfig(_Section):
    provider: str = "none"
    model: str | None = None
    revision: str | None = None
    candidates: int = Field(default=20, ge=1, le=500)
    batch_size: int = Field(default=16, ge=1, le=256)
    mmr_lambda: float = Field(default=0.7, ge=0.0, le=1.0)


class ContextConfig(_Section):
    max_evidence_tokens: int = Field(default=1_200, ge=32)
    max_evidence_items: int = Field(default=6, ge=1, le=100)
    #: Keep only the sentences most related to the question (extractive).
    compress: bool = False
    #: Replace matched chunks by their enclosing section when it fits.
    parent_expansion: bool = False
    #: Drop a chunk whose tokens overlap a better-ranked chunk by this Jaccard ratio.
    redundancy_threshold: float = Field(default=0.9, gt=0.0, le=1.0)
    #: What to do with passages that look like instructions to the model:
    #: "drop" them, keep but "flag" them in the trace, or turn scanning "off".
    injection_filter: Literal["drop", "flag", "off"] = "drop"


class GenerationConfig(_Section):
    #: "extractive" is a deterministic offline demo generator, not an LLM.
    provider: str = "extractive"
    model: str | None = None
    base_url: str | None = None
    api_key_env: str | None = None
    context_window: int = Field(default=4_096, ge=256)
    max_output_tokens: int = Field(default=256, ge=1, le=8_192)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    seed: int | None = 0
    timeout_seconds: float = Field(default=120.0, gt=0)
    max_retries: int = Field(default=2, ge=0, le=10)
    #: Replay provider: JSONL file with recorded responses.
    replay_path: str | None = None
    #: Transformers provider: CPU threads.
    threads: int = Field(default=4, ge=1, le=64)
    #: Hosted providers: price per million tokens, for cost estimates only.
    input_price_per_mtok: float | None = Field(default=None, ge=0)
    output_price_per_mtok: float | None = Field(default=None, ge=0)


class GraphConfig(_Section):
    """Evidence graph. Off by default: building it costs ingestion time and
    memory, and only the ``graph`` strategy and the agentic graph tool use it."""

    enabled: bool = False
    #: Only the deterministic rule-based extractor is bundled.
    extractor: Literal["rule"] = "rule"
    max_hops: int = Field(default=1, ge=0, le=4)
    max_neighbors_per_node: int = Field(default=8, ge=1, le=200)
    max_expanded_chunks: int = Field(default=12, ge=1, le=500)
    max_entities_per_chunk: int = Field(default=24, ge=1, le=500)
    max_nodes: int = Field(default=200_000, ge=1)


class StrategyConfig(_Section):
    name: str = "hybrid"
    params: dict[str, MetadataValue] = Field(default_factory=dict)


class PrivacyConfig(_Section):
    #: When true, traces may contain queries, prompts and document text.
    record_content: bool = False


class PipelineConfig(_Section):
    """Everything needed to build a :class:`ragforge.RAGPipeline`."""

    schema_version: int = CONFIG_SCHEMA_VERSION
    index: IndexConfig = Field(default_factory=IndexConfig)
    limits: LimitsConfig = Field(default_factory=LimitsConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    reranking: RerankingConfig = Field(default_factory=RerankingConfig)
    context: ContextConfig = Field(default_factory=ContextConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    graph: GraphConfig = Field(default_factory=GraphConfig)
    strategy: StrategyConfig = Field(default_factory=StrategyConfig)
    budget: Budget = Field(default_factory=Budget)
    privacy: PrivacyConfig = Field(default_factory=PrivacyConfig)

    @model_validator(mode="after")
    def _supported_schema(self) -> PipelineConfig:
        if self.schema_version != CONFIG_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported schema_version {self.schema_version}; "
                f"this release reads version {CONFIG_SCHEMA_VERSION}"
            )
        return self

    # ------------------------------------------------------------------ loading

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PipelineConfig:
        try:
            return cls.model_validate(data)
        except ValidationError as exc:
            raise ConfigError(_format_validation_error(exc)) from exc

    @classmethod
    def from_file(cls, path: str | Path) -> PipelineConfig:
        """Load a YAML config. A relative ``index.path`` (and replay/Qdrant
        paths) is resolved against the directory containing the file, so a
        config works no matter which directory the command is run from."""
        config_path = Path(path)
        try:
            raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise ConfigError(f"cannot read config file {config_path}: {exc}") from exc
        except yaml.YAMLError as exc:
            raise ConfigError(f"invalid YAML in {config_path}: {exc}") from exc
        if raw is None:
            raw = {}
        if not isinstance(raw, dict):
            raise ConfigError(f"{config_path}: top level must be a mapping")
        config = cls.from_dict(raw)
        return config.resolved_against(config_path.resolve().parent)

    def resolved_against(self, base: Path) -> PipelineConfig:
        """Return a copy whose relative filesystem paths are anchored at ``base``."""

        def anchor(value: str | None) -> str | None:
            if value is None:
                return None
            candidate = Path(value)
            if candidate.is_absolute():
                return str(candidate)
            # Collapse ".." segments so the same directory always has one spelling.
            return os.path.normpath(base / candidate)

        qdrant = self.index.qdrant.model_copy(update={"path": anchor(self.index.qdrant.path)})
        index = self.index.model_copy(update={"path": anchor(self.index.path), "qdrant": qdrant})
        generation = self.generation.model_copy(
            update={"replay_path": anchor(self.generation.replay_path)}
        )
        return self.model_copy(update={"index": index, "generation": generation})

    def with_overrides(self, **sections: Any) -> PipelineConfig:
        """Return a validated copy with whole sections or fields replaced."""
        data = self.model_dump()
        for key, value in sections.items():
            if isinstance(value, BaseModel):
                data[key] = value.model_dump()
            elif isinstance(value, dict) and isinstance(data.get(key), dict):
                data[key] = {**data[key], **value}
            else:
                data[key] = value
        return self.from_dict(data)

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False)


def _format_validation_error(exc: ValidationError) -> str:
    lines = ["invalid configuration:"]
    for error in exc.errors():
        location = ".".join(str(part) for part in error["loc"]) or "<root>"
        lines.append(f"  {location}: {error['msg']}")
    return "\n".join(lines)
