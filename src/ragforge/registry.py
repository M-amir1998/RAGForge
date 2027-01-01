"""Trusted plugin registries.

Configuration files refer to components by *name* ("hashing", "ollama",
"hybrid"...). A name is looked up in these registries; it is never imported
as a module path, so a config file or an HTTP request cannot make RAGForge
load arbitrary code. To add your own component, register a factory from your
application code before building the pipeline::

    from ragforge import registry
    registry.strategies.register("my-strategy", lambda params: MyStrategy(**params))
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Generic, TypeVar

from ragforge.config.schema import EmbeddingConfig, GenerationConfig, RerankingConfig
from ragforge.contracts.errors import ConfigError
from ragforge.contracts.models import MetadataValue
from ragforge.contracts.protocols import Embedder, Generator, Reranker, Strategy

F = TypeVar("F")

EmbedderFactory = Callable[[EmbeddingConfig], Embedder]
GeneratorFactory = Callable[[GenerationConfig], Generator]
RerankerFactory = Callable[[RerankingConfig, EmbeddingConfig], Reranker | None]
StrategyFactory = Callable[[Mapping[str, MetadataValue]], Strategy]


class Registry(Generic[F]):
    """Name -> factory mapping with helpful errors."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._factories: dict[str, F] = {}

    def register(self, name: str, factory: F, *, replace: bool = False) -> None:
        if not name or name != name.strip():
            raise ValueError(f"invalid {self.kind} name {name!r}")
        if name in self._factories and not replace:
            raise ValueError(f"{self.kind} {name!r} is already registered (pass replace=True)")
        self._factories[name] = factory

    def unregister(self, name: str) -> None:
        self._factories.pop(name, None)

    def get(self, name: str) -> F:
        try:
            return self._factories[name]
        except KeyError:
            known = ", ".join(self.names())
            raise ConfigError(f"unknown {self.kind} {name!r}; available: {known}") from None

    def names(self) -> list[str]:
        return sorted(self._factories)

    def __contains__(self, name: object) -> bool:
        return name in self._factories


embedders: Registry[EmbedderFactory] = Registry("embedding provider")
generators: Registry[GeneratorFactory] = Registry("generation provider")
rerankers: Registry[RerankerFactory] = Registry("reranking provider")
strategies: Registry[StrategyFactory] = Registry("strategy")


# --------------------------------------------------------------------------- built-ins


def _require(value: str | None, field: str, provider: str) -> str:
    if not value:
        raise ConfigError(f"{field} is required when the provider is {provider!r}")
    return value


def _hashing(config: EmbeddingConfig) -> Embedder:
    from ragforge.embedding.hashing import HashingEmbedder

    return HashingEmbedder(config.dimension)


def _sentence_transformers(config: EmbeddingConfig) -> Embedder:
    from ragforge.embedding.sentence_transformers import SentenceTransformerEmbedder

    return SentenceTransformerEmbedder(
        _require(config.model, "embedding.model", "sentence-transformers"),
        revision=config.revision,
        batch_size=config.batch_size,
        threads=config.threads,
        query_prefix=config.query_prefix,
        document_prefix=config.document_prefix,
    )


def _extractive(config: GenerationConfig) -> Generator:
    from ragforge.generation.extractive import ExtractiveGenerator

    return ExtractiveGenerator()


def _ollama(config: GenerationConfig) -> Generator:
    from ragforge.generation.ollama import DEFAULT_OLLAMA_URL, OllamaGenerator

    base_url = config.base_url or os.environ.get("RAGFORGE_OLLAMA_URL") or DEFAULT_OLLAMA_URL
    return OllamaGenerator(
        _require(config.model, "generation.model", "ollama"),
        base_url=base_url,
        context_window=config.context_window,
        timeout=config.timeout_seconds,
        max_retries=config.max_retries,
    )


def _openai_compatible(config: GenerationConfig) -> Generator:
    from ragforge.generation.openai_compat import OpenAICompatibleGenerator

    return OpenAICompatibleGenerator(
        _require(config.model, "generation.model", "openai-compatible"),
        base_url=_require(config.base_url, "generation.base_url", "openai-compatible"),
        api_key_env=config.api_key_env,
        context_window=config.context_window,
        timeout=config.timeout_seconds,
        max_retries=config.max_retries,
    )


def _transformers(config: GenerationConfig) -> Generator:
    from ragforge.generation.transformers_local import TransformersGenerator

    return TransformersGenerator(
        _require(config.model, "generation.model", "transformers"),
        context_window=config.context_window,
        threads=config.threads,
    )


def _replay(config: GenerationConfig) -> Generator:
    from ragforge.generation.replay import ReplayGenerator

    return ReplayGenerator(
        Path(_require(config.replay_path, "generation.replay_path", "replay")),
        model=_require(config.model, "generation.model", "replay"),
        context_window=config.context_window,
    )


def _no_reranker(config: RerankingConfig, embedding: EmbeddingConfig) -> Reranker | None:
    return None


def _lexical_reranker(config: RerankingConfig, embedding: EmbeddingConfig) -> Reranker | None:
    from ragforge.retrieval.rerank import LexicalReranker

    return LexicalReranker()


def _mmr_reranker(config: RerankingConfig, embedding: EmbeddingConfig) -> Reranker | None:
    from ragforge.retrieval.rerank import MMRReranker

    return MMRReranker(config.mmr_lambda)


def _cross_encoder(config: RerankingConfig, embedding: EmbeddingConfig) -> Reranker | None:
    from ragforge.retrieval.rerank import CrossEncoderReranker

    return CrossEncoderReranker(
        _require(config.model, "reranking.model", "cross-encoder"),
        revision=config.revision,
        max_candidates=config.candidates,
        batch_size=config.batch_size,
        threads=embedding.threads,
    )


embedders.register("hashing", _hashing)
embedders.register("sentence-transformers", _sentence_transformers)
generators.register("extractive", _extractive)
generators.register("ollama", _ollama)
generators.register("openai-compatible", _openai_compatible)
generators.register("transformers", _transformers)
generators.register("replay", _replay)
rerankers.register("none", _no_reranker)
rerankers.register("lexical", _lexical_reranker)
rerankers.register("mmr", _mmr_reranker)
rerankers.register("cross-encoder", _cross_encoder)
