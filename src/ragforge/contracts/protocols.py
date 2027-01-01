"""Component interfaces.

These are structural protocols: any object with the right methods works, no
inheritance required. Each docstring states the invariants an implementation
must keep, because the contract tests in ``tests/contract`` check them for
every bundled implementation.

Thread safety: unless a protocol says otherwise, ``search``/``retrieve``/
``embed``/``generate`` may be called concurrently from several threads, while
mutations (``upsert``/``delete``) must not run concurrently with anything.
:class:`ragforge.RAGPipeline` enforces that with a readers-writer discipline.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from ragforge.contracts.generation import (
    GenerationRequest,
    GenerationResponse,
    GeneratorIdentity,
)
from ragforge.contracts.models import (
    AnswerResult,
    Chunk,
    ChunkingIdentity,
    Citation,
    Document,
    EmbeddingIdentity,
    Evidence,
    GraphExpansion,
    MetadataValue,
    RetrievalResult,
    RetrievedChunk,
)
from ragforge.contracts.runtime import RunContext

if TYPE_CHECKING:
    from ragforge.orchestration.toolbox import Toolbox

Vector = NDArray[np.float32]
Matrix = NDArray[np.float32]
#: Equality filters on chunk payload fields (metadata keys plus ``document_id``
#: and ``source``). All conditions must hold.
Filters = Mapping[str, MetadataValue]
#: ``(chunk_id, score)`` pairs, best first, ties broken by ascending chunk id.
ScoredIds = list[tuple[str, float]]


@runtime_checkable
class Tokenizer(Protocol):
    """Splits text into tokens with exact character offsets."""

    name: str

    def spans(self, text: str) -> list[tuple[int, int]]:
        """Half-open ``(start, end)`` offsets of every token, in order, non-overlapping."""
        ...

    def count(self, text: str) -> int: ...


@runtime_checkable
class DocumentLoader(Protocol):
    """Turns one file into a normalized :class:`Document`.

    Must raise :class:`~ragforge.contracts.errors.IngestionError` (or a
    subclass) for unreadable input instead of returning partial text.
    """

    suffixes: tuple[str, ...]

    def load(self, path: Path, *, source: str, max_bytes: int) -> Document: ...


@runtime_checkable
class Chunker(Protocol):
    """Splits a document into chunks.

    Invariants: deterministic; ``document.text[c.span.start:c.span.end] ==
    c.text`` for every chunk; chunks are ordered by ``span.start``; ordinals
    are consecutive from zero; an empty document yields no chunks.
    """

    @property
    def identity(self) -> ChunkingIdentity: ...

    def chunk(self, document: Document) -> list[Chunk]: ...


@runtime_checkable
class Embedder(Protocol):
    """Maps text to fixed-size float32 vectors.

    Invariants: output shape is ``(len(texts), identity.dimension)``; values
    are finite; rows are L2-normalized when ``identity.normalized`` is true.
    """

    @property
    def identity(self) -> EmbeddingIdentity: ...

    def embed_documents(self, texts: Sequence[str]) -> Matrix: ...

    def embed_query(self, text: str) -> Vector: ...

    def close(self) -> None: ...


@runtime_checkable
class SparseIndex(Protocol):
    """Lexical index over chunk text."""

    def upsert(self, chunks: Sequence[Chunk]) -> None:
        """Insert chunks, replacing any existing chunk with the same id."""
        ...

    def delete(self, chunk_ids: Iterable[str]) -> None:
        """Remove chunks; unknown ids are ignored."""
        ...

    def search(self, query: str, k: int, filters: Filters | None = None) -> ScoredIds:
        """Top-``k`` chunks with a positive score. May return fewer than ``k``."""
        ...

    def count(self) -> int: ...


@runtime_checkable
class DenseIndex(Protocol):
    """Vector index using cosine similarity on normalized vectors."""

    @property
    def dimension(self) -> int: ...

    def upsert(self, chunks: Sequence[Chunk], vectors: Matrix) -> None:
        """Insert or replace vectors. Raises ``DimensionMismatchError`` or
        ``EmbeddingError`` (non-finite values) without modifying the index."""
        ...

    def delete(self, chunk_ids: Iterable[str]) -> None: ...

    def search(self, vector: Vector, k: int, filters: Filters | None = None) -> ScoredIds: ...

    def count(self) -> int: ...

    def close(self) -> None: ...


@runtime_checkable
class Retriever(Protocol):
    """Returns ranked chunks for a query. ``k`` must be positive."""

    name: str

    def retrieve(self, query: str, k: int, filters: Filters | None = None) -> RetrievalResult: ...


@runtime_checkable
class Reranker(Protocol):
    """Reorders candidate hits. Must return a subset of its input (no new
    chunks, no duplicates), at most ``top_n`` long, with ranks renumbered from 1."""

    name: str

    def rerank(
        self, query: str, hits: Sequence[RetrievedChunk], top_n: int
    ) -> list[RetrievedChunk]: ...


@runtime_checkable
class QueryTransformer(Protocol):
    """Produces one or more search queries from the user question.

    ``uses_llm`` must be true exactly when ``transform`` calls a generator, so
    reports can separate rule-based behaviour from model behaviour.
    """

    name: str
    uses_llm: bool

    def transform(self, query: str, ctx: RunContext) -> list[str]: ...


@runtime_checkable
class Generator(Protocol):
    """Text generation provider.

    Must raise :class:`~ragforge.contracts.errors.ProviderError` subclasses on
    failure and must never retry internally beyond its configured policy.
    """

    @property
    def identity(self) -> GeneratorIdentity: ...

    @property
    def context_window(self) -> int: ...

    def generate(self, request: GenerationRequest) -> GenerationResponse: ...

    def close(self) -> None: ...


@runtime_checkable
class GraphStore(Protocol):
    """Evidence graph over chunks and the entities they mention.

    Traversal must be bounded by its arguments and deterministic. Every
    expansion result names the entities it was reached through, so a graph
    hop can always be explained and traced back to source chunks.
    """

    def add_chunks(self, chunks: Sequence[Chunk]) -> None: ...

    def remove_chunks(self, chunk_ids: Sequence[str]) -> None: ...

    def expand(
        self,
        seed_chunk_ids: Sequence[str],
        *,
        max_hops: int,
        max_neighbors: int,
        limit: int,
    ) -> list[GraphExpansion]:
        """Chunks reachable from the seeds, best first, seeds excluded."""
        ...

    def chunks_for_query(self, query: str, limit: int) -> list[GraphExpansion]:
        """Chunks mentioning entities that are named in the query."""
        ...

    def stats(self) -> dict[str, int]: ...


@runtime_checkable
class Strategy(Protocol):
    """A RAG control flow built from the shared toolbox.

    ``retrieve`` runs only the evidence-gathering part (for retrieval-only
    evaluation); ``answer`` runs the full flow. Both must terminate within the
    budgets of ``ctx`` and record their decisions as trace events.
    """

    name: str
    description: str
    llm_steps: tuple[str, ...]

    def retrieve(self, question: str, toolbox: Toolbox, ctx: RunContext) -> RetrievalResult: ...

    def answer(self, question: str, toolbox: Toolbox, ctx: RunContext) -> AnswerResult: ...


class CitationCheck(Protocol):
    ok: bool
    issues: tuple[str, ...]


@runtime_checkable
class CitationValidator(Protocol):
    """Deterministic integrity check of citations against the evidence shown to
    the model. Passing it says nothing about whether the evidence *supports*
    the answer."""

    def validate(
        self, citations: Sequence[Citation], evidence: Sequence[Evidence]
    ) -> CitationCheck: ...


@runtime_checkable
class ChunkLookup(Protocol):
    """Read access to stored chunks, used by retrievers and graph expansion."""

    def get_chunks(self, chunk_ids: Sequence[str]) -> list[Chunk]:
        """Chunks in the order requested; unknown ids are skipped."""
        ...

    def get_document_chunks(self, document_id: str) -> list[Chunk]: ...
