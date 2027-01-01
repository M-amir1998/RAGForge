"""RAGForge: build, evaluate and compare RAG pipelines on a CPU.

Importing this package has no side effects: no network access, no model
loading, no logging configuration. Heavy optional dependencies are imported
only when a component that needs them is actually used.
"""

import logging

from ragforge._version import __version__
from ragforge.config import PipelineConfig
from ragforge.contracts import (
    AnswerResult,
    AnswerStatus,
    Budget,
    CancellationToken,
    Chunk,
    Citation,
    Document,
    Evidence,
    IngestReport,
    RAGForgeError,
    RetrievalResult,
    RetrievedChunk,
)
from ragforge.orchestration import RAGPipeline, Toolbox

# Library convention: no output unless the application configures logging.
logging.getLogger("ragforge").addHandler(logging.NullHandler())

__all__ = [
    "AnswerResult",
    "AnswerStatus",
    "Budget",
    "CancellationToken",
    "Chunk",
    "Citation",
    "Document",
    "Evidence",
    "IngestReport",
    "PipelineConfig",
    "RAGForgeError",
    "RAGPipeline",
    "RetrievalResult",
    "RetrievedChunk",
    "Toolbox",
    "__version__",
]
