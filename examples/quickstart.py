"""Index the bundled demo documents and ask a few questions, fully offline.

    python examples/quickstart.py

Uses the deterministic demo components (hashing embedder, extractive
generator), so it needs no model, no network and no API key. The index is
written to a temporary directory and removed afterwards.
"""

from __future__ import annotations

import tempfile
from importlib import resources
from pathlib import Path

from ragforge import AnswerStatus, PipelineConfig, RAGPipeline

QUESTIONS = [
    ("hybrid", "How often is a full backup of the Ledger database taken?"),
    ("multi-hop", "Who leads the team that maintains the Ledger database?"),
    ("corrective", "Which cloud provider hosts the Helios platform?"),
]


def main() -> None:
    documents = Path(str(resources.files("ragforge.resources").joinpath("demo", "documents")))
    with tempfile.TemporaryDirectory() as workdir:
        config = PipelineConfig.from_dict(
            {
                "index": {"path": str(Path(workdir) / "index")},
                "chunking": {"strategy": "markdown", "chunk_tokens": 120, "overlap_tokens": 20},
                "graph": {"enabled": True},
            }
        )
        with RAGPipeline.from_config(config) as pipeline:
            report = pipeline.ingest([documents])
            print(f"indexed {len(report.added)} documents, {report.chunks_written} chunks\n")

            for strategy, question in QUESTIONS:
                result = pipeline.ask(question, strategy=strategy)
                print(f"[{strategy}] {question}")
                if result.status is AnswerStatus.ABSTAINED:
                    print(f"  abstained ({result.reason})")
                else:
                    print(f"  {result.answer}")
                for citation in result.citations:
                    span = f"{citation.span.start}-{citation.span.end}"
                    print(f"    {citation.label} -> {citation.source} chars {span}")
                usage = result.usage
                print(
                    f"  model calls: {usage.llm_calls}, retrievals: {usage.retrieval_calls}, "
                    f"{result.latency_ms:.1f} ms\n"
                )


if __name__ == "__main__":
    main()
