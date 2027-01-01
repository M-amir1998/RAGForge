"""Register a custom strategy and a custom generator, then use them by name.

    python examples/custom_strategy.py

The strategy tries BM25 first and falls back to dense retrieval when BM25
returns nothing. The generator is a stand-in for "your model client": it
answers with the first sentence of the best passage and a citation.
"""

from __future__ import annotations

import tempfile
from importlib import resources
from pathlib import Path

from ragforge import AnswerResult, PipelineConfig, RAGPipeline, RetrievalResult, Toolbox, registry
from ragforge.contracts import (
    GenerationRequest,
    GenerationResponse,
    GeneratorIdentity,
    RunContext,
)
from ragforge.strategies.common import NO_EVIDENCE, abstain, finish_draft, generate_draft
from ragforge.text import split_sentences


class FirstSentenceGenerator:
    """Toy generator: quotes the first sentence of the top passage."""

    def __init__(self) -> None:
        self.identity = GeneratorIdentity(provider="example", model="first-sentence", kind="test")
        self.context_window = 100_000

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        if not request.evidence:
            return GenerationResponse(text="INSUFFICIENT_EVIDENCE", model=self.identity.model)
        top = request.evidence[0]
        sentences = [s for s in split_sentences(top.text) if not s.startswith("#")]
        return GenerationResponse(text=f"{sentences[0]} [{top.label}]", model=self.identity.model)

    def close(self) -> None:
        """Nothing to release."""


class TwoPassStrategy:
    """BM25 first; dense retrieval only if BM25 finds nothing."""

    name = "two-pass"
    description = "BM25, then dense retrieval if BM25 returns no passage."
    llm_steps: tuple[str, ...] = ("answer",)

    def retrieve(self, question: str, toolbox: Toolbox, ctx: RunContext) -> RetrievalResult:
        result = toolbox.search(question, ctx, retriever="bm25")
        if not result.hits:
            ctx.event("decide", "fallback", to="dense")
            result = toolbox.search(question, ctx, retriever="dense")
        return result

    def answer(self, question: str, toolbox: Toolbox, ctx: RunContext) -> AnswerResult:
        result = self.retrieve(question, toolbox, ctx)
        context = toolbox.assemble(question, result.hits, ctx)
        if not context.evidence:
            return abstain(question, self.name, NO_EVIDENCE, toolbox, ctx)
        draft = generate_draft(question, context.evidence, toolbox, ctx)
        return finish_draft(question, self.name, draft, toolbox, ctx)


def main() -> None:
    registry.strategies.register("two-pass", lambda params: TwoPassStrategy(), replace=True)
    registry.generators.register(
        "first-sentence", lambda config: FirstSentenceGenerator(), replace=True
    )

    documents = Path(str(resources.files("ragforge.resources").joinpath("demo", "documents")))
    with tempfile.TemporaryDirectory() as workdir:
        config = PipelineConfig.from_dict(
            {
                "index": {"path": str(Path(workdir) / "index")},
                "chunking": {"strategy": "markdown", "chunk_tokens": 120, "overlap_tokens": 20},
                "generation": {"provider": "first-sentence"},
                "strategy": {"name": "two-pass"},
            }
        )
        with RAGPipeline.from_config(config) as pipeline:
            pipeline.ingest([documents])
            for question in ("What does LEDGER-409 mean?", "zzzz qqqq"):
                result = pipeline.ask(question)
                steps = [f"{event.kind}:{event.name}" for event in result.trace]
                print(f"{question!r}\n  {result.status.value}: {result.answer}\n  steps: {steps}\n")


if __name__ == "__main__":
    main()
