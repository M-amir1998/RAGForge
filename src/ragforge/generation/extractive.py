"""Deterministic offline demo generator. NOT a language model.

It answers by copying sentences from the evidence: it greedily picks the
sentences that cover the most not-yet-covered question terms (at most
``max_sentences``) and cites the passage each came from. The headings above a
passage count as context for its sentences. If the chosen sentences cover
less than ``min_coverage`` of the question terms it abstains.

The default ``min_coverage`` of 0.75 was chosen on the bundled demo questions:
lower values answer most of the unanswerable questions. Even so it still
answers some questions it should not, which the fixture benchmark reports.

Purpose: let the zero-network demo, the tests and CI exercise the complete
pipeline (prompting, citation parsing, validation, abstention) with
reproducible output. It cannot paraphrase, reason or combine facts, so answer
quality measured with it says nothing about a real LLM.
"""

from __future__ import annotations

from ragforge.contracts.errors import ProviderError
from ragforge.contracts.generation import (
    GenerationPurpose,
    GenerationRequest,
    GenerationResponse,
    GeneratorIdentity,
)
from ragforge.generation.prompts import ABSTAIN_TOKEN
from ragforge.text.normalize import collapse_whitespace, split_sentences
from ragforge.text.tokenize import lexical_terms

_SUPPORTED = frozenset(
    {GenerationPurpose.ANSWER, GenerationPurpose.REVISE, GenerationPurpose.DIRECT_ANSWER}
)


class ExtractiveGenerator:
    def __init__(self, *, min_coverage: float = 0.75, max_sentences: int = 3) -> None:
        self.min_coverage = min_coverage
        self.max_sentences = max_sentences
        self.context_window = 1_000_000
        self.identity = GeneratorIdentity(
            provider="ragforge", model="extractive-demo", revision="v1", kind="test"
        )

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        if request.purpose not in _SUPPORTED:
            raise ProviderError(
                f"the extractive demo generator cannot perform '{request.purpose.value}' "
                "requests; use the rule-based variant of that component or configure a real "
                "generation provider"
            )
        if request.purpose is GenerationPurpose.DIRECT_ANSWER:
            text = ABSTAIN_TOKEN  # it has no knowledge beyond the evidence it is given
        else:
            text = self._extract(request)
        return GenerationResponse(text=text, model=self.identity.model, finish_reason="stop")

    def _extract(self, request: GenerationRequest) -> str:
        wanted = set(lexical_terms(request.question))
        if not wanted or not request.evidence:
            return ABSTAIN_TOKEN
        candidates: list[tuple[str, str, set[str]]] = []
        for item in request.evidence:
            heading_terms = set(lexical_terms(" ".join(item.span.heading_path)))
            for sentence in split_sentences(item.text):
                if sentence.lstrip().startswith("#"):
                    continue  # a Markdown heading is a label, not a statement
                own = wanted & set(lexical_terms(sentence))
                # Headings add context, but a sentence must match on its own too.
                terms = own | (wanted & heading_terms) if own else own
                if terms:
                    candidates.append((item.label, collapse_whitespace(sentence), terms))
        covered: set[str] = set()
        chosen: list[tuple[str, str]] = []
        while candidates and len(chosen) < self.max_sentences:
            # max() returns the first maximal element, so evidence rank breaks ties.
            label, sentence, terms = max(candidates, key=lambda item: len(item[2] - covered))
            if not terms - covered:
                break
            covered |= terms
            chosen.append((label, sentence))
            candidates = [c for c in candidates if c[1] != sentence]
        if len(covered) / len(wanted) < self.min_coverage - 1e-9:
            return ABSTAIN_TOKEN
        return " ".join(f"{sentence} [{label}]" for label, sentence in chosen)

    def close(self) -> None:
        """Nothing to release."""
