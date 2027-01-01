"""Multi-hop RAG: decompose, retrieve hop by hop with bridging, then synthesize.

Related work: Self-Ask (Press et al., 2022) and IRCoT (Trivedi et al., 2023)
interleave retrieval with intermediate reasoning steps. This implementation
uses an explicit, bounded plan of sub-questions instead of free-form
chain-of-thought.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ragforge.contracts.models import AnswerResult, RetrievalResult, RetrievedChunk
from ragforge.contracts.protocols import QueryTransformer
from ragforge.contracts.runtime import RunContext
from ragforge.graph.extraction import RuleEntityExtractor
from ragforge.grounding.citations import strip_markers
from ragforge.orchestration.toolbox import Toolbox
from ragforge.retrieval.rerank import unique_hits
from ragforge.retrieval.transform import LLMDecomposer, RuleDecomposer
from ragforge.strategies.common import NO_EVIDENCE, abstain, as_result, finish_draft, generate_draft
from ragforge.text.tokenize import fold

_REFERENCE = re.compile(r"#(\d+)")
_MAX_BRIDGE_CHARS = 200


class MultiHopParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    decompose: Literal["rule", "llm"] = "rule"
    #: Upper bound on sub-questions (and therefore on retrieval rounds).
    max_hops: int = Field(default=3, ge=1, le=5)
    #: How the answer of one hop feeds the next:
    #: "answer"   - generate a short intermediate answer from the hop's evidence;
    #: "entities" - no model call: carry over names found in the hop's top passage.
    bridge: Literal["answer", "entities"] = "answer"
    per_hop_k: int = Field(default=3, ge=1, le=20)
    #: Set to false for the ablation: a single retrieval with the original question.
    iterate: bool = True


@dataclass(frozen=True)
class Hop:
    number: int
    sub_question: str
    query: str
    hits: tuple[RetrievedChunk, ...]
    bridge: str


class MultiHopStrategy:
    """Control flow::

        decompose question into sub-questions q1..qn (n <= max_hops);
        for each qi:
            replace "#k" in qi with the bridge text of hop k
            retrieve(hybrid, per_hop_k)
            derive the bridge text for later hops
        evidence = hop results interleaved (hop 1 best, hop 2 best, ...)
        answer the original question from that evidence

    Interleaving guarantees that every hop contributes evidence before any
    hop contributes a second passage, so the final context covers all hops.
    """

    name = "multi-hop"
    description = (
        "Decomposes the question into linked sub-questions, retrieves for each with "
        "bridging from earlier hops, and synthesizes from evidence covering all hops."
    )

    def __init__(self, params: MultiHopParams | None = None) -> None:
        self.params = params or MultiHopParams()
        steps = []
        if self.params.iterate:
            if self.params.decompose == "llm":
                steps.append("decompose")
            if self.params.bridge == "answer":
                steps.append("answer (per intermediate hop)")
        steps.append("answer")
        self.llm_steps: tuple[str, ...] = tuple(steps)
        self._extractor = RuleEntityExtractor(max_entities=8)

    def _decomposer(self, toolbox: Toolbox) -> QueryTransformer:
        if self.params.decompose == "llm":
            return LLMDecomposer(toolbox.complete, self.params.max_hops)
        return RuleDecomposer(self.params.max_hops)

    def _hops(self, question: str, toolbox: Toolbox, ctx: RunContext) -> list[Hop]:
        if not self.params.iterate:
            hits = toolbox.search(question, ctx, retriever="hybrid").hits
            ctx.event("hop", "single-retrieval", reason="iteration disabled")
            return [Hop(1, question, question, hits, "")]
        parts = self._decomposer(toolbox).transform(question, ctx)[: self.params.max_hops]
        ctx.event("decide", "decomposition", hops=len(parts), decomposed=len(parts) > 1)
        if len(parts) == 1:
            hits = toolbox.search(question, ctx, retriever="hybrid").hits
            return [Hop(1, parts[0], question, hits, "")]
        hops: list[Hop] = []
        for number, sub_question in enumerate(parts, start=1):
            query = self._resolve(sub_question, hops)
            hits = toolbox.search(query, ctx, retriever="hybrid", k=self.params.per_hop_k).hits
            bridge = ""
            if number < len(parts):
                bridge = self._bridge(query, hits, toolbox, ctx)
            ctx.event(
                "hop",
                f"hop-{number}",
                chunk_ids=[hit.chunk.chunk_id for hit in hits],
                resolved=query != sub_question,
                bridged=bool(bridge),
                bridge_mode=self.params.bridge,
            )
            hops.append(Hop(number, sub_question, query, hits, bridge))
        return hops

    @staticmethod
    def _resolve(sub_question: str, hops: list[Hop]) -> str:
        """Substitute ``#k`` references with the bridge text of hop ``k``.

        A reference to a hop that produced no bridge is removed, so the query
        degrades to the plain sub-question instead of searching for "#1".
        """

        def replace(match: re.Match[str]) -> str:
            index = int(match.group(1)) - 1
            return hops[index].bridge if 0 <= index < len(hops) else ""

        return " ".join(_REFERENCE.sub(replace, sub_question).split())

    def _bridge(
        self, query: str, hits: tuple[RetrievedChunk, ...], toolbox: Toolbox, ctx: RunContext
    ) -> str:
        if not hits:
            return ""
        if self.params.bridge == "entities":
            known = fold(query)
            names = [
                entity.name
                for entity in self._extractor.extract(hits[0].chunk.text).entities
                if fold(entity.name) not in known
            ]
            return " ".join(names)[:_MAX_BRIDGE_CHARS]
        context = toolbox.assemble(query, hits, ctx)
        if not context.evidence:
            return ""
        draft = generate_draft(query, context.evidence, toolbox, ctx)
        if draft.parsed.abstained:
            return ""
        return strip_markers(draft.parsed.text)[:_MAX_BRIDGE_CHARS]

    @staticmethod
    def _interleave(hops: list[Hop]) -> list[RetrievedChunk]:
        merged: list[RetrievedChunk] = []
        depth = max((len(hop.hits) for hop in hops), default=0)
        for position in range(depth):
            merged.extend(hop.hits[position] for hop in hops if position < len(hop.hits))
        return unique_hits(merged)

    def retrieve(self, question: str, toolbox: Toolbox, ctx: RunContext) -> RetrievalResult:
        hits = self._interleave(self._hops(question, toolbox, ctx))
        return as_result(question, self.name, hits)

    def answer(self, question: str, toolbox: Toolbox, ctx: RunContext) -> AnswerResult:
        hops = self._hops(question, toolbox, ctx)
        context = toolbox.assemble(question, self._interleave(hops), ctx)
        if not context.evidence:
            return abstain(question, self.name, NO_EVIDENCE, toolbox, ctx)
        in_context = {item.chunk_id for item in context.evidence}
        ctx.event(
            "decide",
            "hop-coverage",
            hops=len(hops),
            hops_with_evidence=sum(
                1 for hop in hops if any(hit.chunk.chunk_id in in_context for hit in hop.hits)
            ),
        )
        draft = generate_draft(question, context.evidence, toolbox, ctx)
        return finish_draft(question, self.name, draft, toolbox, ctx)
