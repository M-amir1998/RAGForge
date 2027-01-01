"""Graph RAG: seed retrieval followed by bounded evidence-graph expansion."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from ragforge.contracts.errors import StrategyError
from ragforge.contracts.models import (
    AnswerResult,
    GraphExpansion,
    RetrievalResult,
    RetrievalScore,
    RetrievedChunk,
    ScoreKind,
)
from ragforge.contracts.runtime import RunContext
from ragforge.orchestration.toolbox import Toolbox
from ragforge.strategies.common import NO_EVIDENCE, abstain, as_result, finish_draft, generate_draft


class GraphParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    #: Set to false for the ablation: identical seeds, no graph expansion.
    expand: bool = True
    #: Also start from chunks mentioning entities named in the question.
    query_entities: bool = True
    #: How many of the ``top_k`` context slots graph-reached chunks may take.
    graph_slots: int = Field(default=2, ge=0, le=50)


class GraphStrategy:
    """Retrieve seed chunks with hybrid search, then follow the evidence graph.

    The best ``top_k - graph_slots`` seeds are the *anchors*: they always stay
    in the result. Expansion goes from the anchors through the entities they
    mention (and through relations between entities) to other chunks, which
    may be lower-ranked seeds or chunks the search did not return at all. The
    remaining ``graph_slots`` positions go to the best graph-reached chunks;
    if the graph reaches too few, the next seeds fill in. The effect of the
    graph is therefore explicit and bounded. Answers are generated from source
    chunks only; the graph is never quoted.
    """

    name = "graph"
    description = (
        "Hybrid seed retrieval, then bounded traversal of an entity/relation evidence "
        "graph to add connected source chunks."
    )
    llm_steps: tuple[str, ...] = ("answer",)

    def __init__(self, params: GraphParams | None = None) -> None:
        self.params = params or GraphParams()

    def retrieve(self, question: str, toolbox: Toolbox, ctx: RunContext) -> RetrievalResult:
        top_k = toolbox.config.retrieval.top_k
        seeds = list(toolbox.search(question, ctx, retriever="hybrid", k=top_k).hits)
        if not self.params.expand:
            ctx.event("graph", "expansion-disabled", seeds=[hit.chunk.chunk_id for hit in seeds])
            return as_result(question, self.name, seeds)
        if toolbox.graph is None:
            raise StrategyError(
                "the graph strategy needs the evidence graph; set graph.enabled: true "
                "in the configuration"
            )
        settings = toolbox.config.graph
        ctx.charge_tool()
        slots = min(self.params.graph_slots, max(top_k - 1, 0))
        anchors = seeds[: top_k - slots]
        anchor_ids = [hit.chunk.chunk_id for hit in anchors]
        expansions = toolbox.graph.expand(
            anchor_ids,
            max_hops=settings.max_hops,
            max_neighbors=settings.max_neighbors_per_node,
            limit=settings.max_expanded_chunks,
        )
        if self.params.query_entities:
            known = set(anchor_ids) | {item.chunk_id for item in expansions}
            linked = toolbox.graph.chunks_for_query(question, settings.max_expanded_chunks)
            expansions = sorted(
                [*expansions, *(item for item in linked if item.chunk_id not in known)],
                key=lambda item: (item.hops, -item.score, item.chunk_id),
            )[: settings.max_expanded_chunks]
        ctx.event(
            "graph",
            "expand",
            seeds=[hit.chunk.chunk_id for hit in seeds],
            anchors=anchor_ids,
            max_hops=settings.max_hops,
            reached=[
                {
                    "chunk_id": item.chunk_id,
                    "hops": item.hops,
                    "score": round(item.score, 4),
                    "via": list(item.via),
                }
                for item in expansions
            ],
        )
        graph_hits = self._as_hits(expansions[:slots], toolbox)
        taken = set(anchor_ids) | {hit.chunk.chunk_id for hit in graph_hits}
        fill = [hit for hit in seeds[len(anchors) :] if hit.chunk.chunk_id not in taken]
        merged = [*anchors, *graph_hits, *fill][:top_k]
        return as_result(question, self.name, merged)

    @staticmethod
    def _as_hits(expansions: list[GraphExpansion], toolbox: Toolbox) -> list[RetrievedChunk]:
        chunks = {
            chunk.chunk_id: chunk
            for chunk in toolbox.index.get_chunks([item.chunk_id for item in expansions])
        }
        return [
            RetrievedChunk(
                chunk=chunks[item.chunk_id],
                score=RetrievalScore(value=item.score, kind=ScoreKind.GRAPH),
                rank=rank,
                retriever="graph",
            )
            for rank, item in enumerate(expansions, start=1)
            if item.chunk_id in chunks
        ]

    def answer(self, question: str, toolbox: Toolbox, ctx: RunContext) -> AnswerResult:
        result = self.retrieve(question, toolbox, ctx)
        context = toolbox.assemble(question, result.hits, ctx)
        if not context.evidence:
            return abstain(question, self.name, NO_EVIDENCE, toolbox, ctx)
        draft = generate_draft(question, context.evidence, toolbox, ctx)
        return finish_draft(question, self.name, draft, toolbox, ctx)
