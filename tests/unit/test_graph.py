from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from ragforge import PipelineConfig, RAGPipeline
from ragforge.contracts.errors import LimitExceededError, StrategyError
from ragforge.contracts.protocols import GraphStore
from ragforge.graph import EvidenceGraph, RuleEntityExtractor, entity_key
from tests.helpers import make_chunk

# --------------------------------------------------------------------------- extraction


def names(text: str) -> list[str]:
    return [entity.name for entity in RuleEntityExtractor().extract(text).entities]


def test_extracts_names_acronyms_codes_and_identifiers() -> None:
    text = (
        "The Gateway service is maintained by Team Orion. Mara Lindqvist leads it. "
        "Errors such as LEDGER-409 use HTTP and the `gateway.max_retries` setting; "
        "page #orion-oncall."
    )
    assert names(text) == [
        "Gateway",
        "Team Orion",
        "Mara Lindqvist",
        "LEDGER-409",
        "HTTP",
        "gateway.max_retries",
        "#orion-oncall",
    ]
    kinds = {e.name: e.kind for e in RuleEntityExtractor().extract(text).entities}
    assert kinds["gateway.max_retries"] == "identifier"
    assert kinds["Team Orion"] == "name"


def test_ordinary_sentence_openers_and_headings_are_not_entities() -> None:
    text = "## Backups\n\nRequests are retried. Every job holds a lease.\n\n- Notes are kept."
    assert names(text) == []
    # ...but a word that is also capitalized mid-sentence is kept.
    assert names("Ledger is the store. Jobs write to Ledger nightly.") == ["Ledger"]
    assert names("HTTP is a protocol.") == ["HTTP"]  # acronyms count anywhere


def test_names_never_span_lines_and_connectives_are_allowed() -> None:
    assert names("## Ownership\n\nThe Ledger is run by Team Lyra.") == ["Ledger", "Team Lyra"]
    assert names("She studied at the University of Oxford in May.") == [
        "University of Oxford",
        "May",
    ]


def test_entity_keys_merge_case_accents_and_possessives_but_not_kinds() -> None:
    assert entity_key("Team  Orion", "name") == entity_key("team orion's", "name")
    assert entity_key("Señal", "name") == entity_key("senal", "name")
    assert entity_key("apple", "identifier") != entity_key("Apple", "name")


def test_relations_link_neighbouring_mentions_with_their_connecting_text() -> None:
    extraction = RuleEntityExtractor().extract(
        "The Ledger database is maintained by Team Lyra. Team Lyra and Team Vega met."
    )
    triples = [(r.subject, r.predicate, r.object) for r in extraction.relations]
    assert triples == [("name:ledger", "database is maintained by", "name:team lyra")]
    # "and" alone carries no content word, so no relation is invented.


def test_extraction_is_bounded() -> None:
    text = " ".join(f"Alpha{i} met Beta{i}." for i in range(40))
    extraction = RuleEntityExtractor(max_entities=5).extract(text)
    assert len(extraction.entities) == 5
    known = {entity.key for entity in extraction.entities}
    assert all(r.subject in known and r.object in known for r in extraction.relations)


# --------------------------------------------------------------------------- graph


def sample_graph() -> EvidenceGraph:
    graph = EvidenceGraph()
    graph.add_chunks(
        [
            make_chunk("ledger", "The Ledger database is maintained by Team Lyra."),
            make_chunk("teams", "Team Lyra is led by Ines Okafor."),
            make_chunk("bio", "Ines Okafor joined from Acme Corp."),
            make_chunk("other", "The Scheduler is maintained by Team Vega."),
        ]
    )
    return graph


def test_graph_implements_the_store_protocol_and_reports_stats() -> None:
    graph = sample_graph()
    assert isinstance(graph, GraphStore)
    assert graph.stats() == {"chunks": 4, "entities": 6, "mentions": 8, "relations": 4}
    assert [e.name for e in graph.entities_of("teams")] == ["Team Lyra", "Ines Okafor"]


def test_expansion_follows_shared_entities_and_stated_relations() -> None:
    graph = sample_graph()
    one_hop = graph.expand(["ledger"], max_hops=1, max_neighbors=5, limit=5)
    # "teams" shares the entity Team Lyra with the seed. "bio" is reached
    # through the relation "Team Lyra is led by Ines Okafor" stated in "teams".
    assert [(item.chunk_id, item.hops) for item in one_hop] == [("teams", 1), ("bio", 1)]
    assert "entity:Team Lyra" in one_hop[0].via
    assert one_hop[1].via == ("relation:Team Lyra is led by",)
    assert one_hop[0].score > one_hop[1].score
    assert "other" not in {item.chunk_id for item in one_hop}  # unconnected chunk

    entity_only = EvidenceGraph()
    entity_only.add_chunks(
        [
            make_chunk("a", "Project Atlas started."),
            make_chunk("b", "Project Atlas update. Dana Reyes attended."),  # no stated relation
            make_chunk("c", "Dana Reyes moved to Lisbon."),
        ]
    )
    two_hops = entity_only.expand(["a"], max_hops=2, max_neighbors=5, limit=5)
    assert [(item.chunk_id, item.hops) for item in two_hops] == [("b", 1), ("c", 2)]
    assert entity_only.expand(["a"], max_hops=1, max_neighbors=5, limit=5)[0].chunk_id == "b"


def test_expansion_is_bounded_and_excludes_seeds() -> None:
    graph = EvidenceGraph()
    graph.add_chunks(
        [make_chunk("seed", "Project Atlas kickoff.")]
        + [make_chunk(f"n{i:02d}", f"Project Atlas note {i}.") for i in range(20)]
    )
    reached = graph.expand(["seed"], max_hops=3, max_neighbors=4, limit=6)
    assert 0 < len(reached) <= 6
    assert "seed" not in {item.chunk_id for item in reached}
    assert len({item.chunk_id for item in reached}) == len(reached)
    assert graph.expand(["seed"], max_hops=0, max_neighbors=4, limit=6) == []
    assert graph.expand(["seed"], max_hops=1, max_neighbors=4, limit=0) == []
    assert graph.expand(["unknown"], max_hops=2, max_neighbors=4, limit=6) == []
    assert graph.expand([], max_hops=2, max_neighbors=4, limit=6) == []


def test_hub_entities_are_not_used_as_bridges() -> None:
    graph = EvidenceGraph(hub_limit=3)
    graph.add_chunks([make_chunk(f"c{i}", f"Helios note {i} mentions Helios.") for i in range(6)])
    assert graph.expand(["c0"], max_hops=1, max_neighbors=10, limit=10) == []
    assert graph.chunks_for_query("What is Helios?", 5) == []


def test_seed_rank_weights_expansion() -> None:
    graph = EvidenceGraph()
    graph.add_chunks(
        [
            make_chunk("s1", "Project Atlas overview."),
            make_chunk("s2", "Project Borealis overview."),
            make_chunk("a", "Project Atlas budget."),
            make_chunk("b", "Project Borealis budget."),
        ]
    )
    first = graph.expand(["s1", "s2"], max_hops=1, max_neighbors=5, limit=5)
    second = graph.expand(["s2", "s1"], max_hops=1, max_neighbors=5, limit=5)
    assert [item.chunk_id for item in first] == ["a", "b"]
    assert [item.chunk_id for item in second] == ["b", "a"]


def test_query_entity_linking_is_case_insensitive_and_prefers_long_names() -> None:
    graph = sample_graph()
    linked = graph.entities_in_query("who leads team lyra and the ledger?")
    assert [entity.name for entity in linked] == ["Team Lyra", "Ledger"]
    chunks = graph.chunks_for_query("who leads team lyra?", 5)
    assert {item.chunk_id for item in chunks} == {"ledger", "teams"}
    assert chunks[0].via == ("query-entity:Team Lyra",)
    assert graph.chunks_for_query("nothing known here", 5) == []


def test_removing_chunks_forgets_orphaned_entities_and_relations() -> None:
    graph = sample_graph()
    graph.remove_chunks(["teams", "never-added"])
    assert graph.stats() == {"chunks": 3, "entities": 6, "mentions": 6, "relations": 3}
    # Without "teams" nothing connects the Ledger chunk to the others.
    assert graph.expand(["ledger"], max_hops=2, max_neighbors=5, limit=5) == []
    graph.remove_chunks(["ledger", "bio", "other"])
    assert graph.stats() == {"chunks": 0, "entities": 0, "mentions": 0, "relations": 0}
    assert graph.entities_in_query("team lyra") == []


def test_re_adding_a_chunk_replaces_its_old_contribution() -> None:
    graph = sample_graph()
    graph.add_chunks([make_chunk("teams", "Team Vega is led by Tomasz Brandt.")])
    assert [e.name for e in graph.entities_of("teams")] == ["Team Vega", "Tomasz Brandt"]
    reached = graph.expand(["ledger"], max_hops=1, max_neighbors=5, limit=5)
    assert reached == []  # the Team Lyra bridge is gone


def test_node_limit_is_enforced() -> None:
    graph = EvidenceGraph(max_nodes=3)
    graph.add_chunks([make_chunk("a", "Team Lyra met Team Vega.")])
    with pytest.raises(LimitExceededError, match="limited to 3 nodes"):
        graph.add_chunks([make_chunk("b", "Team Orion met Acme Corp.")])


@settings(max_examples=40, deadline=None)
@given(
    edges=st.lists(
        st.tuples(st.integers(0, 7), st.integers(0, 5)), min_size=1, max_size=24, unique=True
    ),
    hops=st.integers(1, 4),
    neighbors=st.integers(1, 5),
    limit=st.integers(1, 6),
)
def test_traversal_bounds_hold_for_arbitrary_graphs(
    edges: list[tuple[int, int]], hops: int, neighbors: int, limit: int
) -> None:
    """Chunk i mentions entity j for every (i, j) edge."""
    mentions: dict[int, list[int]] = {}
    for chunk, entity in edges:
        mentions.setdefault(chunk, []).append(entity)
    graph = EvidenceGraph()
    graph.add_chunks(
        [
            make_chunk(f"c{chunk}", " ".join(f"Met Person Number{e} today." for e in entities))
            for chunk, entities in sorted(mentions.items())
        ]
    )
    seed = f"c{min(mentions)}"
    reached = graph.expand([seed], max_hops=hops, max_neighbors=neighbors, limit=limit)
    assert len(reached) <= limit
    assert all(1 <= item.hops <= hops for item in reached)
    assert seed not in {item.chunk_id for item in reached}
    assert len({item.chunk_id for item in reached}) == len(reached)
    keys = [(item.hops, -item.score) for item in reached]
    assert keys == sorted(keys)  # nearest first, then best score
    assert reached == graph.expand([seed], max_hops=hops, max_neighbors=neighbors, limit=limit)


# --------------------------------------------------------------------------- strategy

QUESTION = "Who leads the team that maintains the Ledger database?"


def test_graph_strategy_adds_connected_chunks_and_records_the_path(
    pipeline: RAGPipeline,
) -> None:
    result = pipeline.ask(QUESTION, strategy="graph")
    assert [f"{e.kind}:{e.name}" for e in result.trace][:2] == ["retrieve:hybrid", "graph:expand"]
    event = next(e for e in result.trace if e.kind == "graph")
    anchors = event.data["anchors"]
    reached = event.data["reached"]
    assert anchors == event.data["seeds"][:3]  # top_k 5 minus 2 graph slots
    assert reached
    assert not set(anchors) & {item["chunk_id"] for item in reached}
    assert all(item["via"] and item["hops"] >= 1 for item in reached)
    assert result.usage.tool_calls == 1
    # The anchors keep their places; the graph decides the remaining slots.
    assert [item.chunk_id for item in result.evidence][:3] == anchors
    slot_ids = [item.chunk_id for item in result.evidence][3:]
    assert slot_ids == [item["chunk_id"] for item in reached[:2]]
    # The bridge passage is reached from the Ledger ownership chunk via Team Lyra.
    bridge = next(e for e in result.evidence if "Team Lyra is led by Ines Okafor." in e.text)
    path = next(item["via"] for item in reached if item["chunk_id"] == bridge.chunk_id)
    assert "entity:Team Lyra" in path


def test_graph_ablation_uses_the_same_seeds_without_expansion(pipeline: RAGPipeline) -> None:
    hybrid = pipeline.retrieve(QUESTION, retriever="hybrid")
    ablated = pipeline.retrieve(QUESTION, strategy="graph", params={"expand": False})
    expanded = pipeline.retrieve(QUESTION, strategy="graph")
    assert ablated.chunk_ids == hybrid.chunk_ids
    assert expanded.chunk_ids[:3] == hybrid.chunk_ids[:3]  # anchors keep their places
    assert len(expanded.hits) == len(hybrid.hits)
    assert [hit.score.kind.value for hit in expanded.hits[3:]] == ["graph", "graph"]
    no_slots = pipeline.retrieve(QUESTION, strategy="graph", params={"graph_slots": 0})
    assert no_slots.chunk_ids == hybrid.chunk_ids


def test_graph_strategy_requires_the_graph_to_be_enabled(
    make_config: Callable[..., PipelineConfig], demo_root: Path
) -> None:
    with RAGPipeline.from_config(make_config(graph={"enabled": False})) as plain:
        plain.ingest([demo_root / "documents"])
        with pytest.raises(StrategyError, match=r"graph\.enabled: true"):
            plain.ask(QUESTION, strategy="graph")
        # The ablation needs no graph at all.
        assert plain.ask(QUESTION, strategy="graph", params={"expand": False}).evidence


def test_graph_is_rebuilt_on_open_and_follows_updates(
    make_config: Callable[..., PipelineConfig], demo_root: Path
) -> None:
    config = make_config()
    with RAGPipeline.from_config(config) as first:
        first.ingest([demo_root / "documents"])
        assert first.toolbox.graph is not None
        stats = first.toolbox.graph.stats()
    with RAGPipeline.open(config) as second:
        assert second.toolbox.graph is not None
        assert second.toolbox.graph.stats() == stats
        teams = next(
            v.document_id
            for v in second.corpus_manifest().documents
            if v.source.endswith("teams.md")
        )
        second.delete([teams])
        after = second.toolbox.graph.stats()
        assert after["chunks"] < stats["chunks"]
        assert not second.toolbox.graph.entities_in_query("Ines Okafor")
