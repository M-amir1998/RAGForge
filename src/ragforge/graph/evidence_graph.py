"""In-memory evidence graph: chunks, the entities they mention, and relations.

Scope: this is *local evidence-graph traversal*. Chunks are linked through
shared entities and through relations stated in the text, and traversal from
seed chunks collects further source chunks. It is not Microsoft's GraphRAG:
there is no community detection and no community summarization.

The graph is derived state. It is rebuilt from the chunk store whenever an
index is opened and updated incrementally on ingestion and deletion (it is an
``IndexListener``). All traversal is bounded by explicit limits and is
deterministic.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol

from ragforge.contracts.errors import LimitExceededError
from ragforge.contracts.models import Chunk, GraphExpansion
from ragforge.graph.extraction import Entity, Extraction, Relation, RuleEntityExtractor
from ragforge.text.tokenize import fold

_WORD_LIMIT = 5  # longest entity name, in words, matched inside a query


class EntityExtractor(Protocol):
    name: str

    def extract(self, text: str) -> Extraction: ...


class EvidenceGraph:
    """Node types: chunk, entity. Edge types:

    * ``mentions``  chunk -> entity, provenance = the chunk itself;
    * ``relation``  entity -> entity with the connecting text as label,
      provenance = the chunk whose sentence states it.

    ``hub_limit`` bounds fan-out: an entity mentioned in more chunks than that
    is too generic to be a useful bridge and is skipped during traversal.
    """

    def __init__(
        self,
        extractor: EntityExtractor | None = None,
        *,
        max_nodes: int = 200_000,
        hub_limit: int = 50,
        hop_decay: float = 0.5,
    ) -> None:
        self.extractor = extractor or RuleEntityExtractor()
        self.max_nodes = max_nodes
        self.hub_limit = hub_limit
        self.hop_decay = hop_decay
        self._entities: dict[str, Entity] = {}
        self._entity_chunks: dict[str, set[str]] = {}
        self._chunk_entities: dict[str, tuple[str, ...]] = {}
        self._chunk_relations: dict[str, tuple[Relation, ...]] = {}
        #: entity key -> {(predicate, other entity key, chunk id stating it)}
        self._relations: dict[str, set[tuple[str, str, str]]] = {}
        self._names: dict[str, set[str]] = {}

    # ------------------------------------------------------------------ updates

    def chunks_added(self, chunks: Sequence[Chunk]) -> None:
        self.add_chunks(chunks)

    def chunks_removed(self, chunk_ids: Sequence[str]) -> None:
        self.remove_chunks(chunk_ids)

    def add_chunks(self, chunks: Sequence[Chunk]) -> None:
        for chunk in chunks:
            self.remove_chunks([chunk.chunk_id])
            extraction = self.extractor.extract(chunk.text)
            new_entities = sum(
                1 for entity in extraction.entities if entity.key not in self._entities
            )
            if len(self._entities) + len(self._chunk_entities) + new_entities + 1 > self.max_nodes:
                raise LimitExceededError(f"evidence graph is limited to {self.max_nodes} nodes")
            for entity in extraction.entities:
                self._entities.setdefault(entity.key, entity)
                self._entity_chunks.setdefault(entity.key, set()).add(chunk.chunk_id)
                self._names.setdefault(fold(entity.name), set()).add(entity.key)
            self._chunk_entities[chunk.chunk_id] = tuple(e.key for e in extraction.entities)
            self._chunk_relations[chunk.chunk_id] = extraction.relations
            for relation in extraction.relations:
                edge = (relation.predicate, relation.object, chunk.chunk_id)
                self._relations.setdefault(relation.subject, set()).add(edge)
                reverse = (f"inverse of {relation.predicate}", relation.subject, chunk.chunk_id)
                self._relations.setdefault(relation.object, set()).add(reverse)

    def remove_chunks(self, chunk_ids: Sequence[str]) -> None:
        for chunk_id in chunk_ids:
            keys = self._chunk_entities.pop(chunk_id, None)
            if keys is None:
                continue
            for relation in self._chunk_relations.pop(chunk_id, ()):
                self._drop_edge(relation.subject, (relation.predicate, relation.object, chunk_id))
                self._drop_edge(
                    relation.object,
                    (f"inverse of {relation.predicate}", relation.subject, chunk_id),
                )
            for key in keys:
                chunks = self._entity_chunks[key]
                chunks.discard(chunk_id)
                if not chunks:  # the last mention is gone: forget the entity
                    del self._entity_chunks[key]
                    entity = self._entities.pop(key)
                    names = self._names[fold(entity.name)]
                    names.discard(key)
                    if not names:
                        del self._names[fold(entity.name)]

    def _drop_edge(self, key: str, edge: tuple[str, str, str]) -> None:
        edges = self._relations.get(key)
        if edges is not None:
            edges.discard(edge)
            if not edges:
                del self._relations[key]

    # ------------------------------------------------------------------ traversal

    def _weight(self, key: str) -> float:
        """Inverse document frequency of an entity: rare entities are better bridges."""
        total = max(len(self._chunk_entities), 1)
        return math.log(1.0 + total / len(self._entity_chunks[key]))

    def expand(
        self,
        seed_chunk_ids: Sequence[str],
        *,
        max_hops: int,
        max_neighbors: int,
        limit: int,
    ) -> list[GraphExpansion]:
        """Breadth-first expansion from seed chunks.

        One hop goes chunk -> entity -> other chunks mentioning that entity,
        and chunk -> entity -> related entity -> chunks mentioning the related
        entity. A reached chunk scores the sum of the weights of the entities
        that lead to it, multiplied by ``hop_decay`` per extra hop. At most
        ``max_neighbors`` new chunks are kept per frontier chunk and hop, and
        at most ``limit`` overall.
        """
        if max_hops <= 0 or limit <= 0 or max_neighbors <= 0:
            return []
        visited = set(seed_chunk_ids)
        frontier = list(dict.fromkeys(seed_chunk_ids))
        found: dict[str, GraphExpansion] = {}
        for hop in range(1, max_hops + 1):
            scores: dict[str, float] = {}
            paths: dict[str, dict[str, None]] = {}
            for position, chunk_id in enumerate(frontier, start=1):
                reached: dict[str, float] = {}
                reached_paths: dict[str, dict[str, None]] = {}
                for key in self._chunk_entities.get(chunk_id, ()):
                    self._visit(
                        key, f"entity:{self._entities[key].name}", visited, reached, reached_paths
                    )
                    for predicate, other, _ in sorted(self._relations.get(key, ())):
                        label = f"relation:{self._entities[key].name} {predicate}"
                        self._visit(other, label, visited, reached, reached_paths)
                best = sorted(reached, key=lambda cid: (-reached[cid], cid))[:max_neighbors]
                for neighbor in best:
                    scores[neighbor] = scores.get(neighbor, 0.0) + reached[neighbor] / position
                    paths.setdefault(neighbor, {}).update(reached_paths[neighbor])
            if not scores:
                break
            decay = self.hop_decay ** (hop - 1)
            ranked = sorted(scores, key=lambda cid: (-scores[cid], cid))[:limit]
            for chunk_id in ranked:
                found[chunk_id] = GraphExpansion(
                    chunk_id=chunk_id,
                    hops=hop,
                    score=scores[chunk_id] * decay,
                    via=tuple(paths[chunk_id]),
                )
            visited.update(ranked)
            frontier = ranked
        ordered = sorted(found.values(), key=lambda item: (item.hops, -item.score, item.chunk_id))
        return ordered[:limit]

    def _visit(
        self,
        key: str,
        label: str,
        visited: set[str],
        reached: dict[str, float],
        reached_paths: dict[str, dict[str, None]],
    ) -> None:
        chunks = self._entity_chunks.get(key)
        if chunks is None or len(chunks) > self.hub_limit:
            return
        weight = self._weight(key)
        for neighbor in chunks:
            if neighbor not in visited:
                reached[neighbor] = reached.get(neighbor, 0.0) + weight
                reached_paths.setdefault(neighbor, {})[label] = None

    def entities_in_query(self, query: str) -> list[Entity]:
        """Known entities whose name occurs in the query (case-insensitive,
        longest match first, so "Team Orion" wins over "Orion")."""
        words = fold(query).replace("?", " ").split()
        matched: dict[str, Entity] = {}
        position = 0
        while position < len(words):
            step = 1
            for length in range(min(_WORD_LIMIT, len(words) - position), 0, -1):
                candidate = " ".join(words[position : position + length]).strip(".,;:!\"'()")
                keys = self._names.get(candidate)
                if keys:
                    for key in sorted(keys):
                        matched.setdefault(key, self._entities[key])
                    step = length
                    break
            position += step
        return list(matched.values())

    def chunks_for_query(self, query: str, limit: int) -> list[GraphExpansion]:
        scores: dict[str, float] = {}
        paths: dict[str, dict[str, None]] = {}
        for entity in self.entities_in_query(query):
            chunks = self._entity_chunks[entity.key]
            if len(chunks) > self.hub_limit:
                continue
            weight = self._weight(entity.key)
            for chunk_id in chunks:
                scores[chunk_id] = scores.get(chunk_id, 0.0) + weight
                paths.setdefault(chunk_id, {})[f"query-entity:{entity.name}"] = None
        ranked = sorted(scores, key=lambda cid: (-scores[cid], cid))[: max(limit, 0)]
        return [
            GraphExpansion(chunk_id=cid, hops=1, score=scores[cid], via=tuple(paths[cid]))
            for cid in ranked
        ]

    # ------------------------------------------------------------------ inspection

    def entities_of(self, chunk_id: str) -> list[Entity]:
        return [self._entities[key] for key in self._chunk_entities.get(chunk_id, ())]

    def relations_of(self, chunk_id: str) -> tuple[Relation, ...]:
        return self._chunk_relations.get(chunk_id, ())

    def stats(self) -> dict[str, int]:
        return {
            "chunks": len(self._chunk_entities),
            "entities": len(self._entities),
            "mentions": sum(len(keys) for keys in self._chunk_entities.values()),
            "relations": sum(len(relations) for relations in self._chunk_relations.values()),
        }
