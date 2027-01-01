# ADR 0005: Evidence graph approach

Status: accepted (2027-01-01)

## Decision

Graph RAG in RAGForge is **local evidence-graph traversal**:

- Nodes are chunks and entities. Edges are `mentions` (chunk to entity) and
  `relation` (entity to entity, labelled with the connecting text of the
  sentence that states it). Every edge records the chunk it came from.
- Extraction is rule based and deterministic (`RuleEntityExtractor`):
  capitalized names, acronyms, codes and identifiers. Mentions are merged on
  a normalized key that includes the entity kind.
- The graph is derived state held in memory. It is rebuilt from the chunk
  store when an index is opened and updated on ingestion and deletion.
- Traversal starts from seed chunks found by hybrid retrieval and is bounded
  by `max_hops`, `max_neighbors_per_node`, `max_expanded_chunks` and a hub
  limit (entities mentioned in too many chunks are not used as bridges).
  Results are ordered nearest first, then by a rarity-weighted score.
- The strategy reserves a fixed number of context slots (`graph_slots`) for
  graph-reached chunks. With `expand: false` it returns exactly the seed
  list, which is the ablation baseline.
- Answers are generated from source chunks only.

## What this is not

It is not Microsoft's GraphRAG (Edge et al., 2024): there is no community
detection, no community summaries and no global query mode. The name "graph"
refers to traversal over an entity graph, nothing more.

## Known weaknesses

- Entity merging is string based: two different things with the same name
  become one node, and one thing written two ways becomes two nodes.
- Lower-case entities and pronouns are missed.
- Relations are adjacency heuristics, not verified facts. They are used only
  to reach more source text, never quoted as evidence.

## Deferred

LLM-based structured extraction with schema validation and a persistent
extraction cache, and a Neo4j adapter. The `GraphStore` protocol and the
`EntityExtractor` protocol are the extension points for both.
