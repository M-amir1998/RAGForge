# Committed benchmark runs

Each directory is a complete run: `manifest.json` (configuration, dataset
provenance and hash, query ids, environment, Git commit), raw per-query
`records/`, and the generated `summary.json`, `report.md`, `report.html` and
`charts/`. Reports can be regenerated from the raw records with
`ragforge benchmark report --run <directory>`.

| Run | Kind | What it is evidence for |
|---|---|---|
| `scifact-retrieval-20270101` | real embeddings, public dataset | retrieval quality and latency of BM25, dense, hybrid and reranked hybrid on BEIR SciFact |
| `demo-retrieval-quick-20270101` | offline fixture, test embedder | that the retrieval benchmark path works; regression numbers only |
| `demo-strategies-20270101` | offline fixture, test embedder and extractive demo generator | that all strategies run end to end with citations, abstention and routing; regression numbers only |

The fixture runs use deterministic stand-ins for the embedding model and the
language model. Do not read their scores as model quality.

No corpus text is stored here: records hold query ids, document ids,
relevance grades, generated answers and, for sampled HotpotQA questions,
reference answers (CC BY-SA 4.0, Yang et al. 2018).
