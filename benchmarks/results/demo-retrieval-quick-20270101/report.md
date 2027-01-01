# Benchmark report: demo-retrieval-quick

First-stage retrievers and the reranked advanced strategy on the bundled synthetic corpus, with the deterministic hashing test embedder.

Run `demo-retrieval-quick-20270101`, mode `retrieval`, status `completed`, started 2027-01-01T02:59:55+00:00, completed 2027-01-01T02:59:57+00:00.

## Setup

| Item | Value |
|---|---|
| Dataset | ragforge-demo / all (MIT (self-authored synthetic fixture)) |
| Dataset revision | 0321179ab8d7b5eb |
| Corpus | 12 documents, content hash 0321179ab8d7b5eb |
| Queries | 32 (all judged queries of the split) |
| Embedding model | ragforge/hashing-embedder @ v1 (384 dimensions, kind: test) |
| Generator | ragforge/extractive-demo (kind: test) |
| Chunking | {"name": "markdown", "params": {"chunk_tokens": 120, "overlap_tokens": 20}, "tokenizer": "regex-v1", "version": 1} |
| Index | 12 documents, 37 chunks, 0.2 MB on disk |
| Index build | 0.194 s for 12 documents (61.86 documents/s) |
| Peak process memory | 58.1 MB (upper bound, whole process) |
| Machine | Windows-11-10.0.26300-SP0, 12 logical CPUs, 16.8 GB RAM, CPU only |
| Software | ragforge 0.1.0.dev0, Python 3.12.13, PyYAML 6.0.5, numpy 2.6.0, psutil 7.2.2, pydantic 2.14.4, qdrant-client 1.21.0, sentence-transformers 6.3.0, torch 2.16.0, transformers 5.27.1 |
| Code | c9513d75dba7984321d0d183fcd6103f647a4d56 |
| Timing | time.perf_counter around each call, single process, sequential queries; first call per query reported as latency, immediate repeats separately |

Dataset note: Synthetic documentation written for this project; results are regression fixtures, not evidence about real-world quality.

## Results

| System | Queries | Recall@1 | Recall@3 | Recall@5 | Precision@5 | MRR@5 | nDCG@5 | MAP@5 |
|---|---|---|---|---|---|---|---|---|
| bm25 | 28 | 0.893 | 0.964 | 1.000 | 0.243 | 1.000 | 0.989 | 0.979 |
| dense-hashing | 28 | 0.786 | 0.964 | 1.000 | 0.243 | 0.946 | 0.951 | 0.927 |
| hybrid-rrf | 28 | 0.893 | 0.946 | 1.000 | 0.243 | 1.000 | 0.985 | 0.970 |
| hybrid-rerank-lexical | 28 | 0.893 | 0.946 | 1.000 | 0.243 | 1.000 | 0.985 | 0.970 |
| graph | 28 | 0.893 | 0.946 | 1.000 | 0.243 | 1.000 | 0.985 | 0.970 |
| multi-hop-entities | 28 | 0.893 | 0.982 | 1.000 | 0.243 | 1.000 | 0.996 | 0.991 |

Metrics are document level: chunk hits are collapsed to their documents in rank order. Unjudged documents count as not relevant.

![recall](charts/recall.svg)

![ndcg](charts/ndcg.svg)

### Latency

| System | n | mean ms | p50 ms | p95 ms | p99 ms | Index load s | Warm-up s |
|---|---|---|---|---|---|---|---|
| bm25 | 32 | 0.5 | 0.4 | 0.9 | 1.1 | 0.016 | 0.001 |
| dense-hashing | 32 | 1.1 | 1.0 | 2.7 | 2.8 | 0.013 | 0.002 |
| hybrid-rrf | 32 | 1.7 | 1.7 | 3.6 | 4.1 | 0.007 | 0.002 |
| hybrid-rerank-lexical | 32 | 2.1 | 2.0 | 4.2 | 4.7 | 0.011 | 0.007 |
| graph | 32 | 1.4 | 1.1 | 2.3 | 2.5 | 0.009 | 0.003 |
| multi-hop-entities | 32 | 1.2 | 0.9 | 2.5 | 2.8 | 0.008 | 0.002 |

Immediate repeats of the same query (query-embedding cache warm):

| System | n | repeat p50 ms | repeat p95 ms |
|---|---|---|---|
| bm25 | 64 | 0.3 | 0.6 |
| dense-hashing | 64 | 0.7 | 1.6 |
| hybrid-rrf | 64 | 1.3 | 2.7 |
| hybrid-rerank-lexical | 64 | 1.2 | 3.1 |
| graph | 64 | 0.9 | 1.7 |
| multi-hop-entities | 64 | 0.7 | 1.6 |

![quality-vs-latency](charts/quality-vs-latency.svg)

![latency](charts/latency.svg)

### Paired comparison with `bm25` on ndcg@5

| System | Paired queries | Mean difference | 95% bootstrap interval | Reading |
|---|---|---|---|---|
| dense-hashing | 28 | -0.039 | [-0.083, 0.001] | interval includes 0 |
| hybrid-rrf | 28 | -0.004 | [-0.013, 0.000] | interval includes 0 |
| hybrid-rerank-lexical | 28 | -0.004 | [-0.013, 0.000] | interval includes 0 |
| graph | 28 | -0.004 | [-0.013, 0.000] | interval includes 0 |
| multi-hop-entities | 28 | 0.006 | [-0.009, 0.023] | interval includes 0 |

Percentile bootstrap over per-query differences (2,000 resamples). An interval that includes 0 means this run cannot distinguish the two systems on this metric.

### ndcg@5 by category

| System | contradiction | exact_identifier | fact | injection | multi_hop | paraphrase | unicode |
|---|---|---|---|---|---|---|---|
| bm25 | 1.000 (n=2) | 1.000 (n=6) | 1.000 (n=6) | 1.000 (n=2) | 0.940 (n=5) | 1.000 (n=5) | 1.000 (n=2) |
| dense-hashing | 1.000 (n=2) | 1.000 (n=6) | 1.000 (n=6) | 1.000 (n=2) | 0.946 (n=5) | 0.852 (n=5) | 0.815 (n=2) |
| hybrid-rrf | 1.000 (n=2) | 1.000 (n=6) | 1.000 (n=6) | 1.000 (n=2) | 0.916 (n=5) | 1.000 (n=5) | 1.000 (n=2) |
| hybrid-rerank-lexical | 1.000 (n=2) | 1.000 (n=6) | 1.000 (n=6) | 1.000 (n=2) | 0.916 (n=5) | 1.000 (n=5) | 1.000 (n=2) |
| graph | 1.000 (n=2) | 1.000 (n=6) | 1.000 (n=6) | 1.000 (n=2) | 0.916 (n=5) | 1.000 (n=5) | 1.000 (n=2) |
| multi-hop-entities | 1.000 (n=2) | 1.000 (n=6) | 1.000 (n=6) | 1.000 (n=2) | 0.975 (n=5) | 1.000 (n=5) | 1.000 (n=2) |

## Limitations of this run

- The embedder is the deterministic hashing test embedder, not a semantic model. Dense and hybrid numbers say nothing about real embedding models.
- Latency is measured in a single process on the machine listed above, with other programs running; it is not a load test.
- Peak memory is the whole-process peak reported by the operating system, including the interpreter and imported libraries.

## Reproduce

```bash
ragforge benchmark run --config <the config of this run> --output runs/demo-retrieval-quick-repro
ragforge benchmark report --run runs/demo-retrieval-quick-repro
```

The exact configuration, query ids, dataset hash and environment are in `manifest.json`; raw per-query records are in `records/`.
