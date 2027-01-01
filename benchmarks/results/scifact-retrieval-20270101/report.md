# Benchmark report: scifact-retrieval

BM25, dense, hybrid (RRF) and hybrid plus cross-encoder reranking on the full BEIR SciFact test split with all-MiniLM-L6-v2 embeddings on CPU.

Run `scifact-retrieval-20270101`, mode `retrieval`, status `completed`, started 2027-01-01T02:26:29+00:00, completed 2027-01-01T02:50:06+00:00.

## Setup

| Item | Value |
|---|---|
| Dataset | scifact / test (Claims and annotations: CC BY 4.0; abstracts (from S2ORC): ODC-By 1.0 (allenai/scifact LICENSE.md). BEIR redistributes the files and grants no licence of its own.) |
| Dataset revision | md5:5f7d1de60b170fc8027bb7898e2efca1 |
| Corpus | 5183 documents, content hash 2c58c3c22707ec66 |
| Queries | 300 (all judged queries of the split) |
| Embedding model | sentence-transformers/all-MiniLM-L6-v2 @ 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 (384 dimensions, kind: neural) |
| Generator | ragforge/extractive-demo (kind: test) |
| Chunking | {"name": "recursive", "params": {"chunk_tokens": 200, "overlap_tokens": 20}, "tokenizer": "regex-v1", "version": 1} |
| Index | 5183 documents, 9276 chunks, 35.8 MB on disk |
| Index build | 620.213 s for 5183 documents (8.36 documents/s) |
| Peak process memory | 830.5 MB (upper bound, whole process) |
| Machine | Windows-11-10.0.26300-SP0, 12 logical CPUs, 16.8 GB RAM, CPU only |
| Software | ragforge 0.1.0.dev0, Python 3.12.13, PyYAML 6.0.5, numpy 2.6.0, psutil 7.2.2, pydantic 2.14.4, qdrant-client 1.21.0, sentence-transformers 6.3.0, torch 2.16.0, transformers 5.27.1 |
| Code | 4780f6d7b6d825045cfaea27083e72ec2235319d |
| Timing | time.perf_counter around each call, single process, sequential queries; first call per query reported as latency, immediate repeats separately |

Dataset note: Relevance judgements are document level; unjudged documents count as not relevant.

## Results

| System | Queries | Recall@1 | Recall@3 | Recall@5 | Recall@10 | Precision@10 | MRR@10 | nDCG@10 | MAP@10 |
|---|---|---|---|---|---|---|---|---|---|
| bm25 | 300 | 0.527 | 0.682 | 0.723 | 0.791 | 0.087 | 0.633 | 0.667 | 0.623 |
| dense | 300 | 0.483 | 0.642 | 0.732 | 0.805 | 0.090 | 0.600 | 0.648 | 0.593 |
| hybrid-rrf | 300 | 0.555 | 0.706 | 0.769 | 0.839 | 0.094 | 0.668 | 0.704 | 0.656 |
| hybrid-rerank-lexical | 300 | 0.497 | 0.638 | 0.685 | 0.814 | 0.091 | 0.607 | 0.652 | 0.597 |
| hybrid-rerank-cross-encoder | 300 | 0.564 | 0.722 | 0.767 | 0.845 | 0.095 | 0.678 | 0.712 | 0.663 |

Metrics are document level: chunk hits are collapsed to their documents in rank order. Unjudged documents count as not relevant.

![recall](charts/recall.svg)

![ndcg](charts/ndcg.svg)

### Latency

| System | n | mean ms | p50 ms | p95 ms | p99 ms | Index load s | Warm-up s |
|---|---|---|---|---|---|---|---|
| bm25 | 300 | 6.8 | 6.3 | 12.4 | 16.4 | 3.946 | 0.026 |
| dense | 300 | 26.9 | 25.4 | 40.6 | 49.9 | 4.586 | 0.082 |
| hybrid-rrf | 300 | 34.3 | 32.5 | 51.6 | 63.7 | 3.545 | 0.094 |
| hybrid-rerank-lexical | 300 | 40.6 | 38.4 | 65.8 | 77.2 | 3.652 | 0.104 |
| hybrid-rerank-cross-encoder | 300 | 2381.3 | 2377.8 | 3052.2 | 3289.9 | 3.984 | 6.967 |

Immediate repeats of the same query (query-embedding cache warm):

| System | n | repeat p50 ms | repeat p95 ms |
|---|---|---|---|
| bm25 | 600 | 5.5 | 11.9 |
| dense | 600 | 2.8 | 5.4 |
| hybrid-rrf | 600 | 10.0 | 17.2 |
| hybrid-rerank-lexical | 600 | 14.3 | 25.5 |
| hybrid-rerank-cross-encoder | 0 | n/a | n/a |

![quality-vs-latency](charts/quality-vs-latency.svg)

![latency](charts/latency.svg)

### Paired comparison with `bm25` on ndcg@10

| System | Paired queries | Mean difference | 95% bootstrap interval | Reading |
|---|---|---|---|---|
| dense | 300 | -0.020 | [-0.060, 0.018] | interval includes 0 |
| hybrid-rrf | 300 | 0.037 | [0.012, 0.061] | interval excludes 0 |
| hybrid-rerank-lexical | 300 | -0.015 | [-0.037, 0.007] | interval includes 0 |
| hybrid-rerank-cross-encoder | 300 | 0.045 | [0.014, 0.077] | interval excludes 0 |

Percentile bootstrap over per-query differences (2,000 resamples). An interval that includes 0 means this run cannot distinguish the two systems on this metric.

## Limitations of this run

- Latency is measured in a single process on the machine listed above, with other programs running; it is not a load test.
- Peak memory is the whole-process peak reported by the operating system, including the interpreter and imported libraries.

## Reproduce

```bash
ragforge benchmark run --config <the config of this run> --output runs/scifact-retrieval-repro
ragforge benchmark report --run runs/scifact-retrieval-repro
```

The exact configuration, query ids, dataset hash and environment are in `manifest.json`; raw per-query records are in `records/`.
