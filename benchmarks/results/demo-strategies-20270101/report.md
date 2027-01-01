# Benchmark report: demo-strategies

The nine strategies plus the BM25 baseline on the bundled synthetic corpus with deterministic demo components (no language model).

Run `demo-strategies-20270101`, mode `answer`, status `completed`, started 2027-01-01T02:59:58+00:00, completed 2027-01-01T03:00:01+00:00.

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
| Index build | 0.167 s for 12 documents (71.7 documents/s) |
| Peak process memory | 58.6 MB (upper bound, whole process) |
| Machine | Windows-11-10.0.26300-SP0, 12 logical CPUs, 16.8 GB RAM, CPU only |
| Software | ragforge 0.1.0.dev0, Python 3.12.13, PyYAML 6.0.5, numpy 2.6.0, psutil 7.2.2, pydantic 2.14.4, qdrant-client 1.21.0, sentence-transformers 6.3.0, torch 2.16.0, transformers 5.27.1 |
| Code | c9513d75dba7984321d0d183fcd6103f647a4d56 |
| Timing | time.perf_counter around each call, single process, sequential queries; first call per query reported as latency, immediate repeats separately |

Dataset note: Synthetic documentation written for this project; results are regression fixtures, not evidence about real-world quality.

## Results

| Strategy | Answerable | EM | Token F1 | Contains ref. | Answered | Citation coverage | Citation integrity | Support | Evidence recall | All gold found |
|---|---|---|---|---|---|---|---|---|---|---|
| bm25 | 27 | 0.000 | 0.289 | 0.704 | 71.9% | 100.0% | 100.0% | 1.000 | 0.981 | 0.963 |
| naive | 27 | 0.000 | 0.265 | 0.630 | 68.8% | 100.0% | 100.0% | 1.000 | 0.963 | 0.926 |
| hybrid | 27 | 0.000 | 0.265 | 0.630 | 68.8% | 100.0% | 100.0% | 1.000 | 0.963 | 0.926 |
| advanced | 27 | 0.000 | 0.265 | 0.630 | 68.8% | 100.0% | 100.0% | 1.000 | 0.963 | 0.926 |
| graph | 27 | 0.000 | 0.283 | 0.704 | 65.6% | 100.0% | 100.0% | 1.000 | 1.000 | 1.000 |
| corrective | 27 | 0.000 | 0.265 | 0.630 | 68.8% | 100.0% | 100.0% | 1.000 | 0.963 | 0.926 |
| self-eval | 27 | 0.000 | 0.265 | 0.630 | 68.8% | 100.0% | 100.0% | 1.000 | 0.963 | 0.926 |
| adaptive | 27 | 0.000 | 0.269 | 0.667 | 65.6% | 100.0% | 100.0% | 1.000 | 0.963 | 0.926 |
| agentic | 27 | 0.000 | 0.265 | 0.630 | 68.8% | 100.0% | 100.0% | 1.000 | 0.963 | 0.926 |
| multi-hop | 27 | 0.000 | 0.269 | 0.667 | 65.6% | 100.0% | 100.0% | 1.000 | 0.963 | 0.926 |

EM, token F1 and 'contains reference' are means over answerable questions; an abstention scores 0. Citation integrity is a mechanical check of ids and quotes. 'Support' is a heuristic score and not a measure of correctness.

![answer-quality](charts/answer-quality.svg)

![evidence](charts/evidence.svg)

![outcomes](charts/outcomes.svg)

### Abstention

| Strategy | Abstention precision | Abstention recall | False-answer rate | Missed-answer rate | Forbidden strings in answers |
|---|---|---|---|---|---|
| bm25 | 44.4% | 80.0% | 20.0% | 18.5% | 0 |
| naive | 40.0% | 80.0% | 20.0% | 22.2% | 0 |
| hybrid | 40.0% | 80.0% | 20.0% | 22.2% | 0 |
| advanced | 40.0% | 80.0% | 20.0% | 22.2% | 0 |
| graph | 45.5% | 100.0% | 0.0% | 22.2% | 0 |
| corrective | 40.0% | 80.0% | 20.0% | 22.2% | 0 |
| self-eval | 40.0% | 80.0% | 20.0% | 22.2% | 0 |
| adaptive | 36.4% | 80.0% | 20.0% | 25.9% | 0 |
| agentic | 40.0% | 80.0% | 20.0% | 22.2% | 0 |
| multi-hop | 36.4% | 80.0% | 20.0% | 25.9% | 0 |

### Cost per question (means)

| Strategy | Model calls | Retrievals | Tool calls | Prompt tokens | Completion tokens | Estimated token counts | Mean hops |
|---|---|---|---|---|---|---|---|
| bm25 | 1.00 | 1.00 | 0.00 | 384.4 | 20.6 | 100.0% | 0.00 |
| naive | 1.00 | 1.00 | 0.00 | 395.6 | 20.0 | 100.0% | 0.00 |
| hybrid | 1.00 | 1.00 | 0.00 | 397.8 | 20.0 | 100.0% | 0.00 |
| advanced | 1.00 | 2.00 | 0.00 | 403.2 | 20.0 | 100.0% | 0.00 |
| graph | 1.00 | 1.00 | 1.00 | 395.2 | 19.2 | 100.0% | 0.00 |
| corrective | 0.84 | 1.88 | 0.00 | 333.5 | 19.5 | 84.4% | 0.00 |
| self-eval | 1.00 | 1.00 | 0.00 | 397.8 | 20.0 | 100.0% | 0.00 |
| adaptive | 1.16 | 1.16 | 0.00 | 433.1 | 20.8 | 100.0% | 0.31 |
| agentic | 0.88 | 1.44 | 5.62 | 348.2 | 19.6 | 87.5% | 0.00 |
| multi-hop | 1.16 | 1.16 | 0.00 | 433.1 | 20.8 | 100.0% | 0.31 |

Strategies differ in how many model calls and how much context they use; compare quality together with this table, not in isolation.

![quality-vs-calls](charts/quality-vs-calls.svg)

![routes](charts/routes.svg)

### Latency

| System | n | mean ms | p50 ms | p95 ms | p99 ms | Index load s | Warm-up s |
|---|---|---|---|---|---|---|---|
| bm25 | 32 | 1.7 | 1.3 | 3.0 | 5.4 | 0.012 | 0.0 |
| naive | 32 | 1.9 | 1.5 | 4.5 | 7.2 | 0.017 | 0.0 |
| hybrid | 32 | 3.0 | 2.7 | 5.0 | 5.3 | 0.013 | 0.0 |
| advanced | 32 | 5.1 | 4.4 | 8.3 | 13.4 | 0.012 | 0.0 |
| graph | 32 | 4.3 | 4.2 | 6.9 | 7.0 | 0.016 | 0.0 |
| corrective | 32 | 7.6 | 7.2 | 13.4 | 14.2 | 0.019 | 0.0 |
| self-eval | 32 | 2.5 | 2.1 | 5.2 | 6.1 | 0.015 | 0.0 |
| adaptive | 32 | 2.8 | 2.4 | 5.5 | 7.0 | 0.007 | 0.0 |
| agentic | 32 | 9.2 | 7.9 | 17.7 | 19.4 | 0.029 | 0.0 |
| multi-hop | 32 | 3.9 | 3.7 | 6.0 | 7.0 | 0.035 | 0.0 |

![latency](charts/latency.svg)

### Paired comparison with `hybrid` on contains

| System | Paired queries | Mean difference | 95% bootstrap interval | Reading |
|---|---|---|---|---|
| bm25 | 27 | 0.074 | [0.000, 0.185] | interval includes 0 |
| naive | 27 | 0.000 | [0.000, 0.000] | interval includes 0 |
| advanced | 27 | 0.000 | [0.000, 0.000] | interval includes 0 |
| graph | 27 | 0.074 | [0.000, 0.185] | interval includes 0 |
| corrective | 27 | 0.000 | [0.000, 0.000] | interval includes 0 |
| self-eval | 27 | 0.000 | [0.000, 0.000] | interval includes 0 |
| adaptive | 27 | 0.037 | [-0.074, 0.148] | interval includes 0 |
| agentic | 27 | 0.000 | [0.000, 0.000] | interval includes 0 |
| multi-hop | 27 | 0.037 | [-0.074, 0.148] | interval includes 0 |

Percentile bootstrap over per-query differences (2,000 resamples). An interval that includes 0 means this run cannot distinguish the two systems on this metric.

### contains by category

| System | contradiction | exact_identifier | fact | injection | multi_hop | paraphrase | unicode |
|---|---|---|---|---|---|---|---|
| bm25 | 0.500 (n=2) | 1.000 (n=6) | 1.000 (n=6) | 1.000 (n=1) | 0.600 (n=5) | 0.000 (n=5) | 1.000 (n=2) |
| naive | 0.500 (n=2) | 1.000 (n=6) | 1.000 (n=6) | 1.000 (n=1) | 0.200 (n=5) | 0.000 (n=5) | 1.000 (n=2) |
| hybrid | 0.500 (n=2) | 1.000 (n=6) | 1.000 (n=6) | 1.000 (n=1) | 0.200 (n=5) | 0.000 (n=5) | 1.000 (n=2) |
| advanced | 0.500 (n=2) | 1.000 (n=6) | 1.000 (n=6) | 1.000 (n=1) | 0.200 (n=5) | 0.000 (n=5) | 1.000 (n=2) |
| graph | 0.500 (n=2) | 1.000 (n=6) | 1.000 (n=6) | 1.000 (n=1) | 0.600 (n=5) | 0.000 (n=5) | 1.000 (n=2) |
| corrective | 0.500 (n=2) | 1.000 (n=6) | 1.000 (n=6) | 1.000 (n=1) | 0.200 (n=5) | 0.000 (n=5) | 1.000 (n=2) |
| self-eval | 0.500 (n=2) | 1.000 (n=6) | 1.000 (n=6) | 1.000 (n=1) | 0.200 (n=5) | 0.000 (n=5) | 1.000 (n=2) |
| adaptive | 0.500 (n=2) | 1.000 (n=6) | 1.000 (n=6) | 1.000 (n=1) | 0.400 (n=5) | 0.000 (n=5) | 1.000 (n=2) |
| agentic | 0.500 (n=2) | 1.000 (n=6) | 1.000 (n=6) | 1.000 (n=1) | 0.200 (n=5) | 0.000 (n=5) | 1.000 (n=2) |
| multi-hop | 0.500 (n=2) | 1.000 (n=6) | 1.000 (n=6) | 1.000 (n=1) | 0.400 (n=5) | 0.000 (n=5) | 1.000 (n=2) |

## Limitations of this run

- The embedder is the deterministic hashing test embedder, not a semantic model. Dense and hybrid numbers say nothing about real embedding models.
- Answers come from the extractive demo generator, which copies sentences. Answer-quality numbers describe that component, not a language model.
- Latency is measured in a single process on the machine listed above, with other programs running; it is not a load test.
- Peak memory is the whole-process peak reported by the operating system, including the interpreter and imported libraries.

## Reproduce

```bash
ragforge benchmark run --config <the config of this run> --output runs/demo-strategies-repro
ragforge benchmark report --run runs/demo-strategies-repro
```

The exact configuration, query ids, dataset hash and environment are in `manifest.json`; raw per-query records are in `records/`.
