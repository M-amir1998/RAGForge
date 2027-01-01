# Benchmark report: hotpotqa-ablations

Mechanism on/off pairs (graph expansion, correction, self-check, routing, multi-hop iteration) on the seeded 20-question HotpotQA sample, replayed from recorded Claude Haiku responses.

Run `hotpotqa-ablations-20270101`, mode `answer`, status `completed`, started 2027-01-01T03:18:24+00:00, completed 2027-01-01T03:18:45+00:00.

## Setup

| Item | Value |
|---|---|
| Dataset | hotpotqa-distractor / validation (CC BY-SA 4.0) |
| Dataset revision | sha256:c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6 |
| Corpus | 200 documents, content hash 22fe91fea3fd7d30 |
| Queries | 20 (seeded sample, seed 7) |
| Embedding model | sentence-transformers/all-MiniLM-L6-v2 @ 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 (384 dimensions, kind: neural) |
| Generator | replay/claude-haiku (Claude Code subagent) (kind: replay) |
| Chunking | {"name": "recursive", "params": {"chunk_tokens": 200, "overlap_tokens": 20}, "tokenizer": "regex-v1", "version": 1} |
| Index | 200 documents, 206 chunks, 0.8 MB on disk |
| Index build | reused an existing index (no embedding in this run) |
| Peak process memory | 1551.0 MB (upper bound, whole process) |
| Machine | Windows-11-10.0.26300-SP0, 12 logical CPUs, 16.8 GB RAM, CPU only |
| Software | ragforge 0.1.0.dev0, Python 3.12.13, PyYAML 6.0.5, numpy 2.6.0, psutil 7.2.2, pydantic 2.14.4, qdrant-client 1.21.0, sentence-transformers 6.3.0, torch 2.16.0, transformers 5.27.1 |
| Code | 4336d8a76013194df395c165d81c2ba1bd1e3c39 |
| Timing | time.perf_counter around each call, single process, sequential queries; first call per query reported as latency, immediate repeats separately |

Dataset note: Seeded sample of 20 of 7405 development questions (seed 7).

Dataset note: Shared corpus = union of the 10 paragraphs of each sampled question. Bounded candidate retrieval; not comparable to distractor or full-wiki leaderboards.

Dataset note: Gold supporting paragraph titles are used for scoring only.

## Results

| Strategy | Answerable | EM | Token F1 | Contains ref. | Answered | Citation coverage | Citation integrity | Support | Evidence recall | All gold found |
|---|---|---|---|---|---|---|---|---|---|---|
| hybrid | 20 | 0.000 | 0.151 | 0.400 | 75.0% | 100.0% | 100.0% | 0.933 | 0.750 | 0.550 |
| graph-on | 20 | 0.000 | 0.127 | 0.500 | 65.0% | 100.0% | 100.0% | 1.000 | 0.700 | 0.500 |
| graph-off | 20 | 0.000 | 0.151 | 0.400 | 75.0% | 100.0% | 100.0% | 0.933 | 0.750 | 0.550 |
| corrective-on | 20 | 0.000 | 0.108 | 0.350 | 60.0% | 100.0% | 100.0% | 0.875 | 0.750 | 0.550 |
| corrective-off | 20 | 0.000 | 0.151 | 0.400 | 75.0% | 100.0% | 100.0% | 0.933 | 0.750 | 0.550 |
| self-check-on | 20 | 0.000 | 0.148 | 0.400 | 75.0% | 100.0% | 100.0% | 1.000 | 0.750 | 0.550 |
| self-check-off | 20 | 0.000 | 0.151 | 0.400 | 75.0% | 100.0% | 100.0% | 0.933 | 0.750 | 0.550 |
| adaptive-routing | 20 | 0.000 | 0.134 | 0.600 | 80.0% | 100.0% | 100.0% | 0.917 | 0.825 | 0.700 |
| fixed-single-step | 20 | 0.000 | 0.151 | 0.400 | 75.0% | 100.0% | 100.0% | 0.933 | 0.750 | 0.550 |
| multi-hop-on | 20 | 0.000 | 0.144 | 0.700 | 90.0% | 100.0% | 100.0% | 0.926 | 0.875 | 0.800 |
| multi-hop-off | 20 | 0.000 | 0.151 | 0.400 | 75.0% | 100.0% | 100.0% | 0.933 | 0.750 | 0.550 |

EM, token F1 and 'contains reference' are means over answerable questions; an abstention scores 0. Citation integrity is a mechanical check of ids and quotes. 'Support' is a heuristic score and not a measure of correctness.

![answer-quality](charts/answer-quality.svg)

![evidence](charts/evidence.svg)

![outcomes](charts/outcomes.svg)

### Cost per question (means)

| Strategy | Model calls | Retrievals | Tool calls | Prompt tokens | Completion tokens | Estimated token counts | Mean hops |
|---|---|---|---|---|---|---|---|
| hybrid | 1.00 | 1.00 | 0.00 | 598.5 | 23.3 | 100.0% | 0.00 |
| graph-on | 1.00 | 1.00 | 1.00 | 617.8 | 23.2 | 100.0% | 0.00 |
| graph-off | 1.00 | 1.00 | 0.00 | 598.5 | 23.3 | 100.0% | 0.00 |
| corrective-on | 2.15 | 2.00 | 0.00 | 1149.5 | 18.9 | 100.0% | 0.00 |
| corrective-off | 2.00 | 1.00 | 0.00 | 1120.0 | 24.3 | 100.0% | 0.00 |
| self-check-on | 1.85 | 1.00 | 0.00 | 1069.2 | 27.8 | 100.0% | 0.00 |
| self-check-off | 1.00 | 1.00 | 0.00 | 598.5 | 23.3 | 100.0% | 0.00 |
| adaptive-routing | 3.70 | 1.95 | 0.00 | 1210.8 | 71.3 | 100.0% | 1.55 |
| fixed-single-step | 1.00 | 1.00 | 0.00 | 598.5 | 23.3 | 100.0% | 0.00 |
| multi-hop-on | 3.10 | 2.10 | 0.00 | 1254.2 | 80.0 | 100.0% | 1.85 |
| multi-hop-off | 1.00 | 1.00 | 0.00 | 598.5 | 23.3 | 100.0% | 1.00 |

Strategies differ in how many model calls and how much context they use; compare quality together with this table, not in isolation.

![quality-vs-calls](charts/quality-vs-calls.svg)

![routes](charts/routes.svg)

### Latency

| System | n | mean ms | p50 ms | p95 ms | p99 ms | Index load s | Warm-up s |
|---|---|---|---|---|---|---|---|
| hybrid | 20 | 20.2 | 19.6 | 24.4 | 29.8 | 0.354 | 0.0 |
| graph-on | 20 | 21.9 | 21.3 | 26.6 | 28.1 | 0.362 | 0.0 |
| graph-off | 20 | 20.4 | 18.9 | 25.5 | 33.1 | 0.393 | 0.0 |
| corrective-on | 20 | 38.2 | 36.0 | 59.0 | 75.6 | 0.463 | 0.0 |
| corrective-off | 20 | 27.9 | 26.6 | 36.2 | 41.4 | 0.325 | 0.0 |
| self-check-on | 20 | 25.9 | 26.5 | 31.2 | 31.9 | 0.351 | 0.0 |
| self-check-off | 20 | 19.4 | 18.9 | 21.8 | 23.4 | 0.344 | 0.0 |
| adaptive-routing | 20 | 60.3 | 38.4 | 122.2 | 314.5 | 0.327 | 0.0 |
| fixed-single-step | 20 | 22.4 | 22.0 | 26.3 | 26.8 | 0.303 | 0.0 |
| multi-hop-on | 20 | 44.8 | 42.7 | 75.2 | 75.7 | 0.326 | 0.0 |
| multi-hop-off | 20 | 19.8 | 19.5 | 23.5 | 23.7 | 0.316 | 0.0 |

![latency](charts/latency.svg)

### Paired comparison with `hybrid` on contains

| System | Paired queries | Mean difference | 95% bootstrap interval | Reading |
|---|---|---|---|---|
| graph-on | 20 | 0.100 | [-0.100, 0.300] | interval includes 0 |
| graph-off | 20 | 0.000 | [0.000, 0.000] | interval includes 0 |
| corrective-on | 20 | -0.050 | [-0.200, 0.100] | interval includes 0 |
| corrective-off | 20 | 0.000 | [0.000, 0.000] | interval includes 0 |
| self-check-on | 20 | 0.000 | [0.000, 0.000] | interval includes 0 |
| self-check-off | 20 | 0.000 | [0.000, 0.000] | interval includes 0 |
| adaptive-routing | 20 | 0.200 | [0.050, 0.400] | interval excludes 0 |
| fixed-single-step | 20 | 0.000 | [0.000, 0.000] | interval includes 0 |
| multi-hop-on | 20 | 0.300 | [0.100, 0.500] | interval excludes 0 |
| multi-hop-off | 20 | 0.000 | [0.000, 0.000] | interval includes 0 |

Percentile bootstrap over per-query differences (2,000 resamples). An interval that includes 0 means this run cannot distinguish the two systems on this metric.

### contains by category

| System | bridge/hard | comparison/hard |
|---|---|---|
| hybrid | 0.429 (n=14) | 0.333 (n=6) |
| graph-on | 0.571 (n=14) | 0.333 (n=6) |
| graph-off | 0.429 (n=14) | 0.333 (n=6) |
| corrective-on | 0.357 (n=14) | 0.333 (n=6) |
| corrective-off | 0.429 (n=14) | 0.333 (n=6) |
| self-check-on | 0.429 (n=14) | 0.333 (n=6) |
| self-check-off | 0.429 (n=14) | 0.333 (n=6) |
| adaptive-routing | 0.643 (n=14) | 0.500 (n=6) |
| fixed-single-step | 0.429 (n=14) | 0.333 (n=6) |
| multi-hop-on | 0.786 (n=14) | 0.500 (n=6) |
| multi-hop-off | 0.429 (n=14) | 0.333 (n=6) |

## Limitations of this run

- Small sample (20 queries): differences between systems are indicative only.
- Answers are recorded model responses replayed from a file. The run is reproducible only with that recording; the model itself was called outside this package. Latency and token counts do not include the model: replayed calls return instantly and token counts are tokenizer estimates.
- Latency is measured in a single process on the machine listed above, with other programs running; it is not a load test.
- Peak memory is the whole-process peak reported by the operating system, including the interpreter and imported libraries.

## Reproduce

```bash
ragforge benchmark run --config <the config of this run> --output runs/hotpotqa-ablations-repro
ragforge benchmark report --run runs/hotpotqa-ablations-repro
```

The exact configuration, query ids, dataset hash and environment are in `manifest.json`; raw per-query records are in `records/`.
