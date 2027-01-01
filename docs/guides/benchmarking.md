# Benchmarking and reproducibility

The benchmark harness answers one question: on *this* corpus, which retrieval
and reasoning strategy gives which quality, at which latency and cost? It
runs several systems against one index and keeps every raw observation.

Committed results and their raw records are under `benchmarks/results/`.

## Quick start

```bash
# offline, a few seconds: retrievers on the bundled fixture
ragforge benchmark run --config configs/benchmarks/quick.yaml

# offline: all strategies end to end with the demo components
ragforge benchmark run --config configs/benchmarks/demo-strategies.yaml

# real embeddings on a public dataset (downloads 2.8 MB of data, 180 MB of models)
pip install "ragforge-amir[embeddings,eval]"
ragforge data fetch scifact
ragforge benchmark run --config configs/benchmarks/scifact-retrieval.yaml
```

Each run writes a new directory under `runs/`:

```
manifest.json          configuration, dataset provenance and hash, query ids,
                       environment, Git commit, index statistics, timing method
records/<system>.jsonl one line per query: ranked document ids or the answer,
                       timings, usage, errors
summary.json           metrics computed from the records
report.md, report.html tables, limitations, reproduction command
charts/*.svg           plots (also embedded in report.html)
```

`ragforge benchmark report --run DIR` regenerates the last four from the
first two at any time. `ragforge benchmark compare --runs A B` puts runs side
by side and, for systems evaluated on identical query ids, reports a paired
difference with a bootstrap interval.

A finished run is never overwritten. `--resume` continues an interrupted run
if the configuration and dataset are unchanged.

## Writing a benchmark configuration

```yaml
schema_version: 1
name: my-docs-retrieval          # lower-case, used in directory names
description: free text shown in the report
mode: retrieval                  # retrieval | answer
dataset:
  name: beir                     # demo | scifact | hotpotqa | beir
  path: data/my-corpus           # BEIR layout: corpus.jsonl, queries.jsonl, qrels/test.tsv
  split: test
  max_queries: 200               # optional seeded sample
  seed: 0
pipeline:                        # a normal pipeline config, without index.path
  chunking: {strategy: recursive, chunk_tokens: 200, overlap_tokens: 20}
  embedding: {provider: sentence-transformers, model: ..., revision: ...}
k_values: [1, 5, 10]
retrieval_depth: 30              # chunks fetched per query, collapsed to documents
warmup_queries: 2                # untimed queries before measuring (loads models)
latency_repeats: 2               # extra timed repetitions per query
index_cache: .ragforge/index-cache   # reuse the index between runs
baseline: bm25                   # system that paired comparisons refer to
systems:
  - {name: bm25, retriever: bm25}
  - {name: dense, retriever: dense}
  - {name: hybrid, retriever: hybrid}
  - name: hybrid-rerank
    strategy: advanced
    params: {rewrite: none, rerank: configured, parent_expansion: false}
    overrides:
      reranking: {provider: cross-encoder, model: ..., candidates: 30}
```

A system is either a first-stage `retriever` or a `strategy` with `params`.
`overrides` may change the `retrieval`, `reranking`, `context`, `generation`,
`graph` and `budget` sections for that system. `embedding` and `chunking`
cannot be overridden: all systems of a run share one index, which is what
makes them comparable.

To evaluate your own documents, put them in the BEIR layout (one JSON object
per line with `_id`, `title`, `text`; queries with `_id`, `text`; a TSV of
`query-id`, `corpus-id`, `score`).

## Protocol

- **Retrieval and answer quality are separate runs** (`mode`). Retrieval runs
  need relevance labels only and no generator.
- **Same conditions for all systems**: one corpus, one chunking, one
  embedding revision, the same queries and the same `k`.
- **No tuning on test labels.** The committed SciFact run uses library
  defaults (RRF `k = 60`, equal weights). If you tune `rrf_k`, weights,
  `candidates` or thresholds, do it on a different split (`dataset.split:
  train` for SciFact) and record the chosen values in the config you commit.
- **Costs are reported next to quality.** Strategies that call the model
  several times or read more context are not "better at equal cost"; the
  report lists model calls, retrievals, tool calls and tokens per question.
- **Failures are counted**, not dropped silently: the report lists failed
  queries per system and excludes them from quality means.
- **Small samples are flagged.** Below 30 queries the report says so, and
  intervals that include 0 are labelled as such. The harness does not claim
  statistical significance.

## Metric definitions

Retrieval (document level; chunk hits are collapsed to their documents in
rank order; unjudged documents count as not relevant; queries without a
positive judgement are excluded and counted):

| Metric | Definition |
|---|---|
| Recall@k | relevant documents in the top k / all relevant documents |
| Precision@k | relevant documents in the top k / k |
| Hit@k | 1 if any relevant document is in the top k |
| MRR@k | 1 / rank of the first relevant document within the top k |
| nDCG@k | DCG@k / ideal DCG@k, DCG = sum of grade_i / log2(i + 1) |
| MAP@k | mean precision at the ranks of relevant documents, divided by min(k, relevant) |
| all_gold@k | 1 if every gold document is in the top k (multi-hop coverage) |

Answers (means over questions that have a reference answer; an abstention
scores 0):

| Metric | Definition |
|---|---|
| EM | normalized prediction equals a normalized reference (SQuAD normalization) |
| Token F1 | token-overlap F1 against the best reference |
| Contains reference | a normalized reference occurs in the normalized prediction as whole tokens; lenient, suited to sentence-long answers |
| Cited precision / recall / F1 | documents cited by the answer vs. gold supporting documents |
| Evidence recall, all gold found | gold documents present in the final context |
| Citation coverage | answered questions that carry at least one citation |
| Citation integrity rate | answers whose citations pass the mechanical check |
| Support | mean heuristic support score; the method is named in the summary |
| Abstention precision / recall, false-answer rate, missed-answer rate | on datasets that label unanswerable questions |

Citation integrity is not faithfulness, and the support score is a heuristic.
Neither says the answer is correct. There is no judge-model metric unless a
strategy is configured to use the model as critic, in which case the method
name says so.

Systems: latency of the first call per query (mean, p50, p95, p99) and of
immediate repeats (query-embedding cache warm), index build time and
throughput, index size on disk, index load time per system, whole-process
peak memory. Timings are single-process wall-clock measurements on a machine
that also runs other programs; they are not a load test.

## Datasets

| Name | Fetch | Notes |
|---|---|---|
| `demo` | bundled | 12 synthetic documents, 32 labelled questions; regression fixture |
| `scifact` | `ragforge data fetch scifact` | BEIR SciFact, 5,183 abstracts, 300 test claims; checksum verified |
| `hotpotqa` | `ragforge data fetch hotpotqa` | development set, distractor setting; a seeded sample is used |

HotpotQA corpus construction: the index holds the union of the 10 paragraphs
(2 gold, 8 distractors) of every sampled question. Each question competes
with the paragraphs of all sampled questions. This is harder than the
per-question distractor setting and far easier than retrieval over all of
Wikipedia, so scores are comparable to neither leaderboard. Gold supporting
titles are used for scoring only.

Licences are listed in `docs/research/licenses.md`. Corpora are never
committed; query ids, reference answers of sampled questions, model outputs
and metrics are.

## Models that cannot be called from the pipeline

Sometimes the model you want to evaluate cannot be called from Python in
your environment. The `replay` generation provider supports that:

1. Configure `generation: {provider: replay, model: <label>, replay_path: <file>}`.
2. Run the benchmark. Every request without a recorded response is appended
   to `<file>.pending.jsonl` (system prompt, user prompt, output limit) and
   that query is recorded as failed with `ReplayMissError`.
3. Split the queue into batches, have them answered, import the answers:

   ```bash
   python benchmarks/scripts/replay_batches.py split <file> --work benchmarks/work --size 12
   #   answer each benchmarks/work/batch-*.jsonl -> answers-*.jsonl ({"key", "text"} per line)
   python benchmarks/scripts/replay_batches.py merge <file> --work benchmarks/work --model <label>
   ```

4. `ragforge benchmark run ... --resume` retries the failed queries. Repeat
   until nothing is pending. A strategy that makes n model calls in sequence
   needs n rounds.

Batches never contain two prompts about the same question. Reports label such
runs as replayed recordings. Token counts are estimates in that case, and the
latency of those runs does not include model time.

The committed HotpotQA run was produced this way; see its report for the
exact procedure and model labels.

## Reproducing a committed run

Every report ends with the command to run. The manifest of the committed run
records the Git commit, the dataset checksum and content hash, the model
revisions, the package versions and the query ids, so a difference in results
can be traced to one of them. Dense retrieval on another CPU or BLAS build
can reorder near-ties; expect small differences in the third decimal.
