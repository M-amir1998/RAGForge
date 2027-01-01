# ADR 0006: Evaluation design

Status: accepted (2027-01-01)

## Decision

- A benchmark is a YAML file (`BenchmarkConfig`): one dataset, one pipeline
  configuration (and therefore one index), and a list of *systems*. A system
  is a first-stage retriever or a strategy, optionally with parameter and
  pipeline-section overrides. Index-defining sections (embedding, chunking)
  cannot be overridden per system, so all systems share corpus, chunks and
  embedding revision.
- Two modes. `retrieval` scores ranked documents against relevance labels and
  needs no generator. `answer` runs full strategies and scores answers,
  citations, abstention and cost. They are never mixed in one table.
- A run directory holds `manifest.json` (configuration, dataset provenance and
  content hash, query ids, environment, Git commit, timing method) and raw
  per-query records as JSON Lines. Metrics are computed from the records by
  the report step; a report can always be regenerated.
- Runs are never overwritten. `--resume` continues a run whose configuration
  fingerprint and dataset hash are unchanged, skipping recorded queries and
  retrying replay misses.
- Retrieval metrics are document level: chunk hits are collapsed to documents
  in rank order. Unjudged documents count as not relevant. Queries without a
  positive judgement are excluded and counted.
- Answer metrics follow the SQuAD/HotpotQA normalization (EM, token F1) plus a
  lenient "contains reference". An abstention scores 0 on all three.
- Citation integrity (mechanical) and evidence support (heuristic or judge)
  are reported separately and labelled with the method that produced them.
- Paired comparisons use a percentile bootstrap over per-query differences.
  The report states when an interval includes 0 and flags small samples.
- Datasets are never downloaded implicitly. `ragforge data fetch` downloads
  one pinned file and verifies a checksum. Corpora are not committed; query
  ids, configurations and metrics are.
- Charts are dependency-free SVG written by `ragforge.evaluation.svg`.

## Out-of-process models

Some models cannot be called from Python in a given environment. The replay
generator queues each unseen request in a pending file and fails that query;
after the pending prompts are answered and appended to the recording, a
resumed run replays them. Multi-step strategies converge in as many rounds as
they make model calls. Reports label such runs as replayed recordings.

## Not included

RAGAS-style judge metrics. The `LLMSupportChecker` and `LLMRetrievalGrader`
are the only judge-based signals, and they are reported with the judge's
model name. Nothing is reported for a judge that was not run.
