# Configuration and CLI reference

## Pipeline configuration

A pipeline is configured by one YAML file (or an equivalent dict passed to
`PipelineConfig.from_dict`). The schema is strict: unknown keys are errors.
Relative paths are resolved against the directory of the config file.
Everything has a default, so an empty file is valid and fully offline.

```yaml
schema_version: 1            # required to be 1 by this release

index:
  path: .ragforge/index      # directory holding store.sqlite3 and manifest.json
  dense_backend: numpy       # numpy | qdrant
  qdrant:                    # only read when dense_backend is qdrant
    path: null               # directory for embedded local mode
    url: null                # or a server URL
    collection: ragforge
    api_key_env: null        # name of an environment variable

limits:
  max_file_bytes: 5000000    # larger files are reported as failures
  max_documents: 50000
  max_chunks: 250000         # also bounds the dense index
  max_query_chars: 2000
  max_answer_chars: 8000

chunking:
  strategy: recursive        # fixed | recursive | markdown | semantic
  chunk_tokens: 200          # 8..4096
  overlap_tokens: 30         # must be smaller than chunk_tokens
  tokenizer: regex           # regex | hf:<tokenizer name>
  semantic_threshold: 0.35   # semantic only: boundary when similarity drops below

embedding:
  provider: hashing          # hashing (test component) | sentence-transformers
  model: null
  revision: null             # Hub commit hash; pin it
  dimension: 384             # hashing only
  batch_size: 32
  threads: 4                 # PyTorch intra-op threads
  query_prefix: ""           # e.g. "query: " for models that expect it
  document_prefix: ""
  query_cache_size: 1024     # in-memory LRU of query vectors; 0 disables

retrieval:
  top_k: 5                   # passages handed to context assembly
  candidate_k: 20            # depth of each first-stage list before fusion/reranking
  rrf_k: 60
  sparse_weight: 1.0         # 0 removes BM25 from the fusion
  dense_weight: 1.0
  bm25: {k1: 1.2, b: 0.75, remove_stopwords: true}

reranking:
  provider: none             # none | lexical | mmr | cross-encoder
  model: null                # cross-encoder only
  revision: null
  candidates: 20             # upper bound on reranked candidates
  batch_size: 16
  mmr_lambda: 0.7

context:
  max_evidence_tokens: 1200
  max_evidence_items: 6
  compress: false            # keep only question-related sentences
  parent_expansion: false    # expand hits to their Markdown section
  redundancy_threshold: 0.9
  injection_filter: drop     # drop | flag | off

generation:
  provider: extractive       # extractive (test component) | ollama | openai-compatible
                             # | transformers | replay
  model: null
  base_url: null
  api_key_env: null
  context_window: 4096       # prompts that do not fit are rejected before the call
  max_output_tokens: 256
  temperature: 0.0
  seed: 0
  timeout_seconds: 120
  max_retries: 2             # only for retryable errors, exponential backoff
  replay_path: null          # replay provider: recording file
  threads: 4                 # transformers provider
  input_price_per_mtok: null # your own price figures, for cost estimates only
  output_price_per_mtok: null

graph:
  enabled: false
  extractor: rule
  max_hops: 1
  max_neighbors_per_node: 8
  max_expanded_chunks: 12
  max_entities_per_chunk: 24
  max_nodes: 200000

strategy:
  name: hybrid
  params: {}                 # validated by the strategy; see below

budget:                      # hard limits for one question
  max_llm_calls: 8
  max_retrieval_calls: 12
  max_tool_calls: 16
  max_prompt_tokens: 24000
  max_seconds: 120

privacy:
  record_content: false      # true puts queries, prompts and outputs into traces
```

Changing `embedding` or `chunking` after an index has been built makes the
index incompatible; build a new one in another directory.

### Strategy parameters

| Strategy | Parameter | Values (default first) | Effect |
|---|---|---|---|
| `advanced` | `rewrite` | `rule`, `llm`, `none` | keyword rewrite, model rewrites, or off |
| | `variants` | 2 (1..5) | number of model rewrites |
| | `rerank` | `configured`, `lexical`, `mmr`, `none` | `configured` uses `reranking.provider`, or lexical if none |
| | `parent_expansion` | `true` | expand hits to their section |
| | `compress` | `false` | sentence compression |
| `graph` | `expand` | `true` | `false` = ablation, seeds only |
| | `query_entities` | `true` | also start from entities named in the question |
| | `graph_slots` | 2 | context slots reserved for graph-reached chunks |
| `corrective` | `grader` | `lexical`, `llm` | how retrieval sufficiency is judged |
| | `rewrite` | `rule`, `llm` | how the corrective query is produced |
| | `max_corrections` | 1 (0..3) | rewrite-and-retrieve rounds |
| | `correct` | `true` | `false` = ablation, grade only |
| | `abstain_when_insufficient` | `true` | abstain without a generation call |
| `self-eval` | `verifier` | `lexical`, `llm` | how support is checked |
| | `min_support` | 1.0 | share of sentences that must be supported |
| | `max_revisions` | 1 (0..3) | |
| | `check` | `true` | `false` = ablation, unchecked draft |
| `adaptive` | `router` | `heuristic`, `llm` | |
| | `allow_no_retrieval` | `true` | permit the closed-book route |
| | `force` | none, `no_retrieval`, `single_step`, `multi_step` | fixed-policy ablation |
| | `decompose` | `rule`, `llm` | decomposition used by the multi-step route |
| `agentic` | `planner` | `rule`, `llm` | |
| | `max_steps` | 10 (1..20) | |
| | `max_invalid_actions` | 2 | rejected actions tolerated before fallback |
| `multi-hop` | `decompose` | `rule`, `llm` | |
| | `max_hops` | 3 (1..5) | |
| | `bridge` | `answer`, `entities` | intermediate answer, or names from the top passage (no model call) |
| | `per_hop_k` | 3 | passages per hop |
| | `iterate` | `true` | `false` = ablation, single retrieval |

`naive`, `bm25` and `hybrid` take no parameters.

## Environment variables

| Variable | Used by | Meaning |
|---|---|---|
| `RAGFORGE_DATA_DIR` | `ragforge data`, benchmarks | dataset directory (default `.ragforge/data`) |
| `RAGFORGE_OLLAMA_URL` | Ollama provider | endpoint when `generation.base_url` is unset |
| `RAGFORGE_API_TOKEN` | `ragforge serve` | require this bearer token on `/v1` routes |
| `RAGFORGE_SERVE_CONCURRENCY` | `ragforge serve` | concurrent queries (default 2) |
| `RAGFORGE_SERVE_MAX_WAITING` | `ragforge serve` | requests allowed to wait (default 8) |
| `RAGFORGE_SERVE_TIMEOUT` | `ragforge serve` | per-request timeout in seconds (default 120) |
| any name given in `api_key_env` | hosted providers, Qdrant | the secret itself |

## Command line

Every command accepts `--help`. Commands that print results accept `--json`.

| Command | Purpose |
|---|---|
| `ragforge --version` | print the version |
| `ragforge doctor [-c CONFIG] [--json]` | report Python, platform, memory, disk, installed extras and tools on PATH; changes nothing |
| `ragforge init -d DIR [--force]` | copy the demo corpus, questions and a config template into `DIR` |
| `ragforge ingest -c CONFIG -i PATH... [--prune] [--json]` | add or update files and directories; `--prune` deletes indexed documents that disappeared from the given directories |
| `ragforge ask -c CONFIG "QUESTION" [-s STRATEGY] [--show-evidence] [--trace] [--json]` | answer with citations |
| `ragforge retrieve -c CONFIG "QUESTION" [-r bm25\|dense\|hybrid \| -s STRATEGY] [-k N] [--json]` | passages only, no generation |
| `ragforge strategies list [--json]` | registered strategies and their model-call steps |
| `ragforge index info -c CONFIG [--json]` | manifest: counts, embedding and chunking identity, content version |
| `ragforge index documents -c CONFIG [--json]` | indexed documents with ids and hashes |
| `ragforge index delete -c CONFIG ID...` | delete documents and their chunks and vectors |
| `ragforge index rebuild -c CONFIG` | rebuild search indexes from the store without re-embedding |
| `ragforge data list` / `ragforge data fetch NAME [--data-dir DIR]` | show or download a pinned public dataset (the only command that downloads data) |
| `ragforge benchmark run -c BENCH [-o DIR] [--resume] [--no-report] [--json]` | run a benchmark configuration |
| `ragforge benchmark report -r DIR [--json]` | regenerate the report from raw records |
| `ragforge benchmark compare --runs A B [...] [-o FILE]` | compare runs |
| `ragforge serve -c CONFIG [--host H] [--port P]` | HTTP API (needs the `serve` extra) |

### Exit codes

| Code | Meaning |
|---|---|
| 0 | success (an abstention is a successful outcome) |
| 1 | the operation failed: a typed RAGForge error, or an answer with status `error` |
| 2 | invalid command line or configuration |
| 3 | completed with partial failures (some files not ingested, some ids unknown, some benchmark queries failed) |
| 130 | interrupted |

### PowerShell notes

- Quote questions with double quotes as in the examples; they work unchanged.
- Set variables with `$env:NAME = "value"` instead of `export NAME=value`.
- The CLI writes UTF-8 regardless of the console code page. If characters
  look wrong in an old console, run `chcp 65001` or use Windows Terminal.
