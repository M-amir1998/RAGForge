# Project status

Updated after every milestone. Every number here comes from a command that
was actually run on the date given next to it.

## Environment used for development

- Windows 11, Intel i5-1335U (10 cores / 12 threads), 16 GB RAM, no GPU.
- Python 3.12.13 in a project-local virtual environment (`.venv`, created
  with `uv venv --python 3.12`). The machine's default Python 3.14 was not
  used and not modified. Python 3.11.15 was used for a second test run.
- Not available on this machine: a running Docker daemon, Ollama, Jenkins,
  any LLM API key. Nothing was installed or started to change that.

## Decisions taken at the start

| Topic | Decision |
|---|---|
| Distribution name | `ragforge-amir` (the PyPI name `ragforge` belongs to another project); import name `ragforge` |
| License | MIT (already present in the repository) |
| Local models | Generation models are not run on this laptop. The Ollama, Transformers and OpenAI-compatible backends are implemented and tested with fake transports and loaders. Real-LLM answer evaluation uses recorded responses of Claude models answered outside the pipeline (replay generator). The small CPU embedding and cross-encoder models *are* run locally: measured peak process memory 830 MB. This reading of the owner's instruction ("unit-test local models without running them on my laptop") is the author's interpretation and can be overruled. |
| CI | Jenkins (`Jenkinsfile`) calling `scripts/ci.py`; no GitHub Actions workflows |

## Milestones

| Milestone | State | Notes |
|---|---|---|
| M0 Audit/setup | done | |
| M1 Package and contracts | done | typed models, protocols, config schema, CLI |
| M2 Ingestion/storage | done | text/Markdown/HTML/PDF loaders, 4 chunkers, SQLite store, upsert/delete/prune |
| M3 Baseline retrieval | done | BM25, exact dense, hashing test embedder, sentence-transformers adapter |
| M4 Hybrid/advanced retrieval | done | RRF, lexical/MMR/cross-encoder rerankers, rewriting, context assembly |
| M5 Grounded generation | done | extractive demo, Ollama, OpenAI-compatible, Transformers, replay; citations; abstention; budgets |
| M6 Graph strategy | done | rule-based extraction, bounded traversal, ablation switch. Deferred: LLM extraction, Neo4j |
| M7 Corrective/self/adaptive | done | |
| M8 Agentic/multi-hop | done | all nine strategies plus a BM25 baseline run end to end offline |
| M9 Evaluation harness | done | metrics, dataset adapters, checksummed fetch, resumable runner, reports, comparison |
| M10 Real CPU benchmark | done | SciFact retrieval with real embeddings; HotpotQA answers for all nine strategies with recorded Claude responses |
| M11 Optional backends/service | Qdrant (embedded mode) and FastAPI service done and tested. Docker files written, not executed. Neo4j deferred. | |
| M12 Observability and hardening | done | JSON logging with redaction, Prometheus, OpenTelemetry, injection filter, adversarial fixtures, bounded concurrency |
| M13 Release candidate | packaging tests pass (wheel and sdist in clean environments, Git-URL install) | |
| M14 Delivery | see handoff.md | |

## Check results

Run on 2027-01-01 on the machine above.

| Check | Command | Result |
|---|---|---|
| Format and lint | `python scripts/ci.py lint` | passed |
| Types | `python scripts/ci.py types` (mypy strict, 91 source files) | passed on 3.12 and 3.11 |
| Tests, Python 3.12.13 | `python scripts/ci.py test` | 524 passed, 0 failed, 0 skipped; 8 opt-in tests deselected; line+branch coverage 95% |
| Tests, Python 3.11.15 | `python -m pytest` in a separate 3.11 environment | 524 passed, 0 failed, 0 skipped |
| Real-model tests | `pytest -m real_model` | 2 passed (pinned `all-MiniLM-L6-v2` and `ms-marco-MiniLM-L6-v2` checkpoints) |
| Packaging | `python scripts/ci.py build package` | wheel and sdist built, `twine check` passed, 6 packaging tests passed (metadata, archive contents, wheel install, sdist install, light extras, each in a clean environment outside the repository) |
| Git-URL install | `pip install "ragforge-amir @ git+https://github.com/M-amir1998/RAGForge.git"` in a fresh venv, then the README demo | worked (commits `4780f6d` and `c9c08d6`) |
| Wheel with `embeddings` extra | `pip install "dist/ragforge_amir-0.1.0.dev0-py3-none-any.whl[embeddings]"` in a fresh venv, then ingest and dense retrieval with the pinned MiniLM checkpoint | worked |
| Contributor install | `pip install -c constraints/dev.txt -e ".[dev,serve,pdf,qdrant,telemetry,eval]"` in a fresh venv, then lint, types, tests | installed; 523 passed |
| HTTP service as a process | `ragforge serve` on loopback with `RAGFORGE_API_TOKEN` set: `/healthz`, `/readyz`, 401 without token, query with token, `/metrics`, `examples/http_client.py`; stopped afterwards | worked |
| Repository hygiene | `python scripts/ci.py secrets` | passed |
| Benchmark smoke | `python scripts/ci.py bench` | passed |
| Dependency audit | `python scripts/ci.py audit` (pip-audit 2.10.1) | no known vulnerabilities found |
| Jenkins | - | **not executed** (not installed). The Jenkinsfile only calls `scripts/ci.py`, whose stages were run locally. |
| Linux / macOS | - | **not executed** |
| Docker build / compose | - | **not executed** (daemon not running) |
| Ollama, Transformers generation, hosted endpoint, Qdrant server, Neo4j | opt-in markers `ollama`, `hosted`, `qdrant_server`, `neo4j` | **not executed**; no such tests exist beyond fake-transport unit tests |

Opt-in tests that exist: `real_model` (2 tests, executed), `packaging`
(6 tests, executed). Markers `ollama`, `hosted`, `qdrant_server` and `neo4j`
are reserved and currently have no tests.

## Benchmarks

| Run | What | Where |
|---|---|---|
| `scifact-retrieval-20270101` | BEIR SciFact, full test split (300 queries, 5,183 documents), `all-MiniLM-L6-v2` on CPU, five systems | `benchmarks/results/scifact-retrieval-20270101/` |

| `hotpotqa-strategies-20270101` | 20 HotpotQA questions, nine strategies, Claude Haiku answers (replayed recording) | `benchmarks/results/hotpotqa-strategies-20270101/` |
| `hotpotqa-hybrid-sonnet-20270101`, `hotpotqa-hybrid-opus-20270101` | same questions, hybrid strategy, Claude Sonnet / Opus | `benchmarks/results/` |
| `demo-retrieval-quick-20270101`, `demo-strategies-20270101` | offline fixtures with test components | `benchmarks/results/` |

SciFact headline numbers (nDCG@10): BM25 0.667, dense 0.648, hybrid RRF 0.704,
hybrid + lexical reranker 0.652, hybrid + cross-encoder 0.712. Index build
620 s (8.4 documents/s), 35.8 MB on disk, peak process memory 830 MB.

HotpotQA headline numbers (share of answers containing the reference): naive
0.35, hybrid 0.40, advanced 0.45, graph 0.50, corrective 0.35, self-eval
0.40, adaptive 0.60, agentic 0.50, multi-hop 0.70. Only multi-hop and
adaptive differ from hybrid with a bootstrap interval excluding 0. Sonnet and
Opus on hybrid: 0.45 each. Model responses collected: 196 (Haiku) + 20
(Sonnet) + 20 (Opus), through 30 Claude Code subagent calls of roughly 50 to
65 thousand tokens each.

A pilot of the same benchmark before embeddings were batched across
documents indexed at 8.4 documents/s as well: batching made no measurable
difference on this corpus. Measured on 150 SciFact documents: ingestion
takes 1.1 s with the hashing embedder and 15.8 s with MiniLM, so the model
accounts for over 90% of indexing time. 1,858 of 9,276 SciFact chunks (20%)
exceed the model's 256 word-piece input and are truncated for the dense
vector.

The on/off ablation run (`hotpotqa-ablations-20270101`) replays entirely from
the Haiku recording with no additional model responses.

## Resource use on the development machine

| Item | Size |
|---|---|
| `.venv` with all extras including PyTorch | about 1.2 GB |
| Hugging Face checkpoints (2 models) | about 180 MB |
| Datasets and benchmark indexes in `.ragforge/` | 72 MB (SciFact, HotpotQA parquet, two cached indexes) |
| Run directories in `runs/` | 3.5 MB |
| Built artifacts in `dist/` | 0.5 MB |

No containers, services or system-level installs were created.
