# Project status

Updated after every milestone. Numbers here come from commands that were
actually run; see the date next to each.

## Environment used for development

- Windows 11, Intel i5-1335U (10 cores / 12 threads), 16 GB RAM, no GPU.
- Python 3.12.13 in a project-local virtual environment (`.venv`, created
  with `uv venv --python 3.12`). The machine's default Python 3.14 is not
  used and was not modified.
- Not available on this machine: a running Docker daemon, Ollama, Jenkins,
  any LLM API key. Nothing was installed or started to change that.

## Decisions taken at the start

| Topic | Decision |
|---|---|
| Distribution name | `ragforge-amir` (PyPI name `ragforge` belongs to another project); import name `ragforge` |
| License | MIT (already present in the repository) |
| Local models | Generation models are not run on this laptop. Ollama and local Transformers backends are implemented and unit-tested with mocked transports. Real-LLM evaluation uses recorded responses from Claude models answered out of process (replay generator). A small CPU embedding model is run locally only if measured memory allows. |
| CI | Jenkins (`Jenkinsfile`) calling `scripts/ci.py`; no GitHub Actions workflows |

## Milestones

| Milestone | State | Notes |
|---|---|---|
| M0 Audit/setup | done | see above |
| M1 Package and contracts | done | typed models, protocols, config schema, CLI skeleton |
| M2 Ingestion/storage | done | text/Markdown/HTML/PDF loaders, 4 chunkers, SQLite store, upsert/delete |
| M3 Baseline retrieval | done | BM25, exact dense, hashing test embedder, sentence-transformers adapter |
| M4 Hybrid/advanced retrieval | done | RRF, lexical/MMR/cross-encoder rerankers, rewriting, context assembly |
| M5 Grounded generation | done | extractive demo, Ollama, OpenAI-compatible, Transformers, replay; citations; abstention; budgets |
| M6 Graph strategy | done | rule-based entity/relation extraction, bounded traversal, `graph` strategy with ablation switch; LLM extraction and Neo4j deferred |
| M7 Corrective/self/adaptive | done | lexical and model graders, bounded correction loop, draft/check/revise/prune, logged routing |
| M8 Agentic/multi-hop | done | allowlisted read-only tools with rule and model planners; decomposition with bridging; all nine strategies (plus a BM25 baseline) run end to end offline |
| M9 Evaluation harness | done | metrics, dataset adapters (fixture, BEIR, HotpotQA distractor), checksummed fetch, runner with resume, Markdown/HTML/SVG report, run comparison |
| M10 Real CPU benchmark | pending | |
| M11 Optional backends/service | pending | |
| M12 Observability/hardening | pending | |
| M13 Release candidate | pending | |
| M14 Delivery | pending | |

## Latest check results

Run on 2027-01-01, Windows 11, Python 3.12.13:

| Check | Command | Result |
|---|---|---|
| Format and lint | `python scripts/ci.py lint` | passed |
| Types | `python scripts/ci.py types` (mypy strict) | passed |
| Tests | `python -m pytest -m "not packaging"` | see handoff.md |

Jenkins itself has not been executed: it is not installed on this machine.
The Jenkinsfile only calls `scripts/ci.py`, whose stages are run locally.
