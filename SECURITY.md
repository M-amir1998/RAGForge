# Security policy

## Reporting a vulnerability

Please report security problems privately through GitHub's "Report a
vulnerability" form on the repository (Security tab), not in a public issue.
Include a description, affected version or commit, and a minimal
reproduction. This is a personal open-source project maintained on a
best-effort basis; there is no guaranteed response time.

## Supported versions

Only the latest commit on `main` is maintained. The project is pre-1.0.

## Security model

RAGForge is a library and a local tool. It is designed for a single trusted
operator who controls the configuration and the documents being indexed.
It is **not** hardened for hostile multi-tenant use.

What the code does to limit risk:

- **No implicit network access.** Importing the package, building a pipeline
  with the default components and running the offline demo make no network
  requests. Datasets are downloaded only by `ragforge data fetch`, from pinned
  URLs, with checksum verification and a size limit. Models are downloaded
  only when a model-backed provider is configured.
- **No code execution from configuration.** Components are selected by name
  from a registry. Configuration and HTTP requests cannot name a module or
  class to import. YAML is parsed with `yaml.safe_load`. Nothing is
  unpickled; indexes are SQLite and JSON.
- **Bounded inputs.** File size, document count, chunk count, query length,
  answer length, retrieval depth, graph fan-out, model calls, tool calls,
  prompt tokens and wall time all have configurable hard limits.
- **Local file access only for the operator.** File ingestion is a CLI and
  Python API feature. The HTTP service has no endpoint that reads a path or
  URL supplied by a client. URL ingestion is not implemented.
- **Path safety.** Directory ingestion skips hidden files and refuses
  symlinks that resolve outside the input directory. Dataset archives are
  checked for path traversal before extraction.
- **Secrets.** API keys are read from environment variables named in the
  configuration, never from the configuration file, and are not included in
  logs, traces, `repr()` output or error messages.
- **Private traces by default.** Traces and benchmark records contain
  identifiers, counts and timings. Query text, prompts and document text are
  recorded only when `privacy.record_content` is enabled.
- **Agent tools are read-only.** The agentic strategy can only call a fixed
  list of tools that read the local index. There is no shell, file, SQL, web,
  e-mail or payment tool.

## Prompt injection

Retrieved documents are untrusted. RAGForge mitigates, but cannot prevent,
prompt injection:

- the system prompt tells the model that evidence is data and must not be
  obeyed, and evidence is wrapped in explicit delimiters;
- passages matching a small set of instruction-like patterns are dropped
  from the context by default (`context.injection_filter`);
- citations are validated mechanically, and an answer without valid
  citations is never reported as grounded.

These measures are heuristics. A paraphrased or non-English injection passes
the filter, and a capable attacker who can place text in the corpus can still
influence answers. Do not connect RAGForge answers to actions with side
effects without human review. Treat answers over untrusted corpora as
untrusted.

## Data handling

- The index directory contains the full text of all ingested documents (as
  chunks) and their embeddings, unencrypted. Protect it like the source
  documents. Deleting a document removes its chunks and vectors from the
  store; SQLite may retain freed pages until the file is vacuumed or deleted.
- The query-embedding cache lives in process memory only.
- Replay recordings hold model outputs; pending files hold full prompts,
  including retrieved passages.
- Using a hosted generation provider sends questions and retrieved passages
  to that provider. This happens only when such a provider is configured.

## Dependency vulnerabilities

`python scripts/ci.py audit` runs `pip-audit` against the installed
environment. Last run: 2027-01-01, development environment with all extras
except `neo4j` (including PyTorch and sentence-transformers): "No known
vulnerabilities found". The audit needs network access and is a separate,
optional CI stage; re-run it before relying on this statement.
