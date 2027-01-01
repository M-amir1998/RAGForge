# ADR 0009: Privacy and telemetry

Status: accepted (2027-01-01)

## Decision

- **No analytics.** RAGForge collects nothing and sends nothing anywhere on
  its own. There is no usage tracking of any kind.
- **No implicit network access.** The default configuration makes no network
  request. Network use happens only for what the user configured (a model
  hub download, a model server, a hosted endpoint, a Qdrant server) or
  explicitly commanded (`ragforge data fetch`).
- **Content stays out of logs and traces by default.** Trace events and log
  records carry identifiers, counts, scores, statuses and timings.
  `privacy.record_content: true` adds query text, prompts and model output to
  traces; it is off by default and meant for debugging on non-sensitive data.
- **Secrets come from the environment.** Configuration names the variable,
  never the value. Keys are not placed in `repr`, logs, traces or errors. The
  optional JSON log formatter additionally masks strings that look like
  credentials.
- **Metrics have bounded labels** (strategy, status, component, token kind).
  No query text, query id or user identifier is a label.
- **The index is plain data on disk.** It contains document text and
  embeddings, unencrypted, and is as sensitive as the source documents.
  Deletion removes rows; certain removal from disk requires rebuilding the
  index (SQLite may keep freed pages).
- **Caches.** The only cache of user input is the in-memory LRU of query
  embeddings. It can be disabled or cleared and is never written to disk.
- **Benchmark artifacts.** Raw records contain questions' ids, generated
  answers and document ids, not corpus text. Replay pending files contain
  full prompts and are kept out of version control.
- **Hosted providers.** Selecting one sends questions and retrieved passages
  to it. That is stated in the provider's documentation and configuration
  comments, and it is never a default.

## Consequences

- Debugging a bad answer from default logs alone is limited to ids and
  decisions; reproduce it locally with `--trace --show-evidence`, or enable
  `record_content` deliberately.
- There is no built-in access control on an index directory; use file-system
  permissions.
