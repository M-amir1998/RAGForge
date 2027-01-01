# HTTP service guide

`ragforge serve` exposes one opened index over HTTP. It is optional: the
library and CLI do not need it.

```bash
pip install "ragforge-amir[serve,telemetry]"
ragforge ingest --config demo/ragforge.yaml --input demo/documents   # index first
ragforge serve --config demo/ragforge.yaml                           # 127.0.0.1:8000
```

## Endpoints

| Method and path | Purpose | Auth |
|---|---|---|
| `GET /healthz` | liveness: the process is up; touches nothing else | none |
| `GET /readyz` | readiness: index open and compatible; reports index and generator identity and in-flight count. 503 when not ready. | none |
| `POST /v1/query` | answer a question | bearer token if configured |
| `GET /v1/strategies` | registered strategies | bearer token if configured |
| `GET /v1/openapi.json`, `GET /v1/docs` | OpenAPI 3 schema and interactive docs | none |
| `GET /metrics` | Prometheus metrics (when the `telemetry` extra is installed) | none |

There is no ingestion, deletion or administration endpoint. Indexing is done
by the operator with the CLI or the Python API.

### Query

```bash
curl -s -X POST http://127.0.0.1:8000/v1/query \
  -H 'Content-Type: application/json' \
  -H 'X-Request-ID: demo-1' \
  -d '{"question": "How often is a full backup of the Ledger database taken?",
       "strategy": "hybrid", "include_evidence": false, "include_trace": false}'
```

```python
import json, urllib.request

request = urllib.request.Request(
    "http://127.0.0.1:8000/v1/query",
    data=json.dumps({"question": "Who leads Team Vega?"}).encode(),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(request, timeout=130) as response:
    body = json.load(response)
print(body["status"], body["answer"], [c["source"] for c in body["citations"]])
```

Request fields: `question` (required), `strategy`, `params`,
`include_evidence`, `include_trace`. Unknown fields are rejected.

Response fields: `request_id`, `run_id`, `question`, `answer`, `status`,
`reason`, `strategy`, `termination`, `grounded`, `citations` (label,
document id, chunk id, source, character span, heading path, quote),
`quality`, `usage`, `latency_ms`, `index_version`, and on request `evidence`
and `trace`.

An abstention is a normal `200` response with `"status": "abstained"`.

### Errors

Every error has the same shape and carries the request id, which is also in
the `X-Request-ID` response header:

```json
{"error": {"code": "invalid_request", "message": "question: ...", "request_id": "..."}}
```

| Status | `code` | When |
|---|---|---|
| 400 | `invalid_request` | empty or over-long question, unknown strategy, bad strategy parameters |
| 401 | `unauthorized` | token required and missing or wrong |
| 404 / 405 | `not_found` / `method_not_allowed` | |
| 413 | `payload_too_large` | body larger than the limit (64 kB by default) |
| 422 | `invalid_request` | body does not match the schema |
| 500 | `internal_error`, `query_failed` | unexpected failure (details only in the server log) |
| 502 | `provider_error` | the generation provider failed |
| 503 | `overloaded`, `not_ready` | too many requests in progress; index not ready |
| 504 | `timeout` | the query exceeded the request timeout and was cancelled |

## Concurrency, timeouts and shutdown

- Queries run in a fixed pool of `RAGFORGE_SERVE_CONCURRENCY` threads
  (default 2), so CPU-bound retrieval and model inference never block the
  event loop. Health checks stay responsive while queries run.
- At most `RAGFORGE_SERVE_MAX_WAITING` further requests (default 8) may wait
  for a thread. Anything beyond that gets `503 overloaded` immediately.
- A request that exceeds `RAGFORGE_SERVE_TIMEOUT` seconds (default 120) gets
  `504`. Its run is cancelled cooperatively: it stops at the next budget
  check. A model call that is already in flight finishes first, bounded by
  `generation.timeout_seconds`, and the request keeps occupying its slot
  until then, so timed-out requests cannot exceed the concurrency limit.
- On shutdown the service stops accepting work, lets running queries finish
  and then closes the pipeline.
- Use one worker process. Every worker would load its own copy of the models
  and in-memory indexes. Scale up by giving the one process more threads, not
  by adding workers, unless you have measured memory for it.

Why threads: the heavy parts (NumPy, PyTorch, HTTP calls to a model server)
release the interpreter lock, and a single shared pipeline avoids duplicating
model weights. The pure-Python parts (BM25 scoring, graph traversal) do hold
the lock, so throughput does not scale linearly with threads. No load test
has been run; measure with your own corpus and model before relying on a
concurrency setting.

## Security

Read [SECURITY.md](../../SECURITY.md) first. For the service specifically:

- **Loopback by default.** `ragforge serve` binds to `127.0.0.1`. Binding
  elsewhere prints a warning.
- **No TLS.** To reach the service from other machines, put a reverse proxy
  in front of it that terminates TLS and authenticates users.
- **Authentication is minimal.** Setting `RAGFORGE_API_TOKEN` requires
  `Authorization: Bearer <token>` on `/v1` routes (constant-time comparison).
  It is a single shared secret: no users, roles, rotation or rate limiting.
  Health, readiness and metrics endpoints are unauthenticated; do not expose
  them publicly.
- **No multi-tenancy.** Every caller can query the whole index.
- **Traces.** `include_trace` returns retrieval details (chunk ids, scores);
  the service can be built with traces disabled (`ServiceSettings.allow_trace`).
- **Request ids** supplied by clients are accepted only if they match
  `[A-Za-z0-9._-]{1,64}`; otherwise a new one is generated.
- Answers over untrusted documents are untrusted output. See the prompt
  injection section of the security policy.

## Monitoring

With the `telemetry` extra, `GET /metrics` exposes:

| Metric | Type | Labels |
|---|---|---|
| `ragforge_queries_total` | counter | `strategy`, `status` |
| `ragforge_query_duration_seconds` | histogram | `strategy` |
| `ragforge_component_duration_seconds` | histogram | `component` (retrieval, reranking, context, generation) |
| `ragforge_llm_calls_total`, `ragforge_retrieval_calls_total` | counter | `strategy` |
| `ragforge_tokens_total` | counter | `kind` (prompt, completion) |

Labels come from small fixed sets; no query text or id is ever a label.
Token counts are provider-reported when available and estimates otherwise.

Logs are JSON lines on stderr with one line per finished query (request id,
run id, strategy, status, latency). Question text, prompts and document text
are not logged. OpenTelemetry spans can be produced from finished runs with
`ragforge.telemetry.otel.OpenTelemetryExporter` when embedding the app
yourself (`create_app(pipeline, observers=(exporter.observe,))`).

No Grafana dashboard is shipped: none was validated against real exported
metrics.

## Embedding the app

```python
from ragforge import PipelineConfig, RAGPipeline
from ragforge.serving.app import ServiceSettings, create_app

pipeline = RAGPipeline.open(PipelineConfig.from_file("ragforge.yaml"))
app = create_app(pipeline, ServiceSettings(max_concurrency=2, request_timeout=60))
# run with any ASGI server, e.g.  uvicorn module:app --workers 1
```

## Containers

`deploy/` contains a Dockerfile and a compose file with optional Qdrant and
Prometheus profiles. They were written but **not executed** (no Docker daemon
on the development machine); see `deploy/README.md` for how to validate them.

## Known limitations

- Single process, single index, no high availability.
- No per-user authentication, authorization or rate limiting.
- Not load-tested.
- The in-memory indexes are rebuilt on every start; start-up time grows with
  the corpus.
- Changing the index requires a restart of the service (ingest with the CLI
  while the service is stopped, or run ingestion against a copy).
