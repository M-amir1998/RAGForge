# Deployment files

| File | Purpose | Validated |
|---|---|---|
| `Dockerfile` | Non-root image of the HTTP service (multi-stage, wheel install) | **No.** Docker was not running on the development machine. |
| `docker-compose.yml` | Service plus optional `qdrant` and `metrics` profiles, loopback ports, memory limits | **No**, same reason. |
| `prometheus.yml` | Scrape config for the `metrics` profile | **No.** |

What *is* tested in the repository's test suite, without Docker:

- the HTTP application (`tests/integration/test_serving.py`), including
  health, readiness, limits, authentication, timeouts and `/metrics`;
- the Qdrant backend against Qdrant's embedded local mode
  (`tests/integration/test_qdrant.py`).

To validate the container setup on a machine with Docker:

```bash
ragforge init --directory demo
ragforge ingest --config demo/ragforge.yaml --input demo/documents
docker compose -f deploy/docker-compose.yml up --build ragforge
curl -s http://127.0.0.1:8000/readyz
curl -s -X POST http://127.0.0.1:8000/v1/query \
     -H 'Content-Type: application/json' \
     -d '{"question": "How often is a full backup of the Ledger database taken?"}'
docker compose -f deploy/docker-compose.yml down
```

The image versions of Qdrant and Prometheus in the compose file are examples
and were not pulled; check for current releases before use.

See `docs/guides/serving.md` for the security notes (no TLS, single process,
query-only) that apply to any deployment.
