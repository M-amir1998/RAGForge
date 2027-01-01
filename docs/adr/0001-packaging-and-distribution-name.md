# ADR 0001: Packaging and distribution name

Status: accepted (2027-01-01)

## Context

The project needs a standard, installable Python package. On 2027-01-01 the
name `ragforge` on PyPI was already taken by an unrelated project ("RagForge",
a library built around Vertex AI, OpenAI and ChromaDB). `ragforge-amir` was
not registered.

## Decision

- Distribution name: **`ragforge-amir`**. Import name: **`ragforge`**.
- Build backend: Hatchling (PEP 517), `src/` layout, `py.typed`, wheel and
  sdist, console script `ragforge`.
- One version source: `src/ragforge/_version.py`, read by Hatchling.
- Minimal core dependencies (`numpy`, `pydantic`, `PyYAML`). Everything else
  is an extra: `embeddings`, `local-llm`, `pdf`, `qdrant`, `neo4j`, `serve`,
  `telemetry`, `eval`, plus the bundles `cpu` and `dev`.
- Supported Python: 3.11 and 3.12 (the versions tests are run on).
- Reproducible contributor and CI environments use `constraints/dev.txt`
  (generated with `uv pip compile --universal`); `pyproject.toml` keeps
  ranges for downstream users.

## Consequences

- Documentation must never say `pip install ragforge`: that installs someone
  else's package. Until the owner publishes, the only valid commands install
  a local wheel or a Git URL.
- Because the import name equals another distribution's import name, both
  cannot be installed in the same environment. This is documented in the
  README.
- Ollama and OpenAI-compatible backends need no extra: they use a small
  standard-library HTTP transport.
