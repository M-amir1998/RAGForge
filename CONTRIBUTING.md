# Contributing

Thanks for considering a contribution. This project aims to stay small enough
to read end to end, so changes should come with tests and a clear reason.

## Set up

Python 3.11 or 3.12.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -c constraints/dev.txt -e ".[dev,serve,pdf,qdrant,telemetry,eval]"
```

With [uv](https://docs.astral.sh/uv/):

```bash
uv venv .venv --python 3.12
uv pip install -c constraints/dev.txt -e ".[dev,serve,pdf,qdrant,telemetry,eval]"
```

## Checks

The same runner is used locally and by Jenkins:

```bash
python scripts/ci.py lint types test      # fast loop
python scripts/ci.py all                  # everything a merge needs
python scripts/ci.py --list               # what each stage does
```

- `lint`: Ruff format check and lint.
- `types`: mypy in strict mode over `src/ragforge`.
- `test`: the offline suite with coverage. A fixture fails any test that opens
  a non-loopback network connection.
- `secrets`: repository hygiene scan (credentials, machine paths, large files).
- `build`, `package`: wheel and sdist, installed into clean environments.
- `bench`: benchmark smoke test on the bundled fixture.

Opt-in tests are selected by marker and are never part of `all`:

```bash
pytest -m real_model      # loads real embedding checkpoints (downloads them)
pytest -m ollama          # needs a running Ollama server
pytest -m qdrant_server   # needs a running Qdrant server
```

This project does not use GitHub Actions. Please do not add workflow files.

## Guidelines

- Keep the core dependency-light. New third-party packages belong in an
  optional extra and must be imported lazily, with a `MissingExtraError` that
  names the extra.
- No network access, model loading or logging configuration at import time.
- Public behaviour needs a test that would fail without the change. Prefer
  deterministic fakes (`tests/helpers.py`) over mocks of internals.
- New implementations of an existing protocol must be added to the contract
  tests in `tests/contract`.
- Never commit datasets, model weights, indexes, run directories or secrets.
  `python scripts/ci.py secrets` checks the common cases.
- Benchmark numbers in documentation must come from a committed run under
  `benchmarks/results/` with its manifest.
- Use conventional commit subjects (`feat(scope): ...`, `fix: ...`,
  `docs: ...`) and keep commits focused.

## Adding a component

Components are registered by name in `ragforge.registry`. See
`docs/guides/extending.md` for a worked example of a custom retriever and a
custom strategy. A strategy must be bounded by the `RunContext` budgets,
record its decisions as trace events, and come with a control-flow test, an
end-to-end test on the demo corpus and an unanswerable-question test.

## Architecture decisions

Decisions that shape the code are recorded in `docs/adr/`. Propose a new ADR
in the same pull request when a change contradicts or extends one.
