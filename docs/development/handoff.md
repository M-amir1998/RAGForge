# Handoff notes

What a maintainer needs in order to continue. Updated after every milestone.

## Set up

```bash
uv venv .venv --python 3.12          # or: python3.12 -m venv .venv
uv pip install --python .venv/Scripts/python.exe -c constraints/dev.txt \
    -e ".[dev,serve,pdf,qdrant,telemetry,eval]"   # Linux/macOS: .venv/bin/python
.venv/Scripts/python scripts/ci.py lint types test
```

## Layout

- `src/ragforge/contracts` - models, protocols, errors, run context.
- `src/ragforge/{ingestion,chunking,embedding,indexing,retrieval}` - data path.
- `src/ragforge/generation` - providers and prompts; `grounding` - citation
  integrity, support heuristics, injection scanner.
- `src/ragforge/strategies` - RAG control flows; `orchestration` - toolbox
  (budget and trace accounting) and `RAGPipeline`.
- `src/ragforge/resources/demo` - bundled corpus and questions.
- `tests/{unit,contract,integration,e2e}` - offline by default; a fixture in
  `tests/conftest.py` fails any test that opens a non-loopback connection.

## Current state

See `status.md` for the milestone table. Work continues with M6 (graph).

## Known limitations so far

- The hashing embedder and the extractive generator are deterministic demo
  components. They are labelled `kind: test` everywhere they appear.
- The lexical support check cannot detect negation or paraphrase.
- The injection filter is an English regular-expression heuristic.
- Opening an index rebuilds BM25 postings in memory (linear in corpus size).
