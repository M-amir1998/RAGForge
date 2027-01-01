# Handoff notes

What a maintainer needs in order to continue. Updated after every milestone.

## Set up

```bash
uv venv .venv --python 3.12            # or: python3.12 -m venv .venv
uv pip install -c constraints/dev.txt -e ".[dev,serve,pdf,qdrant,telemetry,eval]"
.venv/Scripts/python scripts/ci.py all     # Linux/macOS: .venv/bin/python
```

`scripts/ci.py --list` shows the stages. `all` runs lint, types, tests,
hygiene scan, build, packaging tests and the benchmark smoke test. The audit
stage is separate because it needs the network.

For real embeddings add `uv pip install -e ".[embeddings]"` (about 1 GB with
PyTorch) and run `pytest -m real_model`.

## Layout

- `src/ragforge/contracts` - models, protocols, errors, run context.
- `src/ragforge/{ingestion,chunking,embedding,indexing,retrieval}` - data path.
- `src/ragforge/generation` - providers and prompts; `grounding` - citation
  integrity, support heuristics, grading, injection scanner.
- `src/ragforge/graph` - evidence graph.
- `src/ragforge/strategies` - control flows; `orchestration` - toolbox
  (budget and trace accounting) and `RAGPipeline`.
- `src/ragforge/evaluation` - datasets, metrics, runner, reports, charts.
- `src/ragforge/{serving,telemetry}` - optional runtime.
- `src/ragforge/resources/demo` - bundled corpus and questions.
- `tests/{unit,contract,integration,e2e,regression,packaging}` - offline by
  default (`regression` holds one test per defect found so far); a
  fixture in `tests/conftest.py` fails any test that opens a non-loopback
  connection.
- `configs/benchmarks` - benchmark configurations; `configs/strategies` -
  one ready-to-use preset per strategy.
- `benchmarks/results` - committed runs; `benchmarks/recordings` - recorded
  model responses; `benchmarks/scripts` - replay batching helper.
- `docs/` - guides, architecture, ADRs, references.

## How the real-LLM benchmark was produced

No language model can be called from Python on the development machine (no
Ollama, no API key). Answers for the HotpotQA run therefore come from Claude
models answering queued prompts outside the pipeline:

1. `ragforge benchmark run --config configs/benchmarks/hotpotqa-strategies.yaml --output <run>`
   queues unseen prompts in `benchmarks/recordings/<name>.pending.jsonl`.
2. `python benchmarks/scripts/replay_batches.py split <recording> --work benchmarks/work/<name>`
3. Each batch was answered by a Claude Code subagent that was instructed to
   read only its batch file and write only its answers file. This was an
   instruction, not a sandbox: the subagents were general-purpose agents
   with all tools. The harness reported two or three tool calls per
   subagent, consistent with one read and one write.
4. `python benchmarks/scripts/replay_batches.py merge ...`, then
   `ragforge benchmark run ... --resume`. Repeat until nothing is pending.

The recordings are committed, the pending files are not (they contain
retrieved Wikipedia passages). Replaying needs the same corpus, embedding
model and code, otherwise prompts differ and the keys miss.

## Known limitations

Correctness and quality:

- The hashing embedder and the extractive generator are deterministic demo
  components, labelled `kind: test`.
- Lexical support and grading heuristics cannot detect negation or
  paraphrase. Their documented failure cases are tests
  (`test_lexical_support_known_blind_spot_negation`,
  `test_lexical_grader_documented_failure_modes`).
- The injection filter is an English regular-expression heuristic
  (`test_injection_scanner_is_a_heuristic_with_known_gaps`).
- The rule decomposer handles two question shapes only; on HotpotQA it rarely
  fires, which is why the benchmark uses model decomposition.
- Entity extraction for the graph is rule based: string-equality merging,
  lower-case entities missed.
- Text analysis (stopwords, stemming) is English-oriented.

Scale:

- BM25 postings, the dense matrix and the graph are in memory and rebuilt on
  open; start-up time and memory grow linearly with the corpus.
- Embedding on this CPU runs at about 8 documents per second for
  abstract-sized texts, and it is over 90% of ingestion time with a real
  model.
- With `chunk_tokens: 200` (regex tokens), 20% of SciFact chunks exceed the
  256 word pieces `all-MiniLM-L6-v2` accepts and are truncated for the dense
  vector. Use a smaller chunk size or `chunking.tokenizer: hf:<model>` to
  size chunks in model tokens.
- The HTTP service is single-process and was not load-tested.

Not verified (see status.md): Linux/macOS, Jenkins execution, Docker,
Ollama, Transformers generation, hosted endpoints, a Qdrant server.

Deferred: Neo4j adapter, LLM-based graph extraction with a persistent cache,
streaming, judge-model faithfulness metrics, additional hosted providers,
MkDocs site, Grafana dashboard.

## Decisions that need the owner

1. **Publication.** Nothing was uploaded to PyPI and no tag or GitHub
   release was created. The order is: rehearse on TestPyPI, then release.

   *Rehearsal on TestPyPI* (the development version, no tag, no version
   change):

   - TestPyPI accounts are separate from PyPI accounts. Create one with
     two-factor authentication and an API token. The first upload of a new
     project needs an account-wide token; replace it with a project-scoped
     token afterwards.
   - Keep the token out of the repository, the shell history and any chat.
     Put it in `%USERPROFILE%\.pypirc` (`~/.pypirc` elsewhere):

     ```ini
     [testpypi]
     username = __token__
     password = <the token>
     ```

   - From a clean tree: `python scripts/ci.py all`, then
     `python -m twine upload --non-interactive --repository testpypi dist/*`.
     A file name can never be uploaded twice, also not after deleting it, so
     a second attempt needs a new version (`0.1.0.dev1`).
   - Check the page at `https://test.pypi.org/project/ragforge-amir/`, then
     install in a fresh environment. TestPyPI hosts unrelated uploads under
     the names of real packages, so take the dependencies from PyPI and only
     this package from TestPyPI:

     ```console
     pip install "numpy>=1.26" "pydantic>=2.6,<3" "PyYAML>=6.0"
     pip install --no-deps -i https://test.pypi.org/simple/ ragforge-amir==0.1.0.dev0
     ragforge init -d demo
     ```

   *Release `0.1.0` on PyPI* (needs a separate owner decision): set
   `__version__ = "0.1.0"` in `src/ragforge/_version.py`, add a `## [0.1.0]`
   section to `CHANGELOG.md`, commit, `python scripts/ci.py all`,
   `git tag v0.1.0`, `python scripts/check_release.py` (it refuses
   development versions and untagged commits by design),
   `python -m twine upload dist/*`. Then test `pip install ragforge-amir` in
   a clean environment and update the README install section.
2. **Distribution name.** `ragforge-amir` was free on PyPI on 2027-01-01 and
   is not reserved. Another name needs a change in `pyproject.toml`, the
   error message in `MissingExtraError` and the docs.
3. **Commit e-mail.** Commits use the globally configured Git e-mail, the
   same one the owner's other public repositories use. The initial commit
   made on GitHub used the `users.noreply.github.com` address.
4. **Running generation backends for real.** Needs Ollama or an API key; the
   commands are in `docs/guides/getting-started.md`.
5. **Jenkins.** Point a job at the `Jenkinsfile`; the agent needs Git and
   Python 3.11 or 3.12. The release stage needs a `pypi-token` credential.
