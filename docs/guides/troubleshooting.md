# Troubleshooting

Start with `ragforge doctor`: it prints the Python version, platform, free
memory and disk, which extras are installed and which external tools are on
the PATH. It changes nothing.

## Installation

**`pip install ragforge` installed something else.** The PyPI name `ragforge`
belongs to an unrelated project. Uninstall it (`pip uninstall ragforge`) and
install this project from a wheel or from Git; the distribution is named
`ragforge-amir`. The two cannot share an environment because both provide a
top-level `ragforge` package.

**"Python 3.x is outside the tested range".** Tests run on 3.11 and 3.12.
Other versions may work but are not verified. On Windows with several
interpreters: `py -3.12 -m venv .venv`.

**`MissingExtraError: ... pip install "ragforge-amir[...]"`.** The component
you configured needs an optional dependency. Install the named extra. In
PowerShell keep the double quotes around the requirement.

**PyTorch download is large.** The `embeddings` and `local-llm` extras pull
PyTorch (about 1 GB installed on Windows). The core package does not need it.

## Windows

- **Garbled characters in the console.** Output is UTF-8. Use Windows
  Terminal, or run `chcp 65001` first in the classic console.
- **"database is locked" / cannot delete the index directory.** Another
  process (or an unclosed `RAGPipeline`) still has `store.sqlite3` open. Use
  `with RAGPipeline.from_config(...)` or call `close()`.
- **Hugging Face symlink warning.** Harmless; the cache falls back to copies.
  Set `HF_HUB_DISABLE_SYMLINKS_WARNING=1` to silence it.
- **Long paths.** Keep index and data directories near the drive root if you
  hit the 260-character limit.
- **Line endings.** The repository forces LF (`.gitattributes`). Editing the
  bundled demo documents with CRLF changes their content hashes.

## Indexing

**`IndexCompatibilityError: the index was built with a different embedding
model / different chunking settings`.** The index and the configuration
disagree. Either restore the original settings or build a new index in a
different `index.path`. There is no in-place migration.

**`IndexStateError: no index found`.** `ask`, `retrieve`, `serve` and the
`index` commands open an existing index. Run `ragforge ingest` first, and
check that `index.path` is what you expect: relative paths are resolved
against the directory of the config file, not the current directory.

**Files are missing from the index.** Look at the ingest report (exit code 3
means some inputs failed). Common reasons: unsupported suffix, invalid UTF-8,
file larger than `limits.max_file_bytes`, hidden file or directory, empty
document, PDF without a text layer.

**Stale content after editing files.** Re-run `ragforge ingest`; changed
files are replaced, unchanged ones skipped. Add `--prune` to remove documents
whose files were deleted.

**"The manifest was out of date and was recomputed".** A previous write was
interrupted after a document was committed. The store is consistent; nothing
else needs doing.

**Opening is slow or memory is high.** Search indexes are rebuilt in memory
on every open and grow linearly with the corpus. Lower `limits.max_chunks`,
disable `graph.enabled`, or move vectors to Qdrant.

## Retrieval and answers

**Dense results look lexical.** The default `hashing` embedder is a test
component. Configure `sentence-transformers` for semantic retrieval.

**Answers just copy a sentence.** The default `extractive` generator is a
test component. Configure a real generation provider.

**Everything is `[abstained]`.** The generator replied
`INSUFFICIENT_EVIDENCE`, or a strategy judged retrieval insufficient. Check
the evidence with `--show-evidence` and the decisions with `--trace`.

**Status `partial`, reason `answer_without_citations`.** The model answered
without `[E1]`-style markers. Small models do this often; try a stronger
model or a lower temperature. The answer is returned but not marked grounded.

**A relevant passage is missing from the context.** It may have been dropped
as redundant, over budget, or by the injection filter: the `assemble` trace
event lists dropped chunk ids with reasons. Adjust `context.*`.

**`budget_exhausted:...`.** A run hit `budget.*`. Raise the limit or choose a
cheaper strategy or parameter set.

## Models

**First use hangs.** The first use of a model downloads it. Run once with
network access; later runs work offline (`HF_HUB_OFFLINE=1` enforces that).

**Out of memory while embedding.** Lower `embedding.batch_size` and
`embedding.threads`; close other applications. `all-MiniLM-L6-v2` needed
about 0.6 GB on the development laptop.

**Ollama: "has no model named ..."**. RAGForge does not pull models. Run the
`ollama pull` command shown in the message. "cannot reach provider" means the
server is not running or `base_url` is wrong.

**Hosted endpoint: "environment variable ... is not set"**. Export the
variable named in `generation.api_key_env`.

## Benchmarks

**"dataset ... not found ... ragforge data fetch"**. Datasets are never
downloaded implicitly. Run the command shown.

**Checksum mismatch after a fetch.** Delete the file and fetch again. If it
still differs, the upstream file changed; do not use it for comparison with
committed results.

**"already contains a run".** Runs are never overwritten. Use another
`--output`, or `--resume` to continue.

**"cannot resume: the benchmark configuration has changed".** Resuming is
only allowed with the identical configuration and dataset. Start a new run.

**Replay run shows `ReplayMissError` for every query.** That is the first
round of an out-of-process model run. Answer the pending prompts and resume;
see [benchmarking.md](benchmarking.md).

**Results differ slightly from a committed run.** Another CPU or BLAS build
can reorder near-ties in dense retrieval. Compare the manifests: Git commit,
dataset hash, model revisions and package versions.

## Docker

The files in `deploy/` have not been validated by the author. If the service
container is killed, raise `mem_limit` (real embedding models need roughly
1 GB on top of the index). Start one optional profile at a time on a 16 GB
machine.
