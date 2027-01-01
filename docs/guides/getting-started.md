# Getting started

Four paths, from zero dependencies to real models. Commands are shown for a
POSIX shell; PowerShell differences are noted where they exist.

## 0. Install

RAGForge is not on PyPI yet. Install from a built wheel or from Git. The PyPI
project named `ragforge` is an unrelated package: do not `pip install ragforge`.

```bash
python -m venv .venv
source .venv/bin/activate            # PowerShell: .venv\Scripts\Activate.ps1

# from a local wheel (see "Building the wheel" below)
pip install dist/ragforge_amir-0.1.0.dev0-py3-none-any.whl

# or straight from the repository
pip install "ragforge-amir @ git+https://github.com/M-amir1998/RAGForge.git"
```

Python 3.11 and 3.12 are tested. Check the environment at any time:

```bash
ragforge doctor
```

### Optional extras

| Extra | Adds | Needed for |
|---|---|---|
| `embeddings` | sentence-transformers, PyTorch | real embedding and cross-encoder models, `hf:` tokenizers |
| `local-llm` | transformers, PyTorch | local Hugging Face generation |
| `pdf` | pypdf | PDF ingestion |
| `qdrant` | qdrant-client | Qdrant dense backend |
| `serve` | FastAPI, uvicorn | `ragforge serve` |
| `telemetry` | prometheus-client, OpenTelemetry | metrics and tracing adapters |
| `eval` | psutil, pyarrow | memory measurement, HotpotQA parquet file |
| `cpu` | `embeddings` + `pdf` + `eval` | a realistic CPU-only setup |

Ollama and OpenAI-compatible endpoints need no extra.

```bash
pip install "ragforge-amir[cpu] @ git+https://github.com/M-amir1998/RAGForge.git"
```

A component that needs a missing extra raises `MissingExtraError` naming it.

### Building the wheel

```bash
git clone https://github.com/M-amir1998/RAGForge.git && cd RAGForge
python -m pip install build
python -m build                      # writes dist/*.whl and dist/*.tar.gz
```

## 1. Offline demo (no network, no models)

```bash
ragforge init --directory demo
ragforge ingest --config demo/ragforge.yaml --input demo/documents
ragforge ask --config demo/ragforge.yaml "How often is a full backup of the Ledger database taken?"
ragforge ask --config demo/ragforge.yaml --strategy multi-hop \
    "Who leads the team that maintains the Ledger database?"
ragforge ask --config demo/ragforge.yaml "Which cloud provider hosts the Helios platform?"
```

The last question has no answer in the corpus and is reported as
`[abstained]`. Add `--show-evidence` to see the passages, `--trace` to see
every step, `--json` for machine-readable output.

The demo uses two deterministic stand-ins, labelled `kind: test` wherever
they appear: the **hashing embedder** (word and character-trigram hashing,
not a semantic model) and the **extractive generator** (copies sentences from
the evidence, not a language model). They exist so that the whole pipeline
can run and be tested anywhere. Do not judge retrieval or answer quality by
them.

The same flow in Python:

```python
from ragforge import PipelineConfig, RAGPipeline

config = PipelineConfig.from_file("demo/ragforge.yaml")
with RAGPipeline.from_config(config) as pipeline:
    report = pipeline.ingest(["demo/documents"])
    print(report.added, report.failures)

    result = pipeline.ask("How often is a full backup of the Ledger database taken?")
    print(result.status.value, result.answer)
    for citation in result.citations:
        print(citation.label, citation.source, citation.span.start, citation.span.end)
        print("   ", citation.quote)
```

Later, open the existing index without re-embedding anything:

```python
with RAGPipeline.open(config) as pipeline:
    print(pipeline.manifest.chunk_count)
    hits = pipeline.retrieve("LEDGER-409", retriever="bm25", k=3)
```

## 2. Real embeddings on a CPU

```bash
pip install "ragforge-amir[embeddings] @ git+https://github.com/M-amir1998/RAGForge.git"
```

```yaml
# ragforge.yaml
schema_version: 1
index: {path: .ragforge/index}
chunking: {strategy: recursive, chunk_tokens: 200, overlap_tokens: 20}
embedding:
  provider: sentence-transformers
  model: sentence-transformers/all-MiniLM-L6-v2
  revision: 1110a243fdf4706b3f48f1d95db1a4f5529b4d41   # pin for reproducibility
  batch_size: 16
  threads: 4
reranking:
  provider: cross-encoder                # optional second stage
  model: cross-encoder/ms-marco-MiniLM-L6-v2
  candidates: 20
strategy: {name: advanced}
```

The first use downloads the checkpoint (about 90 MB each) into the Hugging
Face cache. On the development laptop (i5-1335U, 16 GB) the embedding model
used about 0.6 GB of memory; see the benchmark report for measured indexing
and query times. An index is bound to its embedding model and chunking
settings: opening it with different ones raises `IndexCompatibilityError`.

With only real embeddings configured, generation still uses the extractive
demo generator. That is fine for retrieval work (`ragforge retrieve`,
retrieval benchmarks); for answers, configure a model as below.

## 3. Local generation with Ollama

RAGForge talks to a running Ollama server. It never installs Ollama, starts
it, or pulls a model.

```bash
ollama pull qwen2.5:1.5b        # you run this; roughly 1 GB
```

```yaml
generation:
  provider: ollama
  model: qwen2.5:1.5b
  base_url: http://127.0.0.1:11434     # default; or set RAGFORGE_OLLAMA_URL
  context_window: 4096
  max_output_tokens: 256
  temperature: 0.0
  seed: 0
  timeout_seconds: 120
  max_retries: 2
```

If the model is not present the error message contains the `ollama pull`
command to run. A fixed seed makes runs repeatable on one machine and model
build; it is not a guarantee across machines or versions.

Status of this backend: implemented and tested against a fake HTTP server at
the wire level. It has **not** been run against a real Ollama server by the
author (Ollama was not installed on the development machine).

Local Hugging Face models are also supported (`pip install
"ragforge-amir[local-llm]"`, `generation.provider: transformers`,
`generation.model: <causal LM with a chat template>`); same status.

## 4. Hosted or self-hosted OpenAI-compatible endpoints

Opt-in. Questions and retrieved passages are sent to the endpoint you
configure, and a hosted provider may charge for it.

```yaml
generation:
  provider: openai-compatible
  model: <model name at that endpoint>
  base_url: https://api.example.com/v1     # or http://127.0.0.1:8080/v1 for vLLM/llama.cpp
  api_key_env: MY_LLM_API_KEY              # name of the variable, not the key
  max_output_tokens: 256
  input_price_per_mtok: 0.50               # optional, your own figures, for cost estimates
  output_price_per_mtok: 1.50
```

```bash
export MY_LLM_API_KEY=...                  # PowerShell: $env:MY_LLM_API_KEY = "..."
```

The key is read from the environment at start-up and never written to logs,
traces or error messages. Run budgets (`budget.max_llm_calls`,
`budget.max_prompt_tokens`) cap what a single question can spend. Status:
tested against fake transports only; not run against a real hosted API.

## Choosing a strategy

```bash
ragforge strategies list
```

Set `strategy.name` (and optionally `strategy.params`) in the config, or pass
`--strategy` / `strategy=` per question. The `graph` strategy and the agent's
graph tool need `graph.enabled: true`. See the README for the comparison
table and [concepts.md](concepts.md) for what each one decides.

## Next

- [configuration.md](configuration.md): every option and CLI command
- [indexing.md](indexing.md): persistence, updates, limits, cleanup
- [benchmarking.md](benchmarking.md): measuring strategies on your data
- [extending.md](extending.md): custom components
- [serving.md](serving.md): the HTTP API
- [troubleshooting.md](troubleshooting.md)
