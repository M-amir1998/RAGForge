# Recorded model responses

These files let the HotpotQA answer benchmarks be replayed without calling a
model (`generation.provider: replay`).

| File | Model label | Responses | Used by |
|---|---|---:|---|
| `hotpotqa-haiku.jsonl` | `claude-haiku (Claude Code subagent)` | 196 | `configs/benchmarks/hotpotqa-strategies.yaml` |
| `hotpotqa-sonnet.jsonl` | `claude-sonnet (Claude Code subagent)` | 20 | `configs/benchmarks/hotpotqa-hybrid-sonnet.yaml` |
| `hotpotqa-opus.jsonl` | `claude-opus (Claude Code subagent)` | 20 | `configs/benchmarks/hotpotqa-hybrid-opus.yaml` |

## How they were produced (2027-01-01)

No language model could be called from the pipeline on the development
machine. Each benchmark was run with the replay provider; prompts without a
recorded response were queued, split into batches with
`benchmarks/scripts/replay_batches.py`, and each batch was answered by a
Claude Code subagent started with the model alias `haiku`, `sonnet` or
`opus`. A subagent was told to act as the assistant for each prompt, to read
only its batch file and to write only its answers file. The Haiku run needed
four rounds (139, 33, 16 and 8 prompts), because multi-step strategies issue
their model calls one after another.

What this means for interpreting the results:

- The responses come from Claude models running **inside an agent harness**,
  not from a bare API call with only the benchmark's system prompt. The
  harness adds its own instructions, so behaviour can differ from the raw
  model. The exact model versions behind the aliases were not recorded by
  the harness and are not asserted here.
- A subagent answered up to ten prompts in one context. Batches hold one
  purpose each and never two prompts about the same question, but this is
  still not the same as independent calls.
- Sampling settings (temperature, seed) could not be controlled.
- No token usage was reported; token counts in the results are tokenizer
  estimates, and latency excludes model time.
- These models have very likely seen Wikipedia and possibly HotpotQA during
  training. Answer scores partly reflect that knowledge, despite the
  instruction to use only the evidence.

## Format

One JSON object per line: `key` (hash of model label, purpose, system
prompt, user prompt and output limit), `model`, `purpose`, `text`. No
prompts and no retrieved passages are stored; the pending queues that held
them are not committed. Replaying requires the same corpus sample,
embedding model revision, chunking and code, otherwise prompts differ and
keys miss.
