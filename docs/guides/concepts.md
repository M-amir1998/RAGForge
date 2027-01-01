# Concepts and math

This page defines what the components compute. Each formula is the one the
code implements; the file that implements it is named next to it.

## Text analysis

`ragforge.text.lexical_terms` turns text into matching keys used by BM25, the
lexical reranker, the support and grading heuristics and the demo components:

1. case folding and removal of diacritics (`Café` -> `cafe`);
2. split on anything that is not a letter or digit, so `max_retries` and
   `HTTP-429` contribute `max`, `retries`, `http`, `429`;
3. optional removal of a short English stopword list;
4. light suffix stripping (`-s`, `-es`, `-ies`, `-ed`, `-ied`, `-ing`, final
   `-e`) and a small table of irregular verb forms (`led` -> `lead`).

The stems are matching keys, not words. The analysis is English-oriented;
other languages are matched on folded surface forms only.

Token counts for chunk sizes and budgets come from a tokenizer with exact
character offsets. The default `regex-v1` tokenizer counts words and
punctuation marks. Model tokenizers usually produce 1.2 to 1.4 times more
tokens for English prose, so budgets based on it should leave headroom; use
`chunking.tokenizer: hf:<name>` for exact counts of a specific model.

## BM25 (`ragforge/indexing/bm25.py`)

For a query `q` and a chunk `d`:

```
idf(t)      = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
score(q, d) = sum over distinct query terms t of
              idf(t) * tf(t, d) * (k1 + 1) / (tf(t, d) + k1 * (1 - b + b * |d| / avgdl))
```

`N` is the number of chunks, `df(t)` the number of chunks containing `t`,
`tf(t, d)` the frequency of `t` in `d`, `|d|` the chunk length in terms and
`avgdl` the mean length. Defaults: `k1 = 1.2`, `b = 0.75`. The IDF form is the
non-negative variant used by Lucene. A repeated query term counts once.
Chunks with a score of zero are not returned. Ties are ordered by chunk id.

## Dense retrieval (`ragforge/indexing/dense.py`)

Vectors are L2-normalized when stored and when queried, so the score is
cosine similarity:

```
score(q, d) = (q / ||q||) . (d / ||d||)        in [-1, 1]
```

Search is exact (a matrix-vector product over all stored vectors). Ties are
ordered by chunk id, including at the cut-off.

## Reciprocal Rank Fusion (`ragforge/retrieval/fusion.py`)

```
RRF(d) = sum over lists i that contain d of  w_i / (k + rank_i(d))
```

Ranks start at 1, `k = 60` and all `w_i = 1` by default. Only ranks are used,
never raw scores, because BM25 scores and cosine similarities are not on a
common scale. The same function fuses the result lists of several query
rewrites. Each fused hit keeps its rank in every input list.

## Maximal Marginal Relevance (`ragforge/retrieval/rerank.py`)

Candidates are selected one at a time, each time taking the candidate that
maximizes

```
lambda * rel(d) - (1 - lambda) * max over selected s of sim(d, s)
```

with `rel(d) = 1 / rank(d)` from the first stage and `sim` the Jaccard
similarity of the two chunks' term sets. `lambda = 1` keeps the input order.

## Rerankers

| Name | Score | Cost |
|---|---|---|
| `lexical` | share of distinct query terms present in the chunk | none |
| `mmr` | formula above | none |
| `cross-encoder` | model score for the pair (query, chunk text) | one forward pass per candidate; bounded by `reranking.candidates` |

## Context assembly (`ragforge/retrieval/context.py`)

Hits are processed in rank order:

1. duplicates by chunk id are dropped;
2. passages matching the injection heuristics are dropped or flagged;
3. with parent expansion, a hit is replaced by its whole Markdown section if
   the section fits; several hits of one section collapse into one item;
4. a passage whose term set has Jaccard similarity >= `redundancy_threshold`
   with an already selected passage is dropped;
5. with compression, only the sentences sharing most terms with the question
   are kept, verbatim and in document order;
6. passages are added while the token budget allows; the first passage is
   truncated on a token boundary rather than dropped.

Every evidence item keeps the id and character span of the chunk it came
from. The labels `E1`, `E2`, ... are what the generator cites.

## Evidence graph (`ragforge/graph`)

Nodes: chunks and entities. Edges: `mentions` (chunk to entity) and
`relation` (entity to entity, labelled with the words between two mentions in
one sentence). Expansion from seed chunks:

```
weight(e)            = ln(1 + N_chunks / df(e))            rare entities count more
reach(c -> c')       = sum of weight(e) over entities e linking c to c'
score(c', hop h)     = hop_decay^(h - 1) * sum over frontier chunks c at position p
                       of reach(c -> c') / p
```

Entities mentioned in more than `hub_limit` chunks are ignored. Each frontier
chunk contributes at most `max_neighbors` chunks per hop, at most `limit`
chunks are returned, and results are ordered by hop count, then score, then
chunk id. The path (entities and relation labels) is returned with each chunk.

## Citations and grounding

A generator cites with markers such as `[E1]` or `[E2 "verbatim quote"]`.

- **Citation integrity** (deterministic, `grounding/citations.py`): the label
  exists in the evidence shown to the model; chunk id, document id, source and
  span match that evidence; the index version matches; a quote occurs verbatim
  in the passage. Passing this check does not mean the passage supports the
  claim.
- **Support** (heuristic, `grounding/support.py`): the lexical checker counts
  an answer sentence as supported when at least 60% of its terms occur in the
  passages it cites. The model-based checker asks the generator for a verdict
  per sentence. Both report which method produced the score.
- **Retrieval sufficiency** (heuristic, `grounding/grading.py`): the lexical
  grader calls evidence *sufficient* when one passage covers at least 75% of
  the question's terms, *partial* when all passages together cover at least
  50%, else *insufficient*.

An answer without a valid citation is reported as `partial`, never as
`answered`. `AnswerResult.grounded` is true only for `answered` with at least
one citation.

## Strategy decision logic

| Strategy | Decisions | Bounds |
|---|---|---|
| naive / bm25 / hybrid | none: one retrieval, one generation | 1 retrieval, 1 model call |
| advanced | which rewrites to search; which candidates survive reranking | `variants`, `reranking.candidates` |
| graph | which graph-reached chunks take the reserved context slots | `graph_slots`, `max_hops`, `max_neighbors_per_node`, `max_expanded_chunks` |
| corrective | grade -> answer, or rewrite and retrieve again, or abstain | `max_corrections` |
| self-eval | accept draft, revise, prune unsupported sentences, or abstain | `max_revisions`, `min_support` |
| adaptive | route: no retrieval, single step, multi step | one routing decision |
| agentic | next tool call; stop when evidence is graded sufficient | `max_steps`, `max_invalid_actions`, tool budget |
| multi-hop | number of sub-questions; bridge text per hop | `max_hops`, `per_hop_k` |

All strategies also stop at the run budget (`max_llm_calls`,
`max_retrieval_calls`, `max_tool_calls`, `max_prompt_tokens`, `max_seconds`).

## Evaluation metrics

Definitions are in the module docstring of `ragforge/evaluation/metrics.py`
and summarized in [benchmarking.md](benchmarking.md).
