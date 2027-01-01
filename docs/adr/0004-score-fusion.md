# ADR 0004: Score fusion

Status: accepted (2027-01-01)

## Decision

Hybrid retrieval fuses ranked lists with Reciprocal Rank Fusion
(Cormack, Clarke and Buettcher, SIGIR 2009):

    RRF(d) = sum over lists i containing d of  w_i / (k + rank_i(d))

with 1-based ranks, `k = 60` by default (the value used in the paper) and
optional per-list weights `w_i` (default 1). The same function fuses the
result lists of several query rewrites.

## Rationale

BM25 scores are unbounded and corpus dependent; cosine similarities lie in
[-1, 1]. Adding or linearly mixing them would treat incomparable scales as
calibrated. RRF uses only ranks, needs no score normalization and has a single
robust parameter. Each fused hit keeps its rank in every input list
(`component_ranks`) so the contribution of each retriever stays visible.

Ties are broken by ascending chunk id everywhere (BM25, dense, fusion), so
results do not depend on insertion order.

## Consequences

- RRF ignores score magnitudes: a dense hit that is far ahead of the rest gets
  no extra credit. Weighted score fusion with calibrated scores could do
  better on some data and is left as a possible extension.
- `k` and the weights are tuned on a development split, never on test labels
  (see the benchmarking guide).
