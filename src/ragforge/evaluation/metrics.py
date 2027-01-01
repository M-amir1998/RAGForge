"""Evaluation metrics, each a small pure function with a stated definition.

Retrieval metrics
-----------------
Inputs are a ranked list of *unique* document ids and the judged relevance of
documents for the query (``qrels``: id -> grade, relevant when grade > 0).
Documents that are not in the qrels are treated as not relevant: with
incomplete judgements this under-estimates quality and is the usual
convention (trec_eval, BEIR). All metrics are in [0, 1] and are 0 when
nothing relevant is retrieved. A query without any relevant document has no
defined recall; the runner excludes such queries and reports how many.

* ``recall@k``    = relevant documents in the top k / all relevant documents
* ``precision@k`` = relevant documents in the top k / k
* ``hit@k``       = 1 if any relevant document is in the top k, else 0
* ``mrr@k``       = 1 / rank of the first relevant document in the top k
* ``ndcg@k``      = DCG@k / ideal DCG@k with DCG = sum(grade_i / log2(i + 1))
                    over ranks i = 1..k (linear gain, as in trec_eval)
* ``map@k``       = mean of precision@i over ranks i <= k holding a relevant
                    document, divided by min(k, number of relevant documents)

Answer metrics
--------------
Exact match and token F1 follow the SQuAD/HotpotQA evaluation scripts:
answers are lower-cased, punctuation and the articles a/an/the are removed and
whitespace is collapsed before comparison. With several references the best
score counts.
"""

from __future__ import annotations

import math
import random
import re
import string
from collections import Counter
from collections.abc import Callable, Mapping, Sequence

Qrels = Mapping[str, float]

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCTUATION = str.maketrans("", "", string.punctuation)


def _check_k(k: int) -> None:
    if k <= 0:
        raise ValueError("k must be positive")


def _relevant(qrels: Qrels) -> set[str]:
    return {doc for doc, grade in qrels.items() if grade > 0}


def recall_at_k(ranked: Sequence[str], qrels: Qrels, k: int) -> float:
    _check_k(k)
    relevant = _relevant(qrels)
    if not relevant:
        return 0.0
    return len(relevant.intersection(ranked[:k])) / len(relevant)


def precision_at_k(ranked: Sequence[str], qrels: Qrels, k: int) -> float:
    _check_k(k)
    return len(_relevant(qrels).intersection(ranked[:k])) / k


def hit_at_k(ranked: Sequence[str], qrels: Qrels, k: int) -> float:
    _check_k(k)
    return 1.0 if _relevant(qrels).intersection(ranked[:k]) else 0.0


def mrr_at_k(ranked: Sequence[str], qrels: Qrels, k: int) -> float:
    _check_k(k)
    relevant = _relevant(qrels)
    for rank, doc in enumerate(ranked[:k], start=1):
        if doc in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked: Sequence[str], qrels: Qrels, k: int) -> float:
    _check_k(k)
    gains = [max(qrels.get(doc, 0.0), 0.0) for doc in ranked[:k]]
    dcg = sum(gain / math.log2(rank + 1) for rank, gain in enumerate(gains, start=1))
    ideal = sorted((grade for grade in qrels.values() if grade > 0), reverse=True)[:k]
    idcg = sum(gain / math.log2(rank + 1) for rank, gain in enumerate(ideal, start=1))
    return dcg / idcg if idcg > 0 else 0.0


def average_precision_at_k(ranked: Sequence[str], qrels: Qrels, k: int) -> float:
    _check_k(k)
    relevant = _relevant(qrels)
    if not relevant:
        return 0.0
    hits = 0
    total = 0.0
    for rank, doc in enumerate(ranked[:k], start=1):
        if doc in relevant:
            hits += 1
            total += hits / rank
    return total / min(k, len(relevant))


RETRIEVAL_METRICS: dict[str, Callable[[Sequence[str], Qrels, int], float]] = {
    "recall": recall_at_k,
    "precision": precision_at_k,
    "hit": hit_at_k,
    "mrr": mrr_at_k,
    "ndcg": ndcg_at_k,
    "map": average_precision_at_k,
}


def all_gold_at_k(ranked: Sequence[str], gold: Sequence[str], k: int) -> float:
    """1 when every gold document is in the top k (multi-hop "all hops" coverage)."""
    _check_k(k)
    required = set(gold)
    return 1.0 if required and required <= set(ranked[:k]) else 0.0


def unique_in_order(items: Sequence[str]) -> list[str]:
    """Drop repeats, keeping first occurrences (chunk hits -> document ranking)."""
    return list(dict.fromkeys(items))


# --------------------------------------------------------------------------- answers


def normalize_answer(text: str) -> str:
    lowered = text.lower().translate(_PUNCTUATION)
    return " ".join(_ARTICLES.sub(" ", lowered).split())


def exact_match(prediction: str, references: Sequence[str]) -> float:
    normalized = normalize_answer(prediction)
    return 1.0 if any(normalized == normalize_answer(ref) for ref in references) else 0.0


def token_f1(prediction: str, references: Sequence[str]) -> float:
    return max((_f1(prediction, reference) for reference in references), default=0.0)


def _f1(prediction: str, reference: str) -> float:
    predicted = normalize_answer(prediction).split()
    expected = normalize_answer(reference).split()
    if not predicted or not expected:
        return 1.0 if predicted == expected else 0.0
    overlap = sum((Counter(predicted) & Counter(expected)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(predicted)
    recall = overlap / len(expected)
    return 2 * precision * recall / (precision + recall)


def contains_reference(prediction: str, references: Sequence[str]) -> float:
    """1 when a normalized reference occurs in the normalized prediction as a
    whole-token sequence. Lenient companion to exact match for sentence-long
    answers; it also accepts an answer that states the reference and more."""
    padded = f" {normalize_answer(prediction)} "
    return (
        1.0
        if any(
            normalize_answer(ref) and f" {normalize_answer(ref)} " in padded for ref in references
        )
        else 0.0
    )


def set_precision_recall_f1(
    predicted: Sequence[str], gold: Sequence[str]
) -> tuple[float, float, float]:
    """Precision, recall and F1 of a predicted set against a gold set
    (supporting documents cited vs. gold supporting documents)."""
    predicted_set, gold_set = set(predicted), set(gold)
    if not predicted_set and not gold_set:
        return 1.0, 1.0, 1.0
    overlap = len(predicted_set & gold_set)
    precision = overlap / len(predicted_set) if predicted_set else 0.0
    recall = overlap / len(gold_set) if gold_set else 0.0
    f1 = 2 * precision * recall / (precision + recall) if overlap else 0.0
    return precision, recall, f1


def abstention_metrics(outcomes: Sequence[tuple[bool, bool]]) -> dict[str, float | None]:
    """Abstention quality from ``(answerable, abstained)`` pairs.

    * precision: of the abstentions, how many were on unanswerable questions;
    * recall: of the unanswerable questions, how many were abstained on;
    * false_answer_rate: unanswerable questions that got an answer anyway;
    * missed_answer_rate: answerable questions that were abstained on.

    A value is None when its denominator is zero.
    """
    unanswerable = [abstained for answerable, abstained in outcomes if not answerable]
    answerable = [abstained for is_answerable, abstained in outcomes if is_answerable]
    abstentions = sum(1 for _, abstained in outcomes if abstained)
    correct = sum(unanswerable)
    return {
        "precision": correct / abstentions if abstentions else None,
        "recall": correct / len(unanswerable) if unanswerable else None,
        "false_answer_rate": 1 - correct / len(unanswerable) if unanswerable else None,
        "missed_answer_rate": sum(answerable) / len(answerable) if answerable else None,
    }


# --------------------------------------------------------------------------- statistics


def mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def percentile(values: Sequence[float], q: float) -> float | None:
    """Linear-interpolation percentile (the NumPy default), ``q`` in [0, 100]."""
    if not values:
        return None
    if not 0 <= q <= 100:
        raise ValueError("q must be between 0 and 100")
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    lower = math.floor(position)
    upper = math.ceil(position)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def bootstrap_mean_ci(
    values: Sequence[float], *, resamples: int = 2000, confidence: float = 0.95, seed: int = 0
) -> tuple[float, float] | None:
    """Percentile bootstrap confidence interval of the mean.

    For a paired comparison pass the per-query *differences* of two systems on
    the same queries: an interval that excludes 0 suggests a real difference.
    Returns None for fewer than two values. With small samples (a few dozen
    queries) the interval is wide and should be read as indicative only.
    """
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    count = len(values)
    means = sorted(sum(rng.choices(values, k=count)) / count for _ in range(resamples))
    tail = (1 - confidence) / 2
    lower = means[int(tail * resamples)]
    upper = means[min(resamples - 1, int((1 - tail) * resamples))]
    return lower, upper
