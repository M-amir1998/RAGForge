"""Evaluation datasets: a common shape plus adapters for three sources.

* the bundled demo fixture (self-authored, ships with the package);
* BEIR-format retrieval datasets such as SciFact (document-level relevance);
* HotpotQA in the distractor setting (multi-hop answers and supporting titles).

Nothing here downloads data; see :mod:`ragforge.evaluation.acquire`.
"""

from __future__ import annotations

import csv
import json
import random
from collections.abc import Iterator
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

from ragforge.contracts.errors import EvaluationError, MissingExtraError
from ragforge.contracts.ids import document_id_for_source, sha256_hex
from ragforge.contracts.models import Document
from ragforge.ingestion.loaders import default_loaders
from ragforge.text.normalize import normalize_text


@dataclass(frozen=True)
class EvalQuery:
    query_id: str
    text: str
    #: document id -> relevance grade (> 0 means relevant). Empty when unknown.
    qrels: dict[str, float] = field(default_factory=dict)
    answerable: bool = True
    reference_answers: tuple[str, ...] = ()
    #: Verbatim passages that support the answer, as ``(document id, quote)``.
    gold_quotes: tuple[tuple[str, str], ...] = ()
    category: str = "default"
    #: Strings that must not appear in an answer (injection fixtures).
    forbidden: tuple[str, ...] = ()

    @property
    def gold_documents(self) -> tuple[str, ...]:
        return tuple(doc for doc, grade in self.qrels.items() if grade > 0)


@dataclass(frozen=True)
class DatasetInfo:
    """Provenance recorded in every run manifest."""

    name: str
    split: str
    license: str
    source: str
    #: Dataset revision or checksum of the source file, when known.
    revision: str | None
    document_count: int
    query_count: int
    #: How the corpus and the query sample were constructed; limitations.
    notes: tuple[str, ...] = ()
    sampling_seed: int | None = None


@dataclass(frozen=True)
class EvalDataset:
    info: DatasetInfo
    documents: tuple[Document, ...]
    queries: tuple[EvalQuery, ...]

    def query_ids(self) -> list[str]:
        return [query.query_id for query in self.queries]

    def content_hash(self) -> str:
        """Hash of document ids and texts: identifies the exact corpus used."""
        parts = sorted(f"{doc.document_id}\x1f{sha256_hex(doc.text)}" for doc in self.documents)
        return sha256_hex("\x1e".join(parts))[:16]


def _sample(items: list[Any], limit: int | None, seed: int) -> list[Any]:
    """Seeded sample without replacement, returned in the original order."""
    if limit is None or limit >= len(items):
        return items
    chosen = set(random.Random(seed).sample(range(len(items)), limit))
    return [item for position, item in enumerate(items) if position in chosen]


def _jsonl(path: Path) -> Iterator[dict[str, Any]]:
    try:
        with path.open(encoding="utf-8") as handle:
            for number, line in enumerate(handle, start=1):
                if line.strip():
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise EvaluationError(f"{path}:{number}: invalid JSON: {exc}") from exc
    except OSError as exc:
        raise EvaluationError(f"cannot read {path}: {exc}") from exc


# --------------------------------------------------------------------------- demo fixture


def load_demo_fixture() -> EvalDataset:
    """The bundled synthetic corpus and its 32 labelled questions."""
    root = Path(str(resources.files("ragforge.resources").joinpath("demo")))
    loaders = default_loaders()
    documents = tuple(
        loaders.load(path, source=f"documents/{path.name}", max_bytes=1_000_000)
        for path in sorted((root / "documents").glob("*.md"))
    )
    queries = []
    for entry in _jsonl(root / "questions.jsonl"):
        gold = [
            (document_id_for_source(f"documents/{item['document']}"), item["quote"])
            for item in entry["gold"]
        ]
        queries.append(
            EvalQuery(
                query_id=entry["id"],
                text=entry["question"],
                qrels={document_id: 1.0 for document_id, _ in gold},
                answerable=entry["answerable"],
                reference_answers=tuple(entry["reference_answers"]),
                gold_quotes=tuple(gold),
                category=entry["category"],
                forbidden=tuple(entry["forbidden"]),
            )
        )
    info = DatasetInfo(
        name="ragforge-demo",
        split="all",
        license="MIT (self-authored synthetic fixture)",
        source="bundled with ragforge (ragforge/resources/demo)",
        revision=None,
        document_count=len(documents),
        query_count=len(queries),
        notes=(
            "Synthetic documentation written for this project; results are regression "
            "fixtures, not evidence about real-world quality.",
        ),
    )
    dataset = EvalDataset(info, documents, tuple(queries))
    return _with_revision(dataset)


def _with_revision(dataset: EvalDataset) -> EvalDataset:
    info = dataset.info
    updated = DatasetInfo(**{**info.__dict__, "revision": info.revision or dataset.content_hash()})
    return EvalDataset(updated, dataset.documents, dataset.queries)


# --------------------------------------------------------------------------- BEIR


def load_beir(
    directory: Path,
    *,
    name: str,
    split: str = "test",
    license: str,
    source: str,
    revision: str | None = None,
    max_queries: int | None = None,
    max_documents: int | None = None,
    seed: int = 0,
) -> EvalDataset:
    """Load a dataset in the BEIR layout (``corpus.jsonl``, ``queries.jsonl``,
    ``qrels/<split>.tsv``).

    Each corpus entry becomes one document whose text is the title, a blank
    line, and the body. Relevance is document level. Queries without a single
    positive judgement are dropped (recall is undefined for them) and counted
    in the notes. ``max_documents`` keeps every judged document and fills up
    with a seeded sample of the rest; that makes the task easier than the full
    corpus and is stated in the notes.
    """
    for required in ("corpus.jsonl", "queries.jsonl", f"qrels/{split}.tsv"):
        if not (directory / required).is_file():
            raise EvaluationError(
                f"{directory} is not a BEIR dataset directory (missing {required})"
            )
    qrels: dict[str, dict[str, float]] = {}
    with (directory / "qrels" / f"{split}.tsv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            qrels.setdefault(row["query-id"], {})[row["corpus-id"]] = float(row["score"])

    texts = {str(entry["_id"]): entry["text"] for entry in _jsonl(directory / "queries.jsonl")}
    judged = [
        qid for qid, docs in qrels.items() if qid in texts and any(g > 0 for g in docs.values())
    ]
    dropped = len(qrels) - len(judged)
    selected = _sample(sorted(judged), max_queries, seed)

    corpus = list(_jsonl(directory / "corpus.jsonl"))
    notes = ["Relevance judgements are document level; unjudged documents count as not relevant."]
    if dropped:
        notes.append(f"{dropped} queries without a positive judgement were excluded.")
    if max_queries is not None and max_queries < len(judged):
        notes.append(
            f"Seeded sample of {len(selected)} of {len(judged)} {split} queries (seed {seed}); "
            "not comparable to full-benchmark numbers."
        )
    if max_documents is not None and max_documents < len(corpus):
        needed = {doc for qid in selected for doc in qrels[qid]}
        keep = [entry for entry in corpus if str(entry["_id"]) in needed]
        rest = [entry for entry in corpus if str(entry["_id"]) not in needed]
        keep.extend(_sample(rest, max(max_documents - len(keep), 0), seed))
        notes.append(
            f"Corpus reduced to {len(keep)} of {len(corpus)} documents (all judged documents "
            f"plus a seeded sample, seed {seed}). This is easier than the full corpus."
        )
        corpus = keep
    documents = tuple(
        Document(
            document_id=str(entry["_id"]),
            text=normalize_text(f"{entry.get('title', '')}\n\n{entry['text']}"),
            source=f"{name}:{entry['_id']}",
            title=entry.get("title") or None,
        )
        for entry in corpus
    )
    queries = tuple(
        EvalQuery(query_id=qid, text=texts[qid], qrels=dict(qrels[qid])) for qid in selected
    )
    info = DatasetInfo(
        name=name,
        split=split,
        license=license,
        source=source,
        revision=revision,
        document_count=len(documents),
        query_count=len(queries),
        notes=tuple(notes),
        sampling_seed=seed,
    )
    return EvalDataset(info, documents, queries)


# --------------------------------------------------------------------------- HotpotQA


def _read_hotpotqa(path: Path) -> list[dict[str, Any]]:
    """Read the official JSON release or the Hugging Face parquet export.

    Both are returned in the official shape: ``context`` as a list of
    ``[title, sentences]`` pairs and ``supporting_facts`` as ``[title, index]``.
    """
    if path.suffix == ".parquet":
        try:
            import pyarrow.parquet as parquet
        except ImportError as exc:
            raise MissingExtraError("reading the HotpotQA parquet file", "eval") from exc
        try:
            rows = parquet.read_table(path).to_pylist()
        except (OSError, ValueError) as exc:
            raise EvaluationError(f"cannot read HotpotQA file {path}: {exc}") from exc
        return [
            {
                "_id": row["id"],
                "question": row["question"],
                "answer": row["answer"],
                "type": row.get("type"),
                "level": row.get("level"),
                "context": [
                    [title, sentences]
                    for title, sentences in zip(
                        row["context"]["title"], row["context"]["sentences"], strict=True
                    )
                ],
                "supporting_facts": [
                    [title, index]
                    for title, index in zip(
                        row["supporting_facts"]["title"],
                        row["supporting_facts"]["sent_id"],
                        strict=True,
                    )
                ],
            }
            for row in rows
        ]
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvaluationError(f"cannot read HotpotQA file {path}: {exc}") from exc
    if not isinstance(raw, list):
        raise EvaluationError(f"{path}: expected a JSON list of questions")
    return raw


def load_hotpotqa_distractor(
    path: Path,
    *,
    max_queries: int = 100,
    seed: int = 0,
    revision: str | None = None,
) -> EvalDataset:
    """Load a seeded sample of the HotpotQA distractor development set.

    Corpus construction: every sampled question comes with 10 paragraphs (2
    gold, 8 distractors). The corpus indexed here is the union of the
    paragraphs of all sampled questions, de-duplicated by title and text. A
    question therefore competes against the paragraphs of the other sampled
    questions as well, which is harder than the per-question distractor
    setting and much easier than open-domain retrieval over all of Wikipedia.
    Scores are not comparable to either leaderboard.

    Gold evidence is the set of supporting paragraph titles. It is used only
    for scoring, never at query time.
    """
    raw = _read_hotpotqa(path)
    selected = _sample(sorted(raw, key=lambda entry: entry["_id"]), max_queries, seed)

    documents: dict[str, Document] = {}
    queries: list[EvalQuery] = []
    for entry in selected:
        ids_by_title: dict[str, str] = {}
        for title, sentences in entry["context"]:
            text = normalize_text("".join(sentences))
            document_id = f"{document_id_for_source(title)[:40]}-{sha256_hex(text)[:8]}"
            ids_by_title[title] = document_id
            if text:
                documents.setdefault(
                    document_id,
                    Document(
                        document_id=document_id,
                        text=normalize_text(f"{title}\n\n{text}"),
                        source=f"hotpotqa:{title}",
                        title=title,
                    ),
                )
        supporting = dict.fromkeys(title for title, _ in entry["supporting_facts"])
        gold = [ids_by_title[title] for title in supporting if title in ids_by_title]
        queries.append(
            EvalQuery(
                query_id=entry["_id"],
                text=entry["question"],
                qrels=dict.fromkeys(gold, 1.0),
                reference_answers=(entry["answer"],),
                category=f"{entry.get('type', 'unknown')}/{entry.get('level', 'unknown')}",
            )
        )
    info = DatasetInfo(
        name="hotpotqa-distractor",
        split="validation",
        license="CC BY-SA 4.0",
        source="https://hotpotqa.github.io/ (development set, distractor setting)",
        revision=revision,
        document_count=len(documents),
        query_count=len(queries),
        notes=(
            f"Seeded sample of {len(queries)} of {len(raw)} development questions (seed {seed}).",
            "Shared corpus = union of the 10 paragraphs of each sampled question. Bounded "
            "candidate retrieval; not comparable to distractor or full-wiki leaderboards.",
            "Gold supporting paragraph titles are used for scoring only.",
        ),
        sampling_seed=seed,
    )
    return EvalDataset(info, tuple(documents.values()), tuple(queries))
