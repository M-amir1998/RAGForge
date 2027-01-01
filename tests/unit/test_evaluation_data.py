from __future__ import annotations

import hashlib
import json
import threading
import zipfile
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, ClassVar

import pytest

from ragforge.contracts.errors import EvaluationError
from ragforge.evaluation import acquire, svg
from ragforge.evaluation.datasets import load_beir, load_demo_fixture, load_hotpotqa_distractor


def write_beir(directory: Path, documents: int = 6) -> Path:
    (directory / "qrels").mkdir(parents=True)
    with (directory / "corpus.jsonl").open("w", encoding="utf-8") as handle:
        for i in range(documents):
            handle.write(
                json.dumps({"_id": f"d{i}", "title": f"Title {i}", "text": f"Body {i}."}) + "\n"
            )
    with (directory / "queries.jsonl").open("w", encoding="utf-8") as handle:
        for i in range(4):
            handle.write(json.dumps({"_id": f"q{i}", "text": f"question {i}"}) + "\n")
    (directory / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\nq0\td0\t1\nq0\td1\t2\nq1\td2\t1\nq2\td3\t0\nq3\td4\t1\n",
        encoding="utf-8",
    )
    return directory


def hotpot_entry(number: int) -> dict[str, Any]:
    return {
        "_id": f"id{number:02d}",
        "question": f"Question {number}?",
        "answer": f"answer {number}",
        "type": "bridge",
        "level": "hard",
        "supporting_facts": [
            [f"Gold A{number}", 0],
            [f"Gold B{number}", 1],
            [f"Gold A{number}", 1],
        ],
        "context": [
            [f"Gold A{number}", [f"A{number} first sentence.", " Second sentence."]],
            [f"Gold B{number}", [f"B{number} first sentence.", " Another one."]],
            ["Shared distractor", ["The same paragraph appears for every question."]],
        ],
    }


# --------------------------------------------------------------------------- adapters


def test_demo_fixture_has_consistent_gold_labels() -> None:
    dataset = load_demo_fixture()
    assert (dataset.info.document_count, dataset.info.query_count) == (12, 32)
    assert dataset.info.revision == dataset.content_hash()
    document_ids = {doc.document_id for doc in dataset.documents}
    texts = {doc.document_id: doc.text for doc in dataset.documents}
    for query in dataset.queries:
        assert set(query.qrels) <= document_ids
        assert query.answerable == bool(query.reference_answers)
        for document_id, quote in query.gold_quotes:
            assert quote in texts[document_id]
    multi_hop = [q for q in dataset.queries if q.category == "multi_hop"]
    assert all(len(q.gold_documents) == 2 for q in multi_hop)
    assert load_demo_fixture().content_hash() == dataset.content_hash()


def test_beir_loader_reads_qrels_and_drops_unjudged_queries(tmp_path: Path) -> None:
    dataset = load_beir(write_beir(tmp_path / "toy"), name="toy", license="test", source="local")
    assert dataset.query_ids() == ["q0", "q1", "q3"]  # q2 has no positive judgement
    assert dataset.queries[0].qrels == {"d0": 1.0, "d1": 2.0}
    assert dataset.documents[0].document_id == "d0"
    assert dataset.documents[0].text == "Title 0\n\nBody 0."
    assert dataset.documents[0].title == "Title 0"
    assert any("1 queries without a positive judgement" in note for note in dataset.info.notes)
    assert dataset.queries[0].reference_answers == ()  # qrels are never turned into answers


def test_beir_sampling_is_seeded_and_keeps_judged_documents(tmp_path: Path) -> None:
    directory = write_beir(tmp_path / "toy", documents=40)
    first = load_beir(
        directory, name="toy", license="t", source="s", max_queries=2, max_documents=10, seed=5
    )
    second = load_beir(
        directory, name="toy", license="t", source="s", max_queries=2, max_documents=10, seed=5
    )
    other = load_beir(
        directory, name="toy", license="t", source="s", max_queries=2, max_documents=10, seed=6
    )
    assert first.query_ids() == second.query_ids()
    assert first.content_hash() == second.content_hash()
    assert first.content_hash() != other.content_hash()
    assert len(first.documents) == 10
    kept = {doc.document_id for doc in first.documents}
    assert all(set(query.qrels) <= kept for query in first.queries)
    assert any("not comparable to full-benchmark numbers" in note for note in first.info.notes)
    assert any("easier than the full corpus" in note for note in first.info.notes)
    assert first.info.sampling_seed == 5


def test_beir_loader_rejects_incomplete_directories(tmp_path: Path) -> None:
    with pytest.raises(EvaluationError, match=r"missing corpus\.jsonl"):
        load_beir(tmp_path, name="x", license="t", source="s")
    directory = write_beir(tmp_path / "toy")
    (directory / "queries.jsonl").write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(EvaluationError, match=r"queries\.jsonl:1: invalid JSON"):
        load_beir(directory, name="x", license="t", source="s")


def test_hotpotqa_builds_a_shared_deduplicated_corpus(tmp_path: Path) -> None:
    path = tmp_path / "hotpot.json"
    path.write_text(json.dumps([hotpot_entry(i) for i in range(30)]), encoding="utf-8")
    dataset = load_hotpotqa_distractor(path, max_queries=4, seed=1)
    assert dataset.info.query_count == 4
    assert dataset.info.document_count == 4 * 2 + 1  # the shared paragraph is stored once
    assert dataset.info.license == "CC BY-SA 4.0"
    by_id = {doc.document_id: doc for doc in dataset.documents}
    for query in dataset.queries:
        number = int(query.query_id[2:])
        assert query.reference_answers == (f"answer {number}",)
        assert len(query.gold_documents) == 2  # supporting titles, de-duplicated
        titles = {by_id[doc].title for doc in query.gold_documents}
        assert titles == {f"Gold A{number}", f"Gold B{number}"}
        assert query.category == "bridge/hard"
    assert by_id[dataset.queries[0].gold_documents[0]].text.startswith("Gold A")
    again = load_hotpotqa_distractor(path, max_queries=4, seed=1)
    assert again.query_ids() == dataset.query_ids()
    assert load_hotpotqa_distractor(path, max_queries=4, seed=2).query_ids() != dataset.query_ids()
    assert any("not comparable" in note for note in dataset.info.notes)


def test_hotpotqa_parquet_export_loads_like_the_json_release(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as parquet

    entries = [hotpot_entry(i) for i in range(8)]
    json_path = tmp_path / "hotpot.json"
    json_path.write_text(json.dumps(entries), encoding="utf-8")
    rows = [
        {
            "id": entry["_id"],
            "question": entry["question"],
            "answer": entry["answer"],
            "type": entry["type"],
            "level": entry["level"],
            "supporting_facts": {
                "title": [title for title, _ in entry["supporting_facts"]],
                "sent_id": [index for _, index in entry["supporting_facts"]],
            },
            "context": {
                "title": [title for title, _ in entry["context"]],
                "sentences": [sentences for _, sentences in entry["context"]],
            },
        }
        for entry in entries
    ]
    parquet_path = tmp_path / "hotpot.parquet"
    parquet.write_table(pa.Table.from_pylist(rows), parquet_path)
    from_json = load_hotpotqa_distractor(json_path, max_queries=5, seed=3)
    from_parquet = load_hotpotqa_distractor(parquet_path, max_queries=5, seed=3)
    assert from_parquet.queries == from_json.queries
    assert from_parquet.content_hash() == from_json.content_hash()
    (tmp_path / "broken.parquet").write_bytes(b"not parquet")
    with pytest.raises(EvaluationError, match="cannot read HotpotQA file"):
        load_hotpotqa_distractor(tmp_path / "broken.parquet")


def test_hotpotqa_loader_rejects_bad_files(tmp_path: Path) -> None:
    with pytest.raises(EvaluationError, match="cannot read HotpotQA file"):
        load_hotpotqa_distractor(tmp_path / "missing.json")
    wrong = tmp_path / "wrong.json"
    wrong.write_text('{"not": "a list"}', encoding="utf-8")
    with pytest.raises(EvaluationError, match="expected a JSON list"):
        load_hotpotqa_distractor(wrong)


# --------------------------------------------------------------------------- acquisition


class _Files(BaseHTTPRequestHandler):
    payloads: ClassVar[dict[str, bytes]] = {}
    hits: ClassVar[list[str]] = []

    def log_message(self, *args: Any) -> None:
        return

    def do_GET(self) -> None:
        _Files.hits.append(self.path)
        body = _Files.payloads.get(self.path)
        self.send_response(200 if body is not None else 404)
        self.send_header("Content-Length", str(len(body or b"")))
        self.end_headers()
        self.wfile.write(body or b"")


@pytest.fixture
def file_server() -> Iterator[str]:
    _Files.payloads.clear()
    _Files.hits.clear()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Files)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def _zip_bytes(tmp_path: Path, members: dict[str, str]) -> bytes:
    archive = tmp_path / "build.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        for name, content in members.items():
            bundle.writestr(name, content)
    return archive.read_bytes()


def test_fetch_verifies_checksum_extracts_and_is_idempotent(
    tmp_path: Path, file_server: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _zip_bytes(tmp_path, {"toy/corpus.jsonl": "{}\n", "toy/qrels/test.tsv": "x\n"})
    _Files.payloads["/toy.zip"] = payload
    source = acquire.DatasetSource(
        name="toy",
        url=f"{file_server}/toy.zip",
        filename="toy.zip",
        approx_bytes=len(payload),
        checksum_algorithm="md5",
        checksum=hashlib.md5(payload).hexdigest(),
        license="test",
        homepage="local",
        description="toy",
        archive_root="toy",
    )
    monkeypatch.setitem(acquire.SOURCES, "toy", source)
    data = tmp_path / "data"
    path = acquire.fetch("toy", data)
    assert path == data / "toy"
    assert (path / "corpus.jsonl").is_file()
    assert (data / "toy.zip.md5").read_text(encoding="utf-8").strip() == source.checksum
    assert acquire.dataset_path("toy", data) == path
    acquire.fetch("toy", data)
    assert _Files.hits == ["/toy.zip"]  # the second call downloads nothing


def test_fetch_rejects_checksum_mismatch_size_overrun_and_path_traversal(
    tmp_path: Path, file_server: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def source(name: str, payload: bytes, checksum: str) -> None:
        _Files.payloads[f"/{name}.zip"] = payload
        monkeypatch.setitem(
            acquire.SOURCES,
            name,
            acquire.DatasetSource(
                name=name,
                url=f"{file_server}/{name}.zip",
                filename=f"{name}.zip",
                approx_bytes=len(payload),
                checksum_algorithm="sha256",
                checksum=checksum,
                license="t",
                homepage="h",
                description="d",
                archive_root=name,
            ),
        )

    good = _zip_bytes(tmp_path, {"tampered/file.txt": "x"})
    source("tampered", good, "0" * 64)
    with pytest.raises(EvaluationError, match="expected 0000"):
        acquire.fetch("tampered", tmp_path / "a")

    evil = _zip_bytes(tmp_path, {"../escaped.txt": "x"})
    source("evil", evil, hashlib.sha256(evil).hexdigest())
    with pytest.raises(EvaluationError, match="escapes the target"):
        acquire.fetch("evil", tmp_path / "b")
    assert not (tmp_path / "escaped.txt").exists()

    source("big", good, hashlib.sha256(good).hexdigest())
    with pytest.raises(EvaluationError, match="byte limit"):
        acquire.fetch("big", tmp_path / "c", max_bytes=10)
    assert list((tmp_path / "c").glob("*.part")) == []

    source("gone", good, "")
    del _Files.payloads["/gone.zip"]
    with pytest.raises(EvaluationError, match=r"download of .* failed"):
        acquire.fetch("gone", tmp_path / "d")
    with pytest.raises(EvaluationError, match="unknown dataset 'nope'"):
        acquire.fetch("nope", tmp_path / "e")


def test_first_download_without_upstream_checksum_is_pinned(
    tmp_path: Path, file_server: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _Files.payloads["/plain.json"] = b"[1, 2, 3]"
    monkeypatch.setitem(
        acquire.SOURCES,
        "plain",
        acquire.DatasetSource(
            name="plain",
            url=f"{file_server}/plain.json",
            filename="plain.json",
            approx_bytes=9,
            checksum_algorithm="sha256",
            checksum="",
            license="t",
            homepage="h",
            description="d",
        ),
    )
    data = tmp_path / "data"
    path = acquire.fetch("plain", data)
    recorded = (data / "plain.json.sha256").read_text(encoding="utf-8").strip()
    assert recorded == hashlib.sha256(b"[1, 2, 3]").hexdigest()
    path.write_bytes(b"[1, 2, 3, 4]")  # the local file changes afterwards
    with pytest.raises(EvaluationError, match="expected"):
        acquire.fetch("plain", data)


def test_data_directory_resolution(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("RAGFORGE_DATA_DIR", raising=False)
    assert acquire.data_directory() == Path(".ragforge/data")
    monkeypatch.setenv("RAGFORGE_DATA_DIR", str(tmp_path))
    assert acquire.data_directory() == tmp_path
    assert acquire.data_directory(tmp_path / "x") == tmp_path / "x"
    assert set(acquire.SOURCES) >= {"scifact", "hotpotqa"}
    assert acquire.SOURCES["scifact"].checksum == "5f7d1de60b170fc8027bb7898e2efca1"


# --------------------------------------------------------------------------- charts


def test_bar_chart_is_well_formed_and_labels_values() -> None:
    import xml.etree.ElementTree as ET

    chart = svg.bar_chart(
        "Recall <by> system",
        "toy & n=3",
        ["bm25", "dense"],
        [svg.Series("Recall@1", [0.5, None]), svg.Series("Recall@5", [0.75, 1.0])],
        unit="%",
        maximum=1.0,
    )
    root = ET.fromstring(chart)
    assert root.tag.endswith("svg")
    assert "Recall &lt;by&gt; system" in chart
    for label in ("50.0%", "75.0%", "100.0%"):
        assert label in chart
    assert "n/a" in chart  # a missing value is shown, not drawn as zero
    assert chart.count("<title>") == 3  # one tooltip per drawn bar
    assert chart.count("<path") == 3
    with pytest.raises(ValueError, match="one to three series"):
        svg.bar_chart("t", "s", ["a"], [svg.Series(str(i), [1.0]) for i in range(4)])


def test_stacked_and_scatter_charts_are_well_formed() -> None:
    import xml.etree.ElementTree as ET

    stacked = svg.stacked_bar_chart(
        "Outcomes",
        "n=10",
        ["hybrid", "graph"],
        [
            svg.Series("answered", [7, 6]),
            svg.Series("abstained", [3, 0]),
            svg.Series("error", [0, 4]),
        ],
    )
    ET.fromstring(stacked)
    assert stacked.count("<title>") == 4  # zero-count segments are not drawn
    scatter = svg.scatter_chart(
        "Quality vs latency",
        "n=10",
        [("bm25", 1.0, 0.6), ("hybrid", 3.0, 0.7), ("rerank", 40.0, 0.7)],
        x_label="latency",
        y_label="nDCG@10",
        y_maximum=1.0,
    )
    ET.fromstring(scatter)
    assert scatter.count("<circle") == 3
    for name in ("bm25", "hybrid", "rerank"):
        assert f">{name}</text>" in scatter  # every point is labelled directly


def test_scatter_labels_stay_attached_to_their_points() -> None:
    import re
    import xml.etree.ElementTree as ET

    subtitle = "a deliberately long subtitle " * 6
    chart = svg.scatter_chart(
        "Quality vs calls",
        subtitle,
        [
            ("graph", 1.0, 0.50),
            ("agentic", 1.0, 0.50),
            ("advanced", 1.0, 0.47),
            ("multi-hop", 3.1, 0.7),
        ],
        x_label="calls",
        y_label="contains",
        y_maximum=1.0,
    )
    root = ET.fromstring(chart)
    # Coincident points share one dot and one combined label.
    assert chart.count("<circle") == 3
    assert ">graph, agentic</text>" in chart
    # The label that had to move is tied to its dot by a leader line.
    namespace = "{http://www.w3.org/2000/svg}"
    circles = {
        (float(c.get("cx", 0)), float(c.get("cy", 0))) for c in root.iter(f"{namespace}circle")
    }
    lines = re.findall(r'<line x1="([\d.]+)" y1="([\d.]+)" x2="[\d.]+" y2="[\d.]+"', chart)
    leaders = [(x, y) for x, y in lines if (float(x) - 6, float(y)) in circles]
    assert len(leaders) == 1  # exactly one label was moved, and it is anchored at its dot
    # The canvas is wide enough for the long subtitle.
    assert float(root.get("width", 0)) >= len(subtitle) * 5.8
