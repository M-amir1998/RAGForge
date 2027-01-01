from __future__ import annotations

import os
from pathlib import Path

import pytest

from ragforge.contracts.errors import (
    DocumentTooLargeError,
    IngestionError,
    UnsafePathError,
    UnsupportedDocumentError,
)
from ragforge.ingestion import default_loaders, discover

LIMIT = 1_000_000


def _pdf_with_text(pages: list[str]) -> bytes:
    """Build a minimal valid PDF with one text line per page."""
    objects: list[bytes] = []
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(len(pages)))
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode())
    font_number = 3 + 2 * len(pages)
    for index, text in enumerate(pages):
        content_number = 4 + 2 * index
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Contents {content_number} 0 R "
            f"/Resources << /Font << /F1 {font_number} 0 R >> >> >>".encode()
        )
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
        objects.append(b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream))
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    return bytes(out)


def test_text_loader_normalizes_and_builds_stable_id(tmp_path: Path) -> None:
    path = tmp_path / "notes.txt"
    path.write_bytes("\ufeffFirst line\r\nSecond line  \r\n".encode())
    document = default_loaders().load(path, source="docs/notes.txt", max_bytes=LIMIT)
    assert document.text == "First line\nSecond line"
    assert document.source == "docs/notes.txt"
    assert document.media_type == "text/plain"
    assert document.metadata == {"suffix": ".txt"}
    again = default_loaders().load(path, source="docs/notes.txt", max_bytes=LIMIT)
    assert again.document_id == document.document_id


def test_markdown_loader_uses_first_h1_as_title(tmp_path: Path) -> None:
    path = tmp_path / "guide.md"
    path.write_text("intro\n\n# Retry guide #\n\n## Details\n", encoding="utf-8")
    document = default_loaders().load(path, source="guide.md", max_bytes=LIMIT)
    assert document.title == "Retry guide"
    assert document.media_type == "text/markdown"


def test_html_loader_keeps_visible_text_only(tmp_path: Path) -> None:
    path = tmp_path / "page.html"
    path.write_text(
        "<html><head><title> Status &amp; Limits </title><style>p{color:red}</style></head>"
        "<body><h1>Limits</h1><p>At most <b>50</b> messages.</p>"
        "<script>alert('never shown')</script><ul><li>One</li><li>Two</li></ul></body></html>",
        encoding="utf-8",
    )
    document = default_loaders().load(path, source="page.html", max_bytes=LIMIT)
    assert document.title == "Status & Limits"
    assert "alert" not in document.text
    assert "color:red" not in document.text
    assert "At most 50 messages." in document.text
    assert document.text.index("One") < document.text.index("Two")


def test_pdf_loader_extracts_text_and_page_starts(tmp_path: Path) -> None:
    path = tmp_path / "manual.pdf"
    path.write_bytes(_pdf_with_text(["Backups run every 6 hours.", "Retention is 35 days."]))
    document = default_loaders().load(path, source="manual.pdf", max_bytes=LIMIT)
    assert "Backups run every 6 hours." in document.text
    assert "Retention is 35 days." in document.text
    assert document.media_type == "application/pdf"
    assert len(document.page_starts) == 2
    second_page = document.text[document.page_starts[1] :]
    assert second_page.startswith("Retention")


def test_pdf_loader_rejects_corrupt_and_textless_files(tmp_path: Path) -> None:
    corrupt = tmp_path / "corrupt.pdf"
    corrupt.write_bytes(b"%PDF-1.4\nthis is not a pdf body")
    with pytest.raises(IngestionError):
        default_loaders().load(corrupt, source="corrupt.pdf", max_bytes=LIMIT)
    empty = tmp_path / "scan.pdf"
    empty.write_bytes(_pdf_with_text([""]))
    with pytest.raises(IngestionError, match="no extractable text"):
        default_loaders().load(empty, source="scan.pdf", max_bytes=LIMIT)


def test_loader_failures_are_typed(tmp_path: Path) -> None:
    loaders = default_loaders()
    binary = tmp_path / "data.txt"
    binary.write_bytes(b"\xff\xfe\x00broken")
    with pytest.raises(IngestionError, match="not valid UTF-8"):
        loaders.load(binary, source="data.txt", max_bytes=LIMIT)
    big = tmp_path / "big.md"
    big.write_text("x" * 200, encoding="utf-8")
    with pytest.raises(DocumentTooLargeError, match="limit is 100 bytes"):
        loaders.load(big, source="big.md", max_bytes=100)
    image = tmp_path / "logo.png"
    image.write_bytes(b"\x89PNG")
    with pytest.raises(UnsupportedDocumentError, match=r"supported: .*\.md"):
        loaders.load(image, source="logo.png", max_bytes=LIMIT)
    with pytest.raises(IngestionError):
        loaders.load(tmp_path / "missing.txt", source="missing.txt", max_bytes=LIMIT)


def test_discover_is_sorted_relative_and_skips_hidden(tmp_path: Path) -> None:
    root = tmp_path / "corpus"
    (root / "b").mkdir(parents=True)
    (root / ".git").mkdir()
    (root / "b" / "two.md").write_text("2", encoding="utf-8")
    (root / "a.md").write_text("1", encoding="utf-8")
    (root / ".hidden.md").write_text("x", encoding="utf-8")
    (root / ".git" / "config.txt").write_text("x", encoding="utf-8")
    single = tmp_path / "single.txt"
    single.write_text("s", encoding="utf-8")

    files, problems = discover([root, single, tmp_path / "nope"])

    assert [item.source for item in files] == ["corpus/a.md", "corpus/b/two.md", "single.txt"]
    assert all(str(tmp_path) not in item.source for item in files)
    assert [source for source, _ in problems] == [str(tmp_path / "nope")]


def test_discover_refuses_symlinks_that_leave_the_root(tmp_path: Path) -> None:
    outside = tmp_path / "secret.txt"
    outside.write_text("do not read", encoding="utf-8")
    root = tmp_path / "corpus"
    root.mkdir()
    try:
        os.symlink(outside, root / "link.txt")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks cannot be created on this machine without extra privileges")
    files, problems = discover([root])
    assert files == []
    assert len(problems) == 1
    assert isinstance(problems[0][1], UnsafePathError)
