"""Document loaders for local files.

Loaders only read local paths handed to them by the ingestion layer. Nothing
here fetches URLs: remote ingestion is intentionally not implemented (it needs
SSRF defences and allowlists that are out of scope for this release).
"""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path

from ragforge.contracts.errors import (
    DocumentTooLargeError,
    IngestionError,
    MissingExtraError,
    UnsupportedDocumentError,
)
from ragforge.contracts.ids import document_id_for_source
from ragforge.contracts.models import Document, Metadata
from ragforge.contracts.protocols import DocumentLoader
from ragforge.text.normalize import normalize_text

_MD_TITLE = re.compile(r"^#\s+(.+?)\s*#*\s*$", re.MULTILINE)


def read_utf8(path: Path, max_bytes: int) -> str:
    """Read a UTF-8 file, enforcing the size limit before reading it all."""
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise IngestionError(f"cannot stat file: {exc}") from exc
    if size > max_bytes:
        raise DocumentTooLargeError(f"file is {size} bytes; limit is {max_bytes} bytes")
    try:
        return path.read_bytes().decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise IngestionError(f"not valid UTF-8 text (byte {exc.start}): {exc.reason}") from exc
    except OSError as exc:
        raise IngestionError(f"cannot read file: {exc}") from exc


def _document(source: str, text: str, title: str | None, media_type: str) -> Document:
    metadata: Metadata = {"suffix": Path(source).suffix.lower()}
    return Document(
        document_id=document_id_for_source(source),
        text=normalize_text(text),
        source=source,
        title=title,
        media_type=media_type,
        metadata=metadata,
    )


class TextLoader:
    """Plain UTF-8 text."""

    suffixes: tuple[str, ...] = (".txt", ".text", ".rst")

    def load(self, path: Path, *, source: str, max_bytes: int) -> Document:
        text = read_utf8(path, max_bytes)
        return _document(source, text, None, "text/plain")


class MarkdownLoader:
    """Markdown kept as source text (headings drive structure-aware chunking)."""

    suffixes: tuple[str, ...] = (".md", ".markdown")

    def load(self, path: Path, *, source: str, max_bytes: int) -> Document:
        text = read_utf8(path, max_bytes)
        match = _MD_TITLE.search(text)
        return _document(source, text, match.group(1) if match else None, "text/markdown")


class _TextExtractor(HTMLParser):
    """Collects visible text; ignores scripts, styles and markup.

    Uses the standard-library parser, which never executes scripts or loads
    external resources.
    """

    _SKIP = frozenset({"script", "style", "noscript", "template", "svg", "head"})
    _BLOCK = frozenset(
        {"p", "div", "section", "article", "br", "li", "tr", "table", "ul", "ol", "pre"}
        | {f"h{level}" for level in range(1, 7)}
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title_parts: list[str] = []
        self._skip_depth = 0
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "title":
            self._in_title = True
        elif tag in self._SKIP:
            self._skip_depth += 1
        if tag in self._BLOCK:
            self.parts.append("\n\n" if tag != "br" else "\n")

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
        elif tag in self._SKIP and self._skip_depth:
            self._skip_depth -= 1
        if tag in self._BLOCK:
            self.parts.append("\n\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)
        elif not self._skip_depth:
            self.parts.append(data)


class HtmlLoader:
    """Visible text of an HTML file. Layout, tables and links are flattened."""

    suffixes: tuple[str, ...] = (".html", ".htm")

    def load(self, path: Path, *, source: str, max_bytes: int) -> Document:
        extractor = _TextExtractor()
        extractor.feed(read_utf8(path, max_bytes))
        extractor.close()
        text = re.sub(r"[ \t]+", " ", "".join(extractor.parts))
        text = re.sub(r" ?\n ?", "\n", text)
        title = " ".join("".join(extractor.title_parts).split()) or None
        return _document(source, text, title, "text/html")


class PdfLoader:
    """Text layer of a PDF via ``pypdf`` (``pdf`` extra).

    Limitations: scanned pages without a text layer yield nothing (no OCR);
    tables and multi-column reading order are often scrambled; only page
    numbers are recorded as provenance, never byte offsets.
    """

    suffixes: tuple[str, ...] = (".pdf",)

    def load(self, path: Path, *, source: str, max_bytes: int) -> Document:
        try:
            from pypdf import PdfReader
            from pypdf.errors import PyPdfError
        except ImportError as exc:
            raise MissingExtraError("PDF ingestion", "pdf") from exc
        size = path.stat().st_size
        if size > max_bytes:
            raise DocumentTooLargeError(f"file is {size} bytes; limit is {max_bytes} bytes")
        try:
            reader = PdfReader(str(path))
            pages = [normalize_text(page.extract_text() or "") for page in reader.pages]
        except (PyPdfError, ValueError, KeyError, OSError) as exc:
            raise IngestionError(f"cannot parse PDF: {exc}") from exc
        if not any(pages):
            raise IngestionError("PDF has no extractable text layer (scanned PDFs need OCR)")
        page_starts: list[int] = []
        offset = 0
        for page in pages:
            page_starts.append(offset)
            offset += len(page) + 2  # pages are joined with a blank line
        document = _document(source, "\n\n".join(pages), None, "application/pdf")
        # normalize_text strips only the ends; offsets stay valid when the first
        # page is non-empty. If it is empty, page provenance would be shifted,
        # so it is dropped rather than reported wrongly.
        if pages[0]:
            return document.model_copy(update={"page_starts": tuple(page_starts)})
        return document


class LoaderRegistry:
    """Maps file suffixes to loaders. Register custom loaders with :meth:`register`."""

    def __init__(self) -> None:
        self._by_suffix: dict[str, DocumentLoader] = {}

    def register(self, loader: DocumentLoader) -> None:
        for suffix in loader.suffixes:
            self._by_suffix[suffix.lower()] = loader

    @property
    def suffixes(self) -> tuple[str, ...]:
        return tuple(sorted(self._by_suffix))

    def load(self, path: Path, *, source: str, max_bytes: int) -> Document:
        loader = self._by_suffix.get(path.suffix.lower())
        if loader is None:
            supported = ", ".join(self.suffixes)
            raise UnsupportedDocumentError(
                f"unsupported file type {path.suffix or '<none>'!r}; supported: {supported}"
            )
        return loader.load(path, source=source, max_bytes=max_bytes)


def default_loaders() -> LoaderRegistry:
    registry = LoaderRegistry()
    for loader in (TextLoader(), MarkdownLoader(), HtmlLoader(), PdfLoader()):
        registry.register(loader)
    return registry
