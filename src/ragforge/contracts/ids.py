"""Stable, content-derived identifiers.

IDs are pure functions of their inputs, so ingesting the same content twice
produces the same IDs on every platform and re-ingestion is idempotent.
"""

from __future__ import annotations

import hashlib
import re

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def content_hash(text: str) -> str:
    """Hash of normalized document text; identifies a document version."""
    return sha256_hex(text)


def document_id_for_source(source: str) -> str:
    """Derive a document id from a logical source name (relative path, URL...).

    The id keeps a readable, filename-safe slug and appends a short hash of the
    full source so two different sources can never collide on the slug alone.
    """
    normalized = source.replace("\\", "/").strip()
    slug = _UNSAFE.sub("-", normalized).strip("-.")[-48:] or "doc"
    return f"{slug}-{sha256_hex(normalized)[:10]}"


def chunk_id_for(document_id: str, document_hash: str, start: int, end: int) -> str:
    """Chunk id bound to the document *version* and the exact character span.

    A changed document gets new chunk ids, so stale chunks can never be
    mistaken for current ones.
    """
    digest = sha256_hex(f"{document_id}\x1f{document_hash}\x1f{start}\x1f{end}")[:16]
    return f"{document_id}:{digest}"


def stable_hash(*parts: str) -> str:
    """Order-sensitive hash of several strings (manifests, cache keys)."""
    hasher = hashlib.sha256()
    for part in parts:
        hasher.update(part.encode("utf-8"))
        hasher.update(b"\x1f")
    return hasher.hexdigest()
