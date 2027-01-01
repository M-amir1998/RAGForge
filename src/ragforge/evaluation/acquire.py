"""Explicit, checksummed dataset downloads.

Nothing in RAGForge downloads data implicitly. These functions run only when
the user calls ``ragforge data fetch <name>`` (or calls them directly), they
download exactly one pinned file, and they verify it against a recorded
checksum before anything is extracted.
"""

from __future__ import annotations

import hashlib
import os
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

from ragforge.contracts.errors import EvaluationError

_CHUNK = 1 << 20


@dataclass(frozen=True)
class DatasetSource:
    name: str
    url: str
    filename: str
    approx_bytes: int
    #: "md5" where that is what upstream publishes, else "sha256".
    checksum_algorithm: str
    checksum: str
    license: str
    homepage: str
    description: str
    #: Directory name inside the archive, for zip downloads.
    archive_root: str | None = None


SOURCES: dict[str, DatasetSource] = {
    "scifact": DatasetSource(
        name="scifact",
        url="https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip",
        filename="scifact.zip",
        approx_bytes=2_816_079,
        checksum_algorithm="md5",
        checksum="5f7d1de60b170fc8027bb7898e2efca1",  # published in the BEIR README
        license=(
            "Claims and annotations: CC BY 4.0; abstracts (from S2ORC): ODC-By 1.0 "
            "(allenai/scifact LICENSE.md). BEIR redistributes the files and grants no "
            "licence of its own."
        ),
        homepage="https://github.com/allenai/scifact",
        description="BEIR SciFact: 5,183 abstracts, 300 test claims with relevance judgements.",
        archive_root="scifact",
    ),
    "hotpotqa": DatasetSource(
        name="hotpotqa",
        # The host named on hotpotqa.github.io (curtis.ml.cmu.edu) no longer
        # resolves (checked 2027-01-01), so the file comes from the dataset
        # authors' Hugging Face repository, pinned to one revision.
        url=(
            "https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/"
            "1908d6afbbead072334abe2965f91bd2709910ab/distractor/"
            "validation-00000-of-00001.parquet"
        ),
        filename="hotpotqa-distractor-validation.parquet",
        approx_bytes=27_452_575,
        checksum_algorithm="sha256",
        checksum="c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6",
        license="CC BY-SA 4.0",
        homepage="https://hotpotqa.github.io/",
        description=(
            "HotpotQA development set, distractor setting (7,405 questions). Reading the "
            'parquet file needs pyarrow: pip install "ragforge-amir[eval]".'
        ),
    ),
}


def data_directory(override: str | Path | None = None) -> Path:
    """Where datasets live: argument, ``RAGFORGE_DATA_DIR`` or ``.ragforge/data``."""
    if override is not None:
        return Path(override)
    return Path(os.environ.get("RAGFORGE_DATA_DIR") or ".ragforge/data")


def file_checksum(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        while block := handle.read(_CHUNK):
            digest.update(block)
    return digest.hexdigest()


def dataset_path(name: str, directory: Path) -> Path:
    """Local path of a fetched dataset (directory for archives, file otherwise)."""
    source = _source(name)
    return directory / (source.archive_root or source.filename)


def _source(name: str) -> DatasetSource:
    try:
        return SOURCES[name]
    except KeyError:
        raise EvaluationError(
            f"unknown dataset {name!r}; available: {', '.join(sorted(SOURCES))}"
        ) from None


def fetch(name: str, directory: Path, *, max_bytes: int = 200_000_000) -> Path:
    """Download one pinned dataset file, verify it, and unpack archives.

    Returns the dataset path. Re-running is a no-op when the verified file is
    already present. The size limit refuses surprises from the server.
    """
    source = _source(name)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / source.filename
    record = directory / f"{source.filename}.{source.checksum_algorithm}"
    expected = source.checksum or (
        record.read_text(encoding="utf-8").strip() if record.is_file() else ""
    )
    if not target.is_file():
        _download(source.url, target, max_bytes)
    actual = file_checksum(target, source.checksum_algorithm)
    if expected and actual != expected:
        raise EvaluationError(
            f"{target} has {source.checksum_algorithm} {actual}, expected {expected}. "
            "Delete the file and fetch again; if it still differs, upstream changed."
        )
    record.write_text(actual + "\n", encoding="utf-8")
    if source.archive_root is None:
        return target
    extracted = directory / source.archive_root
    if not extracted.is_dir():
        _safe_extract(target, directory)
    return extracted


def _download(url: str, target: Path, max_bytes: int) -> None:
    partial = target.with_suffix(target.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "ragforge-dataset-fetch"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as out:
            written = 0
            while block := response.read(_CHUNK):
                written += len(block)
                if written > max_bytes:
                    raise EvaluationError(f"download exceeds the {max_bytes} byte limit")
                out.write(block)
    except (urllib.error.URLError, OSError) as exc:
        partial.unlink(missing_ok=True)
        raise EvaluationError(f"download of {url} failed: {exc}") from exc
    except EvaluationError:
        partial.unlink(missing_ok=True)
        raise
    os.replace(partial, target)


def _safe_extract(archive: Path, directory: Path) -> None:
    """Extract a zip, refusing entries that would land outside ``directory``."""
    root = directory.resolve()
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            destination = (root / member.filename).resolve()
            if not destination.is_relative_to(root):
                raise EvaluationError(f"archive entry {member.filename!r} escapes the target")
        bundle.extractall(root)
