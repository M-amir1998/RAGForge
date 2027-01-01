"""Safe, deterministic discovery of input files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ragforge.contracts.errors import IngestionError, UnsafePathError


@dataclass(frozen=True)
class InputFile:
    """A file to ingest and the logical, machine-independent name it is stored under."""

    path: Path
    source: str


def discover(inputs: list[Path]) -> tuple[list[InputFile], list[tuple[str, IngestionError]]]:
    """Expand files and directories into a sorted list of input files.

    ``source`` is ``<root name>/<posix path relative to the root>`` for
    directory inputs and the bare file name for file inputs. It never contains
    an absolute path, so document ids are identical across machines.

    Hidden files and directories (dot-prefixed) are skipped. A symlink that
    resolves outside its input root is reported as unsafe rather than followed.
    """
    files: list[InputFile] = []
    problems: list[tuple[str, IngestionError]] = []
    for raw in inputs:
        if not raw.exists():
            problems.append((str(raw), IngestionError("path does not exist")))
        elif raw.is_file():
            files.append(InputFile(path=raw, source=raw.name))
        else:
            _walk(raw, files, problems)
    return files, problems


def _walk(root: Path, files: list[InputFile], problems: list[tuple[str, IngestionError]]) -> None:
    resolved_root = root.resolve()
    root_name = resolved_root.name or "root"
    for path in sorted(root.rglob("*"), key=lambda item: item.as_posix()):
        relative = path.relative_to(root)
        if any(part.startswith(".") for part in relative.parts) or not path.is_file():
            continue
        source = f"{root_name}/{relative.as_posix()}"
        if not path.resolve().is_relative_to(resolved_root):
            problems.append((source, UnsafePathError("symlink points outside the input root")))
            continue
        files.append(InputFile(path=path, source=source))
