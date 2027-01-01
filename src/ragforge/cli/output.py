"""Shared CLI output helpers."""

from __future__ import annotations

import json
import sys
from typing import Any

from pydantic import BaseModel

EXIT_OK = 0
EXIT_FAILURE = 1
EXIT_USAGE = 2
EXIT_PARTIAL = 3


def _configure_stdout() -> None:
    """Emit UTF-8 regardless of the Windows console code page."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def emit(text: str) -> None:
    _configure_stdout()
    print(text)


def emit_json(payload: Any) -> None:
    if isinstance(payload, BaseModel):
        payload = payload.model_dump(mode="json")
    emit(json.dumps(payload, indent=2, ensure_ascii=False))


def fail(message: str, code: int) -> int:
    _configure_stdout()
    print(f"error: {message}", file=sys.stderr)
    return code
