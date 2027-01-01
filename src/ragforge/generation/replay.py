"""Record and replay generator responses.

Two uses:

* **Deterministic regression tests** from real model output: wrap a real
  generator in :class:`RecordingGenerator` once, then replay the file in CI.
* **Out-of-process models**: when the model cannot be called from Python (for
  example a human or an agent answering a batch of prompts), run the pipeline
  with a :class:`ReplayGenerator`. Each request without a recorded response is
  appended to a *pending* file and raises ``ReplayMissError``. Answer the
  pending prompts, append them to the recording and run again. Multi-step
  strategies converge in as many rounds as they make model calls.

A recording is a JSON Lines file. Each line:
``{"key", "model", "purpose", "text", "prompt_tokens", "completion_tokens"}``.
The key is a hash of the model label, purpose, system prompt, user prompt and
sampling settings, so any prompt change is a miss, never a wrong replay.

Recordings and pending files contain full prompts, including retrieved
document text. Treat them like the corpus itself.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from ragforge.contracts.errors import ConfigError, ReplayMissError
from ragforge.contracts.generation import GenerationRequest, GenerationResponse, GeneratorIdentity
from ragforge.contracts.protocols import Generator


def load_recording(path: Path) -> dict[str, dict[str, Any]]:
    entries: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return entries
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ConfigError(f"{path}:{number}: invalid JSON in recording: {exc}") from exc
            if not isinstance(entry, dict) or not isinstance(entry.get("key"), str):
                raise ConfigError(f"{path}:{number}: recording entry needs a string 'key'")
            if not isinstance(entry.get("text"), str):
                raise ConfigError(f"{path}:{number}: recording entry needs a string 'text'")
            entries[entry["key"]] = entry
    return entries


def _append_line(path: Path, entry: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


class ReplayGenerator:
    """Serves recorded responses; unknown requests are queued and raise."""

    def __init__(
        self,
        path: Path,
        *,
        model: str,
        pending_path: Path | None = None,
        context_window: int = 200_000,
    ) -> None:
        self.path = path
        self.pending_path = pending_path or path.with_suffix(".pending.jsonl")
        self.context_window = context_window
        self.identity = GeneratorIdentity(provider="replay", model=model, kind="replay")
        self._entries = load_recording(path)
        self._pending_keys = set(load_pending_keys(self.pending_path))
        self._lock = threading.Lock()

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        key = request.key(self.identity.model)
        entry = self._entries.get(key)
        if entry is None:
            with self._lock:
                if key not in self._pending_keys:
                    self._pending_keys.add(key)
                    _append_line(
                        self.pending_path,
                        {
                            "key": key,
                            "model": self.identity.model,
                            "purpose": request.purpose.value,
                            "max_output_tokens": request.max_output_tokens,
                            "system": request.system,
                            "prompt": request.prompt,
                        },
                    )
            raise ReplayMissError(key)
        return GenerationResponse(
            text=entry["text"],
            model=str(entry.get("model") or self.identity.model),
            finish_reason="stop",
            prompt_tokens=_int_or_none(entry.get("prompt_tokens")),
            completion_tokens=_int_or_none(entry.get("completion_tokens")),
        )

    def close(self) -> None:
        """Nothing to release."""


class RecordingGenerator:
    """Wraps a generator and appends every response to a recording file."""

    def __init__(self, inner: Generator, path: Path) -> None:
        self._inner = inner
        self.path = path
        self.identity = inner.identity
        self.context_window = inner.context_window
        self._lock = threading.Lock()

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        response = self._inner.generate(request)
        entry = {
            "key": request.key(self.identity.model),
            "model": response.model,
            "purpose": request.purpose.value,
            "text": response.text,
            "prompt_tokens": response.prompt_tokens,
            "completion_tokens": response.completion_tokens,
        }
        with self._lock:
            _append_line(self.path, entry)
        return response

    def close(self) -> None:
        self._inner.close()


def load_pending_keys(path: Path) -> list[str]:
    if not path.is_file():
        return []
    keys: list[str] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                keys.append(str(json.loads(line)["key"]))
    return keys


def _int_or_none(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None
