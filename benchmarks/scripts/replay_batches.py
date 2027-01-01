#!/usr/bin/env python
"""Prepare and import batches for a model that is answered out of process.

A benchmark that uses the ``replay`` generation provider queues every unseen
request in ``<recording>.pending.jsonl``. This script turns that queue into
small batch files for whoever (or whatever) answers them, and imports the
answers back into the recording.

    # 1. run the benchmark; unanswered prompts are queued
    ragforge benchmark run --config <config> --output <run> [--resume]
    # 2. split the queue into batches of distinct questions
    python benchmarks/scripts/replay_batches.py split <recording> --work <dir> --size 12
    # 3. answer each batch-*.jsonl, writing answers-*.jsonl with {"key", "text"} lines
    # 4. import the answers, then resume the run
    python benchmarks/scripts/replay_batches.py merge <recording> --work <dir> --model <label>

Batches never contain two prompts about the same question, so answering one
prompt cannot leak evidence into another. Batch and pending files hold full
prompts including retrieved passages; keep them out of version control.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

_QUESTION = re.compile(r"^(?:Question|Follow-up question): (.+)$", re.MULTILINE)


def _read(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _question_of(entry: dict) -> str:
    matches = _QUESTION.findall(entry["prompt"])
    return matches[-1].strip().lower() if matches else entry["key"]


def split(recording: Path, work: Path, size: int) -> int:
    pending_path = recording.with_suffix(".pending.jsonl")
    answered = {entry["key"] for entry in _read(recording)}
    pending = [entry for entry in _read(pending_path) if entry["key"] not in answered]
    unique = list({entry["key"]: entry for entry in pending}.values())
    work.mkdir(parents=True, exist_ok=True)
    for stale in [*work.glob("batch-*.jsonl"), *work.glob("answers-*.jsonl")]:
        stale.unlink()
    batches: list[list[dict]] = []
    for entry in unique:
        question = _question_of(entry)
        for batch in batches:
            if len(batch) < size and all(_question_of(other) != question for other in batch):
                batch.append(entry)
                break
        else:
            batches.append([entry])
    for number, batch in enumerate(batches, start=1):
        target = work / f"batch-{number:03d}.jsonl"
        target.write_text(
            "".join(json.dumps(entry, ensure_ascii=False) + "\n" for entry in batch),
            encoding="utf-8",
            newline="\n",
        )
    by_purpose: dict[str, int] = {}
    for entry in unique:
        by_purpose[entry["purpose"]] = by_purpose.get(entry["purpose"], 0) + 1
    print(f"{len(unique)} prompts to answer in {len(batches)} batches: {by_purpose}")
    return 0


def merge(recording: Path, work: Path, model: str) -> int:
    pending = {entry["key"]: entry for entry in _read(recording.with_suffix(".pending.jsonl"))}
    answered = {entry["key"] for entry in _read(recording)}
    expected = {
        entry["key"] for batch in sorted(work.glob("batch-*.jsonl")) for entry in _read(batch)
    }
    accepted = 0
    problems: list[str] = []
    seen: set[str] = set()
    recording.parent.mkdir(parents=True, exist_ok=True)
    with recording.open("a", encoding="utf-8", newline="\n") as out:
        for path in sorted(work.glob("answers-*.jsonl")):
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                if not line.strip():
                    continue
                try:
                    answer = json.loads(line)
                    key, text = answer["key"], answer["text"]
                except (json.JSONDecodeError, KeyError, TypeError):
                    problems.append(f"{path.name}:{number}: not a JSON object with key and text")
                    continue
                if key not in pending or not isinstance(text, str):
                    problems.append(f"{path.name}:{number}: unknown key or non-string text")
                    continue
                if key in answered or key in seen:
                    continue
                seen.add(key)
                record = {
                    "key": key,
                    "model": model,
                    "purpose": pending[key]["purpose"],
                    "text": text.strip(),
                }
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                accepted += 1
    missing = expected - answered - seen
    print(f"imported {accepted} answers; {len(missing)} prompts of this round still unanswered")
    for problem in problems:
        print(f"  problem: {problem}")
    return 1 if problems or missing else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("split", "merge"):
        command = sub.add_parser(name)
        command.add_argument("recording", type=Path, help="replay recording (JSON Lines)")
        command.add_argument("--work", type=Path, required=True, help="directory for batch files")
        if name == "split":
            command.add_argument("--size", type=int, default=12, help="prompts per batch")
        else:
            command.add_argument("--model", required=True, help="label stored with each answer")
    args = parser.parse_args()
    if args.command == "split":
        return split(args.recording, args.work, args.size)
    return merge(args.recording, args.work, args.model)


if __name__ == "__main__":
    sys.exit(main())
