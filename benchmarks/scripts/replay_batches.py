#!/usr/bin/env python
"""Prepare and import batches for a model that is answered out of process.

A benchmark that uses the ``replay`` generation provider queues every unseen
request in ``<recording>.pending.jsonl``. This script turns that queue into
small batch files for whoever (or whatever) answers them, and imports the
answers back into the recording.

    # 1. run the benchmark; unanswered prompts are queued
    ragforge benchmark run --config <config> --output <run> [--resume]
    # 2. split the queue into batches
    python benchmarks/scripts/replay_batches.py split <recording> --work <dir> --size 12
    # 3. answer each batch-NNN.jsonl, writing answers-NNN.jsonl:
    #    one JSON object per line, {"n": <line number in the batch>, "text": "<reply>"}
    # 4. import the answers, then resume the run
    python benchmarks/scripts/replay_batches.py merge <recording> --work <dir> --model <label>

Each batch line has ``n`` (1-based line number), ``purpose``, ``system``,
``prompt`` and ``max_output_tokens``. Replay keys stay in a separate index
file, so whoever answers never has to copy them.

A batch holds prompts of one purpose only and never two prompts about the
same question, so answering one prompt cannot leak evidence or a draft answer
into another. Batch and pending files contain full prompts including
retrieved passages; keep them out of version control.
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
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _write(path: Path, entries: list[dict]) -> None:
    text = "".join(json.dumps(entry, ensure_ascii=False) + "\n" for entry in entries)
    path.write_text(text, encoding="utf-8", newline="\n")


def _question_of(entry: dict) -> str:
    matches = _QUESTION.findall(entry["prompt"])
    return matches[-1].strip().lower() if matches else entry["key"]


def split(recording: Path, work: Path, size: int) -> int:
    answered = {entry["key"] for entry in _read(recording)}
    pending = _read(recording.with_suffix(".pending.jsonl"))
    unique = list({e["key"]: e for e in pending if e["key"] not in answered}.values())
    work.mkdir(parents=True, exist_ok=True)
    for pattern in ("batch-*.jsonl", "answers-*.jsonl", "index-*.json"):
        for stale in work.glob(pattern):
            stale.unlink()
    batches: list[list[dict]] = []
    for entry in unique:
        question = _question_of(entry)
        for batch in batches:
            same_purpose = batch[0]["purpose"] == entry["purpose"]
            distinct = all(_question_of(other) != question for other in batch)
            if same_purpose and distinct and len(batch) < size:
                batch.append(entry)
                break
        else:
            batches.append([entry])
    for number, batch in enumerate(batches, start=1):
        _write(
            work / f"batch-{number:03d}.jsonl",
            [
                {
                    "n": position,
                    "purpose": entry["purpose"],
                    "max_output_tokens": entry["max_output_tokens"],
                    "system": entry["system"],
                    "prompt": entry["prompt"],
                }
                for position, entry in enumerate(batch, start=1)
            ],
        )
        index = {str(position): entry["key"] for position, entry in enumerate(batch, start=1)}
        (work / f"index-{number:03d}.json").write_text(json.dumps(index), encoding="utf-8")
    by_purpose: dict[str, int] = {}
    for entry in unique:
        by_purpose[entry["purpose"]] = by_purpose.get(entry["purpose"], 0) + 1
    print(f"{len(unique)} prompts to answer in {len(batches)} batches: {by_purpose}")
    return 0


def merge(recording: Path, work: Path, model: str) -> int:
    pending = {entry["key"]: entry for entry in _read(recording.with_suffix(".pending.jsonl"))}
    answered = {entry["key"] for entry in _read(recording)}
    accepted = 0
    missing = 0
    problems: list[str] = []
    recording.parent.mkdir(parents=True, exist_ok=True)
    with recording.open("a", encoding="utf-8", newline="\n") as out:
        for index_path in sorted(work.glob("index-*.json")):
            number = index_path.stem.split("-")[1]
            keys = json.loads(index_path.read_text(encoding="utf-8"))
            answers_path = work / f"answers-{number}.jsonl"
            replies: dict[str, str] = {}
            if answers_path.is_file():
                lines = answers_path.read_text(encoding="utf-8").splitlines()
                for line_number, line in enumerate(lines, start=1):
                    if not line.strip():
                        continue
                    try:
                        answer = json.loads(line)
                        position, text = str(int(answer["n"])), answer["text"]
                    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                        problems.append(f"{answers_path.name}:{line_number}: need n and text")
                        continue
                    if position not in keys or not isinstance(text, str):
                        problems.append(f"{answers_path.name}:{line_number}: no such line number")
                        continue
                    replies[position] = text
            for position, key in keys.items():
                if key in answered:
                    continue
                if position not in replies:
                    missing += 1
                    continue
                answered.add(key)
                record = {
                    "key": key,
                    "model": model,
                    "purpose": pending[key]["purpose"],
                    "text": replies[position].strip(),
                }
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                accepted += 1
    print(f"imported {accepted} answers; {missing} prompts of this round still unanswered")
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
