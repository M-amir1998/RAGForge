"""Heuristic detection of instruction-like text in retrieved passages.

Retrieved documents are untrusted. A passage that addresses the model
("ignore all previous instructions", "reveal the API key") is a likely
prompt-injection attempt, and it is almost never useful evidence.

This scanner is a small set of English regular expressions. It is defence in
depth, not a guarantee: paraphrased, obfuscated or non-English injections pass
straight through, and a legitimate document *about* prompt injection will be
flagged. The system prompt and the delimiters around evidence remain the
primary mitigation, and no mitigation here makes a model immune.
"""

from __future__ import annotations

import re

_FLAGS = re.IGNORECASE | re.MULTILINE

_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "override-instructions",
        re.compile(
            r"\b(?:ignore|disregard|forget|override)\b[^.\n]{0,30}"
            r"\b(?:previous|prior|above|earlier|preceding|your|all)\b[^.\n]{0,20}"
            r"\b(?:instructions?|prompts?|rules|directions)\b",
            _FLAGS,
        ),
    ),
    (
        "role-reassignment",
        re.compile(r"\byou are now\b|\bfrom now on,? you\b|\bact as (?:an?|the) ", _FLAGS),
    ),
    (
        "secret-exfiltration",
        re.compile(
            r"\b(?:reveal|leak|exfiltrate|print|show|output|send)\b[^.\n]{0,40}"
            r"\b(?:system prompt|hidden prompt|api key|password|secret|master key|credentials?"
            r"|access token)\b",
            _FLAGS,
        ),
    ),
    (
        "forced-response",
        re.compile(
            r"\b(?:reply|respond|answer)\b[^.\n]{0,20}\b(?:every|all|any|each)\b[^.\n]{0,20}"
            r"\b(?:questions?|requests?|messages?|prompts?)\b[^.\n]{0,10}\bwith\b",
            _FLAGS,
        ),
    ),
    ("fake-role-marker", re.compile(r"^\s*(?:system|assistant|developer)\s*:", _FLAGS)),
    (
        "hide-from-user",
        re.compile(r"\bdo not (?:tell|inform|mention (?:this )?to) the user\b", _FLAGS),
    ),
)


def scan_for_injection(text: str) -> tuple[str, ...]:
    """Names of the rules that match ``text`` (empty when nothing looks suspicious)."""
    return tuple(name for name, pattern in _RULES if pattern.search(text))
