#!/usr/bin/env python
"""Generate docs/architecture/traces.md from real runs on the demo corpus.

    python scripts/make_traces.py

Each strategy answers one question with the deterministic demo components;
the recorded trace events are written out as tables. Re-run after changing a
strategy so the document keeps matching the code.
"""

from __future__ import annotations

import re
import tempfile
from importlib import resources
from pathlib import Path
from typing import Any

from ragforge import PipelineConfig, RAGPipeline

ROOT = Path(__file__).resolve().parent.parent
#: Chunk ids of the demo corpus: "documents-<file>-<10 hex>:<16 hex>".
_CHUNK_ID = re.compile(r"documents-(.+)-[0-9a-f]{10}:([0-9a-f]{16})")
HOP = "Who leads the team that maintains the Ledger database?"
FACT = "How often is a full backup of the Ledger database taken?"
MISSING = "Which cloud provider hosts the Helios platform?"

#: (strategy, question, what to look for in the trace)
CASES: list[tuple[str, str, str]] = [
    ("naive", FACT, "One dense retrieval, one context, one generation call."),
    ("hybrid", FACT, "One hybrid retrieval: BM25 and dense lists fused by rank (RRF)."),
    (
        "advanced",
        FACT,
        "The keyword rewrite adds a second query; both result lists are fused, then the "
        "lexical reranker reorders the candidates before the context is assembled.",
    ),
    (
        "graph",
        HOP,
        "After the seed retrieval the graph is expanded from the top seeds (`anchors`). "
        "`reached` lists each chunk with the entities and relations that led to it; the "
        "bridge passage about Team Lyra is reached through the entity of the same name.",
    ),
    (
        "corrective",
        MISSING,
        "The first grade is not `sufficient`, so the query is rewritten and BM25 and dense "
        "retrieval run again. The second grade is still `insufficient`, so the strategy "
        "abstains without calling the generator (`llm_calls` stays 0).",
    ),
    (
        "self-eval",
        FACT,
        "The draft is checked sentence by sentence (`support-check`). It is accepted in "
        "round 0, so no revision is needed. With a real model an unsupported sentence "
        "would trigger `generate:revise` and a second check.",
    ),
    (
        "adaptive",
        HOP,
        "The router classifies the question as `multi_step` because the rule decomposer "
        "finds two sub-questions, then delegates to the multi-hop flow.",
    ),
    (
        "agentic",
        MISSING,
        "The rule planner searches, inspects (grades) the evidence, and escalates step by "
        "step: keyword search on BM25, graph expansion, rerank. Every tool call is logged "
        "with its observation. The final grade is insufficient, so the agent finishes with "
        "`answerable: false` and the run abstains.",
    ),
    (
        "multi-hop",
        HOP,
        "The question is split into two sub-questions. Hop 1 retrieves for the first and "
        "generates a short intermediate answer, which replaces `#1` in the second "
        "sub-question (`resolved: true`). The final context interleaves both hops, and "
        "`hop-coverage` confirms that both contributed evidence.",
    ),
]


def _short(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.3g}"
    chunk = _CHUNK_ID.fullmatch(value) if isinstance(value, str) else None
    if chunk:
        return f"{chunk.group(1)}#{chunk.group(2)[:4]}"  # readable document name + short hash
    if isinstance(value, list):
        items = [_short(item) for item in value[:3]]
        more = f", +{len(value) - 3} more" if len(value) > 3 else ""
        return "[" + ", ".join(items) + more + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k}: {_short(v)}" for k, v in list(value.items())[:4]) + "}"
    return str(value)


def _data(data: dict[str, Any]) -> str:
    skip = {"elapsed_ms", "scores"}
    parts = [f"{key}={_short(value)}" for key, value in data.items() if key not in skip]
    return "; ".join(parts).replace("|", "\\|") or "-"


def main() -> None:
    documents = Path(str(resources.files("ragforge.resources").joinpath("demo", "documents")))
    out = [
        "# Annotated traces",
        "",
        "Real traces of each strategy on the bundled demo corpus, produced by",
        "`python scripts/make_traces.py` with the deterministic demo components",
        "(hashing embedder, extractive generator). They show control flow, not model",
        "quality. Chunk ids are shortened to `<file>#<hash prefix>`; timings are from one run on",
        "the author's laptop and only indicate order of magnitude.",
        "",
        "Every `AnswerResult` carries such a trace (`result.trace`; `--trace` on the CLI).",
        "Events hold ids, counts and scores. Query text, prompts and document text appear",
        "only when `privacy.record_content` is enabled.",
        "",
        "Event kinds: `retrieve`, `fuse`, `rerank`, `graph`, `tool`, `hop`, `transform`,",
        "`assemble`, `generate`, `decide`, `validate`, `terminate`.",
        "",
    ]
    with tempfile.TemporaryDirectory() as workdir:
        config = PipelineConfig.from_dict(
            {
                "index": {"path": str(Path(workdir) / "index")},
                "chunking": {"strategy": "markdown", "chunk_tokens": 120, "overlap_tokens": 20},
                "graph": {"enabled": True},
            }
        )
        with RAGPipeline.from_config(config) as pipeline:
            pipeline.ingest([documents])
            for strategy, question, note in CASES:
                result = pipeline.ask(question, strategy=strategy)
                usage = result.usage
                out.extend(
                    [
                        f"## {strategy}",
                        "",
                        f"Question: *{question}*",
                        "",
                        note,
                        "",
                        "| ms | event | data |",
                        "|---:|---|---|",
                    ]
                )
                for event in result.trace:
                    out.append(
                        f"| {event.at_ms:.1f} | `{event.kind}:{event.name}` | {_data(event.data)} |"
                    )
                answer = result.answer or "(no answer)"
                out.extend(
                    [
                        "",
                        f"Result: `{result.status.value}`"
                        + (f" ({result.reason})" if result.reason else "")
                        + f", {usage.llm_calls} model calls, {usage.retrieval_calls} retrievals, "
                        f"{usage.tool_calls} tool calls.",
                        "",
                        f"> {answer}",
                        "",
                    ]
                )
    target = ROOT / "docs" / "architecture" / "traces.md"
    target.write_text("\n".join(out), encoding="utf-8", newline="\n")
    print(f"wrote {target.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
