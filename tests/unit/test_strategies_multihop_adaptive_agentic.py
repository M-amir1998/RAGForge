"""Distinct control flow of the multi-hop, adaptive and agentic strategies."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from ragforge import AnswerStatus, Budget, PipelineConfig, RAGPipeline
from ragforge.contracts.generation import GenerationRequest
from ragforge.strategies import create_strategy
from ragforge.strategies.adaptive import Route, heuristic_route
from ragforge.strategies.agentic import TOOL_ARGS, parse_action
from tests.helpers import ScriptedGenerator

HOP_QUESTION = "Who leads the team that maintains the Ledger database?"
SIMPLE = "How often is a full backup of the Ledger database taken?"
UNANSWERABLE = "Which cloud provider hosts the Helios platform?"


def steps(result: object) -> list[str]:
    return [f"{event.kind}:{event.name}" for event in result.trace]  # type: ignore[attr-defined]


def sources(result: object) -> set[str]:
    return {item.source for item in result.evidence}  # type: ignore[attr-defined]


# --------------------------------------------------------------------------- multi-hop


def test_multi_hop_retrieves_per_sub_question_and_bridges(pipeline: RAGPipeline) -> None:
    result = pipeline.ask(HOP_QUESTION, strategy="multi-hop")
    assert steps(result) == [
        "transform:rule-decompose",
        "decide:decomposition",
        "retrieve:hybrid",  # hop 1: "Which team maintains the Ledger database?"
        "assemble:context",
        "generate:answer",  # intermediate answer used as the bridge
        "hop:hop-1",
        "retrieve:hybrid",  # hop 2: "Who leads <bridge>?"
        "hop:hop-2",
        "assemble:context",
        "decide:hop-coverage",
        "generate:answer",
        "validate:citations",
        "terminate:completed",
    ]
    hops = [e.data for e in result.trace if e.kind == "hop"]
    assert hops[0]["bridged"] is True
    assert hops[1]["resolved"] is True  # "#1" was replaced by the bridge text
    coverage = next(e.data for e in result.trace if e.name == "hop-coverage")
    assert coverage == {"hops": 2, "hops_with_evidence": 2}
    assert {"documents/ledger.md", "documents/teams.md"} <= sources(result)
    assert "Ines Okafor" in result.answer
    assert {c.source for c in result.citations} == {"documents/ledger.md", "documents/teams.md"}
    assert (result.usage.retrieval_calls, result.usage.llm_calls) == (2, 2)


def test_multi_hop_bridge_text_reaches_the_second_query(
    make_config: Callable[..., PipelineConfig], demo_root: Path
) -> None:
    with RAGPipeline.from_config(make_config(privacy={"record_content": True})) as recorded:
        recorded.ingest([demo_root / "documents"])
        result = recorded.ask(HOP_QUESTION, strategy="multi-hop")
    queries = [e.data["query"] for e in result.trace if e.kind == "retrieve"]
    assert queries[0] == "Which team maintains the Ledger database?"
    assert queries[1].startswith("Who leads ")
    assert "Team Lyra" in queries[1]
    assert "#1" not in queries[1]


def test_entity_bridging_needs_no_intermediate_model_call(pipeline: RAGPipeline) -> None:
    result = pipeline.ask(HOP_QUESTION, strategy="multi-hop", params={"bridge": "entities"})
    assert result.usage.llm_calls == 1  # only the final synthesis
    assert [e.data["bridge_mode"] for e in result.trace if e.kind == "hop"] == ["entities"] * 2
    assert "documents/teams.md" in sources(result)
    retrieval = pipeline.retrieve(HOP_QUESTION, strategy="multi-hop", params={"bridge": "entities"})
    assert {hit.chunk.source for hit in retrieval.hits} >= {
        "documents/ledger.md",
        "documents/teams.md",
    }


def test_non_decomposable_question_uses_a_single_retrieval(pipeline: RAGPipeline) -> None:
    result = pipeline.ask(SIMPLE, strategy="multi-hop")
    decision = next(e.data for e in result.trace if e.name == "decomposition")
    assert decision == {"hops": 1, "decomposed": False}
    assert result.usage.retrieval_calls == 1
    assert result.status is AnswerStatus.ANSWERED


def test_multi_hop_ablation_and_hop_limit(pipeline: RAGPipeline) -> None:
    single = pipeline.ask(HOP_QUESTION, strategy="multi-hop", params={"iterate": False})
    assert "hop:single-retrieval" in steps(single)
    assert single.usage.retrieval_calls == 1

    generator = ScriptedGenerator(
        {"decompose": "first?\nsecond #1?\nthird #2?\nfourth #3?\nfifth #4?", "answer": "x [E1]."}
    )
    pipeline.toolbox.generator = generator
    limited = pipeline.ask(
        HOP_QUESTION, strategy="multi-hop", params={"decompose": "llm", "max_hops": 2}
    )
    assert limited.usage.retrieval_calls == 2  # never more rounds than max_hops
    assert generator.purposes() == ["decompose", "answer", "answer"]


def test_multi_hop_survives_a_failed_bridge(pipeline: RAGPipeline) -> None:
    generator = ScriptedGenerator(
        {
            "decompose": "Which team maintains the Ledger database?\nWho leads #1?",
            "answer": ["INSUFFICIENT_EVIDENCE", "Ines Okafor leads it [E1]."],
        }
    )
    pipeline.toolbox.generator = generator
    result = pipeline.ask(HOP_QUESTION, strategy="multi-hop", params={"decompose": "llm"})
    hops = [e.data for e in result.trace if e.kind == "hop"]
    assert hops[0]["bridged"] is False
    assert result.usage.retrieval_calls == 2  # hop 2 still runs, without "#1"
    assert result.status is AnswerStatus.ANSWERED


def test_multi_hop_unanswerable_and_budget(pipeline: RAGPipeline) -> None:
    missing = pipeline.ask(
        "Who leads the team that maintains the billing mainframe?", strategy="multi-hop"
    )
    assert missing.status is AnswerStatus.ABSTAINED
    capped = pipeline.ask(HOP_QUESTION, strategy="multi-hop", budget=Budget(max_retrieval_calls=1))
    assert capped.reason == "budget_exhausted:retrieval_calls"


# --------------------------------------------------------------------------- adaptive


@pytest.mark.parametrize(
    ("question", "route", "reason"),
    [
        ("Hello!", Route.NO_RETRIEVAL, "greeting"),
        ("thanks", Route.NO_RETRIEVAL, "greeting"),
        ("What is 12 * (3 + 4)?", Route.NO_RETRIEVAL, "arithmetic"),
        ("??", Route.NO_RETRIEVAL, "no content terms"),
        (HOP_QUESTION, Route.MULTI_STEP, "decomposable into sub-questions"),
        ("Compare the retry limits of both services", Route.MULTI_STEP, "comparison cue 'compare'"),
        (SIMPLE, Route.SINGLE_STEP, "default"),
        ("What is HTTP 429?", Route.SINGLE_STEP, "default"),
        ("Hello, what is the retry limit?", Route.SINGLE_STEP, "default"),
    ],
)
def test_heuristic_router_is_explainable(question: str, route: Route, reason: str) -> None:
    decision = heuristic_route(question)
    assert decision.route is route
    assert reason in decision.reasons
    assert decision.router == "heuristic-v1"


def test_no_retrieval_route_can_be_disabled() -> None:
    assert heuristic_route("Hello!", allow_no_retrieval=False).route is Route.SINGLE_STEP


def test_adaptive_single_and_multi_routes_delegate(pipeline: RAGPipeline) -> None:
    single = pipeline.ask(SIMPLE, strategy="adaptive")
    assert steps(single)[:2] == ["decide:route", "retrieve:hybrid"]
    assert single.trace[0].data == {
        "route": "single_step",
        "reasons": ["default"],
        "router": "heuristic-v1",
    }
    assert single.strategy == "adaptive"
    assert single.usage.retrieval_calls == 1

    multi = pipeline.ask(HOP_QUESTION, strategy="adaptive")
    assert multi.trace[0].data["route"] == "multi_step"
    assert [e.name for e in multi.trace if e.kind == "hop"] == ["hop-1", "hop-2"]
    assert multi.usage.retrieval_calls == 2
    assert "Ines Okafor" in multi.answer


def test_closed_book_answers_are_never_reported_as_grounded(pipeline: RAGPipeline) -> None:
    generator = ScriptedGenerator({"direct_answer": "84"})
    pipeline.toolbox.generator = generator
    result = pipeline.ask("What is 12 * (3 + 4)?", strategy="adaptive")
    assert steps(result) == ["decide:route", "generate:direct_answer", "terminate:completed"]
    assert (result.status, result.reason) == (AnswerStatus.PARTIAL, "closed_book_answer")
    assert result.answer == "84"
    assert result.citations == ()
    assert result.evidence == ()
    assert result.grounded is False
    assert result.usage.retrieval_calls == 0
    assert "documents" not in generator.requests[0].prompt


def test_declined_closed_book_falls_back_to_retrieval(pipeline: RAGPipeline) -> None:
    result = pipeline.ask("Hello!", strategy="adaptive")  # demo generator declines
    assert steps(result)[:4] == [
        "decide:route",
        "generate:direct_answer",
        "decide:route-fallback",
        "retrieve:hybrid",
    ]
    assert result.status is AnswerStatus.ABSTAINED


def test_forced_route_is_the_fixed_policy_ablation(pipeline: RAGPipeline) -> None:
    forced = pipeline.ask(SIMPLE, strategy="adaptive", params={"force": "multi_step"})
    assert forced.trace[0].data == {
        "route": "multi_step",
        "reasons": ["forced by configuration"],
        "router": "fixed",
    }
    retrieval = pipeline.retrieve("Hello!", strategy="adaptive")
    assert retrieval.hits == ()
    assert pipeline.retrieve(SIMPLE, strategy="adaptive").retriever == "adaptive"


def test_model_router_with_fallback_on_garbage(pipeline: RAGPipeline) -> None:
    generator = ScriptedGenerator(
        {"plan": ["MULTI", "no idea", "NONE"], "answer": "x [E1].", "direct_answer": "hi"}
    )
    pipeline.toolbox.generator = generator
    first = pipeline.ask(SIMPLE, strategy="adaptive", params={"router": "llm"})
    assert first.trace[1].data["route"] == "multi_step"
    assert first.trace[1].data["reasons"] == ["model verdict MULTI"]
    second = pipeline.ask(SIMPLE, strategy="adaptive", params={"router": "llm"})
    assert second.trace[1].data["router"] == "llm+fallback"
    assert second.trace[1].data["route"] == "single_step"
    third = pipeline.ask(
        SIMPLE, strategy="adaptive", params={"router": "llm", "allow_no_retrieval": False}
    )
    assert third.trace[1].data["route"] == "single_step"
    assert third.trace[1].data["reasons"] == ["no-retrieval route disabled"]


# --------------------------------------------------------------------------- agentic


def tools(result: object) -> list[str]:
    return [e.name for e in result.trace if e.kind == "tool"]  # type: ignore[attr-defined]


def plan(*actions: dict[str, object]) -> list[str]:
    return [json.dumps(action) for action in actions]


def test_rule_planner_stops_as_soon_as_evidence_is_sufficient(pipeline: RAGPipeline) -> None:
    result = pipeline.ask(SIMPLE, strategy="agentic")
    assert tools(result) == ["search", "inspect", "finish"]
    stop = next(e.data for e in result.trace if e.name == "agent-stop")
    assert stop == {
        "reason": "finish",
        "steps": 3,
        "tools": ["search", "inspect", "finish"],
        "grade": "sufficient",
    }
    assert result.usage.tool_calls == 3
    assert result.status is AnswerStatus.ANSWERED
    assert result.quality.retrieval_grade == "sufficient (lexical-coverage-v1)"


def test_rule_planner_escalates_then_abstains(pipeline: RAGPipeline) -> None:
    result = pipeline.ask(UNANSWERABLE, strategy="agentic")
    assert tools(result) == [
        "search",
        "inspect",
        "search",  # keyword query on BM25
        "inspect",
        "expand_graph",
        "inspect",
        "rerank",
        "inspect",
        "finish",
    ]
    finish = next(e for e in result.trace if e.name == "finish")
    assert finish.data["observation"] == {"answerable": False}
    assert (result.status, result.reason) == (AnswerStatus.ABSTAINED, "insufficient_retrieval")
    assert result.usage.llm_calls == 0
    second_search = [e for e in result.trace if e.name == "search"][1]
    # The trace records the query length, not its text (content recording is off).
    keywords = "cloud provider hosts Helios platform"
    assert second_search.data["args"] == {"retriever": "bm25", "query_chars": len(keywords)}


def test_step_limit_ends_the_loop(pipeline: RAGPipeline) -> None:
    result = pipeline.ask(UNANSWERABLE, strategy="agentic", params={"max_steps": 4})
    assert len(tools(result)) == 4
    assert result.termination == "max_steps"
    assert next(e.data for e in result.trace if e.name == "agent-stop")["reason"] == "max_steps"
    assert result.status is AnswerStatus.ABSTAINED


def test_model_planner_actions_are_executed_and_logged(pipeline: RAGPipeline) -> None:
    generator = ScriptedGenerator(
        {
            "plan": plan(
                {
                    "tool": "search",
                    "args": {"query": "Ledger backup interval", "retriever": "bm25"},
                },
                {"tool": "inspect", "args": {}},
                {"tool": "finish", "args": {"answerable": True}},
            ),
            "answer": "A full backup is taken every 6 hours [E1].",
        }
    )
    pipeline.toolbox.generator = generator
    result = pipeline.ask(SIMPLE, strategy="agentic", params={"planner": "llm"})
    assert tools(result) == ["search", "inspect", "finish"]
    assert generator.purposes() == ["plan", "plan", "plan", "answer"]
    assert result.status is AnswerStatus.ANSWERED
    second_prompt = generator.requests[1].prompt
    assert "Steps so far:\n1. " in second_prompt
    assert '<passage id="' in second_prompt  # snippets are delimited as untrusted text
    assert generator.requests[0].json_output is True
    assert create_strategy("agentic", {"planner": "llm"}).llm_steps == ("plan (per step)", "answer")


def test_invalid_repeated_and_unknown_actions_are_rejected(pipeline: RAGPipeline) -> None:
    search = {"tool": "search", "args": {"query": "Ledger backup", "retriever": "hybrid"}}
    generator = ScriptedGenerator(
        {
            "plan": [
                json.dumps(search),
                json.dumps(search),  # identical call
                "I would like to run a shell command",  # not JSON
                '{"tool": "shell", "args": {"cmd": "cat /etc/passwd"}}',  # not an allowed tool
                json.dumps({"tool": "finish", "args": {}}),
            ],
            "answer": "Every 6 hours [E1].",
        }
    )
    pipeline.toolbox.generator = generator
    result = pipeline.ask(
        SIMPLE, strategy="agentic", params={"planner": "llm", "max_invalid_actions": 2}
    )
    rejected = [e.data["reason"] for e in result.trace if e.name == "rejected"]
    assert rejected == [
        "identical action was already executed",
        "planner produced no valid action",
        "planner produced no valid action",
    ]
    # After the third rejection the deterministic planner takes over and finishes.
    assert "decide:planner-fallback" in steps(result)
    executed = [
        (e.name, e.data["planner"])
        for e in result.trace
        if e.kind == "tool" and e.name != "rejected"
    ]
    assert executed[0] == ("search", "llm-planner")
    assert {planner for _, planner in executed[1:]} == {"rule-planner-v1"}
    assert result.usage.tool_calls == len(executed)  # rejected actions execute nothing
    assert result.status is AnswerStatus.ANSWERED


def test_model_planner_cannot_exceed_step_or_tool_budgets(pipeline: RAGPipeline) -> None:
    def endless(request: GenerationRequest) -> str:
        number = request.prompt.count(" -> ")
        return json.dumps({"tool": "search", "args": {"query": f"attempt {number}"}})

    pipeline.toolbox.generator = ScriptedGenerator({"plan": endless, "answer": "x [E1]."})
    bounded = pipeline.ask(
        SIMPLE,
        strategy="agentic",
        params={"planner": "llm", "max_steps": 5},
        budget=Budget(max_llm_calls=20, max_retrieval_calls=20),
    )
    assert tools(bounded) == ["search"] * 5
    assert bounded.termination == "max_steps"
    assert "assemble:context" in steps(bounded)  # evidence is verified before answering

    capped = pipeline.ask(
        SIMPLE, strategy="agentic", params={"planner": "llm"}, budget=Budget(max_tool_calls=2)
    )
    assert capped.reason == "budget_exhausted:tool_calls"
    assert capped.usage.tool_calls == 2


def test_model_planner_may_decline_and_lookup_tool_adds_neighbours(
    make_config: Callable[..., PipelineConfig], demo_root: Path
) -> None:
    config = make_config(chunking={"chunk_tokens": 40, "overlap_tokens": 0})
    with RAGPipeline.from_config(config) as small:
        small.ingest([demo_root / "documents"])
        first = small.retrieve("Gateway retries", retriever="bm25").hits[0].chunk
        small.toolbox.generator = ScriptedGenerator(
            {
                "plan": plan(
                    {"tool": "lookup", "args": {"chunk_id": "no-such-chunk"}},
                    {"tool": "lookup", "args": {"chunk_id": first.chunk_id}},
                    {"tool": "finish", "args": {"answerable": False}},
                )
            }
        )
        result = small.ask("Gateway retries", strategy="agentic", params={"planner": "llm"})
    observations = [e.data["observation"] for e in result.trace if e.name == "lookup"]
    assert observations[0] == {"error": "unknown chunk id"}
    assert observations[1]["passages"] >= 2
    assert observations[1]["new"] == observations[1]["passages"]
    assert (result.status, result.reason) == (AnswerStatus.ABSTAINED, "insufficient_retrieval")
    assert result.usage.llm_calls == 3  # three planning calls, no answer call


def test_action_parsing_enforces_the_tool_schema() -> None:
    assert set(TOOL_ARGS) == {"search", "lookup", "expand_graph", "rerank", "inspect", "finish"}
    parsed = parse_action('Sure: {"tool": "search", "args": {"query": "x"}} trailing text')
    assert parsed is not None
    assert parsed.tool == "search"
    rejected = [
        "",
        "no json here",
        '{"tool": "search"}',  # missing required query
        '{"tool": "search", "args": {"query": ""}}',
        '{"tool": "search", "args": {"query": "x", "retriever": "web"}}',
        '{"tool": "search", "args": {"query": "x", "path": "/etc/passwd"}}',
        '{"tool": "finish", "args": {"answerable": "maybe"}}',
        '{"tool": "rerank", "args": {"top": 3}}',
        '{"tool": "delete_index", "args": {}}',
        '{"tool": "search", "args": {"query": "x"}, "then": "rm -rf"}',
        "[1, 2, 3]",
        '{"tool": "search", "args": {"query": "' + "x" * 600 + '"}}',
    ]
    for text in rejected:
        assert parse_action(text) is None, text
