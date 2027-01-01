"""Adaptive RAG: route each question to no retrieval, one retrieval or multi-hop.

Inspired by Adaptive-RAG (Jeong et al., 2024), which trains a small classifier
to predict question complexity. Here the router is an explainable rule set
(or, optionally, the generator), and every decision is logged with the
features that caused it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict

from ragforge.contracts.generation import GenerationPurpose, GenerationRequest
from ragforge.contracts.models import AnswerResult, AnswerStatus, RetrievalResult
from ragforge.contracts.runtime import RunContext
from ragforge.generation.prompts import DIRECT_SYSTEM, direct_prompt
from ragforge.grounding.citations import parse_answer
from ragforge.orchestration.toolbox import Toolbox
from ragforge.retrieval.transform import RuleDecomposer
from ragforge.strategies.common import as_result, finish
from ragforge.strategies.multi_hop import MultiHopParams, MultiHopStrategy
from ragforge.strategies.single_shot import hybrid
from ragforge.text.tokenize import lexical_terms

CLOSED_BOOK = "closed_book_answer"

_GREETING = re.compile(
    r"^\s*(?:hi|hello|hey|thanks|thank you|good (?:morning|afternoon|evening)|bye|goodbye)\b"
    r"[\s!.,]*$",
    re.IGNORECASE,
)
_ARITHMETIC = re.compile(
    r"^\s*(?:what is|what's|calculate|compute)?\s*[\d\s.+\-*/()x^%]+\??\s*$", re.I
)
_MULTI_CUES = re.compile(
    r"\b(?:both|compare|compared|difference between|as well as|respectively|in common)\b",
    re.IGNORECASE,
)
_ROUTE_SYSTEM = (
    "Classify the question for a document question-answering system. Reply with one word:\n"
    "NONE   - small talk or arithmetic that needs no documents;\n"
    "SINGLE - answerable from one passage;\n"
    "MULTI  - needs facts from several passages combined."
)
_ROUTE_VERDICT = re.compile(r"\b(NONE|SINGLE|MULTI)\b", re.IGNORECASE)


class Route(StrEnum):
    NO_RETRIEVAL = "no_retrieval"
    SINGLE_STEP = "single_step"
    MULTI_STEP = "multi_step"


@dataclass(frozen=True)
class RouteDecision:
    route: Route
    reasons: tuple[str, ...]
    router: str


def heuristic_route(question: str, *, allow_no_retrieval: bool = True) -> RouteDecision:
    """Rule-based routing. Rules are checked in this order:

    1. greeting or pure arithmetic        -> no retrieval (if allowed);
    2. the rule decomposer finds several
       sub-questions, or a comparison cue -> multi-step;
    3. everything else                    -> single step.

    A corpus question is never sent to the closed-book path by these rules:
    that route is reserved for inputs that no document could help with.
    """
    name = "heuristic-v1"
    if allow_no_retrieval:
        if _GREETING.match(question):
            return RouteDecision(Route.NO_RETRIEVAL, ("greeting",), name)
        if _ARITHMETIC.match(question) and any(char.isdigit() for char in question):
            return RouteDecision(Route.NO_RETRIEVAL, ("arithmetic",), name)
        if not lexical_terms(question):
            return RouteDecision(Route.NO_RETRIEVAL, ("no content terms",), name)
    reasons: list[str] = []
    if len(RuleDecomposer().split(question.strip())) > 1:
        reasons.append("decomposable into sub-questions")
    cue = _MULTI_CUES.search(question)
    if cue:
        reasons.append(f"comparison cue '{cue.group().lower()}'")
    if reasons:
        return RouteDecision(Route.MULTI_STEP, tuple(reasons), name)
    return RouteDecision(Route.SINGLE_STEP, ("default",), name)


class AdaptiveParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    router: Literal["heuristic", "llm"] = "heuristic"
    allow_no_retrieval: bool = True
    #: Force one route for every question (the fixed-policy ablation).
    force: Literal["no_retrieval", "single_step", "multi_step"] | None = None
    #: How the multi-step route decomposes questions (see the multi-hop strategy).
    decompose: Literal["rule", "llm"] = "rule"


class AdaptiveStrategy:
    """Routes, then delegates to the hybrid or multi-hop strategy.

    The closed-book route produces an answer with no evidence. It is returned
    as ``PARTIAL`` with reason ``closed_book_answer`` and never as grounded.
    If the model declines to answer closed-book, the question falls back to
    single-step retrieval and the fallback is logged.
    """

    name = "adaptive"
    description = (
        "Routes each question to no retrieval, single-step hybrid retrieval or "
        "multi-hop retrieval using a logged, explainable decision."
    )

    def __init__(self, params: AdaptiveParams | None = None) -> None:
        self.params = params or AdaptiveParams()
        steps = ["route"] if self.params.router == "llm" else []
        if self.params.decompose == "llm":
            steps.append("decompose (multi-step route)")
        self.llm_steps: tuple[str, ...] = (*steps, "direct_answer or answer")
        self._single = hybrid()
        self._multi = MultiHopStrategy(MultiHopParams(decompose=self.params.decompose))

    def route(self, question: str, toolbox: Toolbox, ctx: RunContext) -> RouteDecision:
        if self.params.force is not None:
            decision = RouteDecision(
                Route(self.params.force), ("forced by configuration",), "fixed"
            )
        elif self.params.router == "llm":
            decision = self._llm_route(question, toolbox, ctx)
        else:
            decision = heuristic_route(question, allow_no_retrieval=self.params.allow_no_retrieval)
        ctx.event(
            "decide",
            "route",
            route=decision.route.value,
            reasons=list(decision.reasons),
            router=decision.router,
        )
        return decision

    def _llm_route(self, question: str, toolbox: Toolbox, ctx: RunContext) -> RouteDecision:
        response = toolbox.complete(
            GenerationRequest(
                purpose=GenerationPurpose.PLAN,
                system=_ROUTE_SYSTEM,
                prompt=f"Question: {question}",
                question=question,
                max_output_tokens=8,
            ),
            ctx,
        )
        match = _ROUTE_VERDICT.search(response.text)
        if match is None:
            fallback = heuristic_route(question, allow_no_retrieval=self.params.allow_no_retrieval)
            return RouteDecision(
                fallback.route, ("unparseable model verdict", *fallback.reasons), "llm+fallback"
            )
        verdict = match.group(1).upper()
        route = {
            "NONE": Route.NO_RETRIEVAL,
            "SINGLE": Route.SINGLE_STEP,
            "MULTI": Route.MULTI_STEP,
        }[verdict]
        if route is Route.NO_RETRIEVAL and not self.params.allow_no_retrieval:
            return RouteDecision(Route.SINGLE_STEP, ("no-retrieval route disabled",), "llm")
        return RouteDecision(route, (f"model verdict {verdict}",), "llm")

    def retrieve(self, question: str, toolbox: Toolbox, ctx: RunContext) -> RetrievalResult:
        decision = self.route(question, toolbox, ctx)
        if decision.route is Route.NO_RETRIEVAL:
            return as_result(question, self.name, [])
        delegate = self._multi if decision.route is Route.MULTI_STEP else self._single
        result = delegate.retrieve(question, toolbox, ctx)
        return as_result(question, self.name, result.hits)

    def answer(self, question: str, toolbox: Toolbox, ctx: RunContext) -> AnswerResult:
        decision = self.route(question, toolbox, ctx)
        if decision.route is Route.NO_RETRIEVAL:
            direct = self._closed_book(question, toolbox, ctx)
            if direct is not None:
                return direct
            ctx.event(
                "decide", "route-fallback", to=Route.SINGLE_STEP.value, reason="model declined"
            )
            decision = RouteDecision(Route.SINGLE_STEP, ("fallback",), decision.router)
        delegate = self._multi if decision.route is Route.MULTI_STEP else self._single
        result = delegate.answer(question, toolbox, ctx)
        return result.model_copy(update={"strategy": self.name})

    def _closed_book(self, question: str, toolbox: Toolbox, ctx: RunContext) -> AnswerResult | None:
        response = toolbox.complete(
            GenerationRequest(
                purpose=GenerationPurpose.DIRECT_ANSWER,
                system=DIRECT_SYSTEM,
                prompt=direct_prompt(question),
                question=question,
                max_output_tokens=toolbox.config.generation.max_output_tokens,
            ),
            ctx,
        )
        parsed = parse_answer(response.text, [])
        if parsed.abstained:
            return None
        return finish(
            question,
            self.name,
            toolbox,
            ctx,
            answer=parsed.text,
            status=AnswerStatus.PARTIAL,
            reason=CLOSED_BOOK,
        )
