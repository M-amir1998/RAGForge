"""Per-run state: budgets, cancellation, clock and trace recording.

A :class:`RunContext` is created for every ``ask``/``retrieve`` call and passed
to strategies. It is the only mutable object in a run and is not shared between
runs, so strategies themselves stay stateless and thread-safe.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import Field

from ragforge.contracts.errors import BudgetExceededError, OperationCancelledError
from ragforge.contracts.models import Model, TraceEvent, Usage

Clock = Callable[[], float]


class Budget(Model):
    """Hard limits for one run. Every loop in every strategy is bounded by these."""

    max_llm_calls: int = Field(default=8, ge=0)
    max_retrieval_calls: int = Field(default=12, ge=1)
    max_tool_calls: int = Field(default=16, ge=0)
    max_prompt_tokens: int = Field(default=24_000, ge=1)
    max_seconds: float = Field(default=120.0, gt=0)


class CancellationToken:
    """Cooperative cancellation flag that is safe to set from another thread."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()


@dataclass
class RunContext:
    """Mutable bookkeeping for a single run.

    ``record_content`` controls whether trace events may contain document or
    prompt text. It is off by default so traces and logs stay free of corpus
    content and personal data.
    """

    budget: Budget = field(default_factory=Budget)
    cancellation: CancellationToken = field(default_factory=CancellationToken)
    clock: Clock = time.perf_counter
    record_content: bool = False
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex)

    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tokens_estimated: bool = False
    retrieval_calls: int = 0
    rerank_calls: int = 0
    tool_calls: int = 0
    retrieved_tokens: int = 0
    events: list[TraceEvent] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)
    _started: float = field(init=False)

    def __post_init__(self) -> None:
        self._started = self.clock()

    # ------------------------------------------------------------------ time

    def elapsed_ms(self) -> float:
        return (self.clock() - self._started) * 1000.0

    def remaining_seconds(self) -> float:
        return self.budget.max_seconds - (self.clock() - self._started)

    def add_timing(self, component: str, elapsed_ms: float) -> None:
        self.timings_ms[component] = self.timings_ms.get(component, 0.0) + elapsed_ms

    # ------------------------------------------------------------------ guards

    def check(self) -> None:
        """Raise if the run was cancelled or ran out of wall time."""
        if self.cancellation.cancelled:
            raise OperationCancelledError("run cancelled by caller")
        if self.remaining_seconds() <= 0:
            raise BudgetExceededError("seconds", self.budget.max_seconds)

    def charge_retrieval(self, retrieved_tokens: int = 0) -> None:
        self.check()
        if self.retrieval_calls >= self.budget.max_retrieval_calls:
            raise BudgetExceededError("retrieval_calls", self.budget.max_retrieval_calls)
        self.retrieval_calls += 1
        self.retrieved_tokens += retrieved_tokens

    def charge_tool(self) -> None:
        self.check()
        if self.tool_calls >= self.budget.max_tool_calls:
            raise BudgetExceededError("tool_calls", self.budget.max_tool_calls)
        self.tool_calls += 1

    def reserve_llm_call(self, prompt_tokens: int) -> None:
        """Check limits *before* a model call so an exhausted budget costs nothing."""
        self.check()
        if self.llm_calls >= self.budget.max_llm_calls:
            raise BudgetExceededError("llm_calls", self.budget.max_llm_calls)
        if self.prompt_tokens + prompt_tokens > self.budget.max_prompt_tokens:
            raise BudgetExceededError("prompt_tokens", self.budget.max_prompt_tokens)

    def record_llm_call(self, prompt_tokens: int, completion_tokens: int, estimated: bool) -> None:
        self.llm_calls += 1
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        self.tokens_estimated = self.tokens_estimated or estimated

    def can_call_llm(self) -> bool:
        return self.llm_calls < self.budget.max_llm_calls and self.remaining_seconds() > 0

    # ------------------------------------------------------------------ trace

    def event(self, kind: str, name: str, **data: Any) -> None:
        """Append a trace event. ``kind`` is a coarse category (retrieve, decide,
        generate, tool, terminate...), ``name`` the specific step."""
        self.events.append(
            TraceEvent(
                seq=len(self.events), kind=kind, name=name, at_ms=self.elapsed_ms(), data=data
            )
        )

    def usage(self) -> Usage:
        return Usage(
            llm_calls=self.llm_calls,
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            tokens_estimated=self.tokens_estimated,
            retrieval_calls=self.retrieval_calls,
            rerank_calls=self.rerank_calls,
            tool_calls=self.tool_calls,
            retrieved_tokens=self.retrieved_tokens,
        )
