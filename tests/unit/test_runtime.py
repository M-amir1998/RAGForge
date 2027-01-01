from __future__ import annotations

import threading

import pytest

from ragforge._util import ReadWriteLock, atomic_write_json, atomic_write_text
from ragforge.contracts.errors import (
    BudgetExceededError,
    MissingExtraError,
    OperationCancelledError,
    ProviderError,
    ProviderTimeoutError,
    RAGForgeError,
    ReplayMissError,
)
from ragforge.contracts.runtime import Budget, CancellationToken, RunContext
from tests.helpers import FakeClock


def test_budgets_are_enforced_for_each_resource() -> None:
    ctx = RunContext(
        budget=Budget(
            max_llm_calls=1, max_retrieval_calls=2, max_tool_calls=1, max_prompt_tokens=100
        )
    )
    ctx.charge_retrieval()
    ctx.charge_retrieval()
    with pytest.raises(BudgetExceededError) as info:
        ctx.charge_retrieval()
    assert (info.value.resource, info.value.limit) == ("retrieval_calls", 2)

    ctx.charge_tool()
    with pytest.raises(BudgetExceededError, match="tool_calls"):
        ctx.charge_tool()

    with pytest.raises(BudgetExceededError, match="prompt_tokens"):
        ctx.reserve_llm_call(101)
    ctx.reserve_llm_call(60)
    ctx.record_llm_call(60, 10, estimated=True)
    assert ctx.can_call_llm() is False
    with pytest.raises(BudgetExceededError, match="llm_calls"):
        ctx.reserve_llm_call(1)

    usage = ctx.usage()
    assert (usage.llm_calls, usage.prompt_tokens, usage.completion_tokens) == (1, 60, 10)
    assert usage.tokens_estimated is True
    assert (usage.retrieval_calls, usage.tool_calls) == (2, 1)


def test_wall_time_budget_uses_the_injected_clock() -> None:
    clock = FakeClock()
    ctx = RunContext(budget=Budget(max_seconds=5), clock=clock)
    clock.advance(4.0)
    ctx.check()
    assert ctx.elapsed_ms() == pytest.approx(4000.0)
    assert ctx.remaining_seconds() == pytest.approx(1.0)
    clock.advance(1.5)
    with pytest.raises(BudgetExceededError, match="seconds"):
        ctx.check()
    with pytest.raises(BudgetExceededError, match="seconds"):
        ctx.charge_retrieval()
    assert ctx.can_call_llm() is False


def test_cancellation_is_cooperative_and_thread_safe() -> None:
    token = CancellationToken()
    ctx = RunContext(cancellation=token)
    ctx.check()
    worker = threading.Thread(target=token.cancel)
    worker.start()
    worker.join()
    assert token.cancelled
    with pytest.raises(OperationCancelledError):
        ctx.reserve_llm_call(1)


def test_trace_events_are_sequenced_and_timings_accumulate() -> None:
    clock = FakeClock()
    ctx = RunContext(clock=clock)
    ctx.event("retrieve", "bm25", hits=3)
    clock.advance(0.25)
    ctx.event("generate", "answer")
    assert [(e.seq, e.kind, e.name) for e in ctx.events] == [
        (0, "retrieve", "bm25"),
        (1, "generate", "answer"),
    ]
    assert ctx.events[0].data == {"hits": 3}
    assert ctx.events[1].at_ms == pytest.approx(250.0)
    ctx.add_timing("retrieval", 1.5)
    ctx.add_timing("retrieval", 2.0)
    assert ctx.timings_ms == {"retrieval": 3.5}
    assert RunContext().run_id != RunContext().run_id
    assert ctx.record_content is False


def test_error_hierarchy_and_messages() -> None:
    assert issubclass(ProviderTimeoutError, ProviderError)
    assert issubclass(ReplayMissError, RAGForgeError)
    assert ProviderTimeoutError("slow").retryable is True
    assert ProviderError("bad").retryable is False
    error = MissingExtraError("Qdrant", "qdrant")
    assert 'pip install "ragforge-amir[qdrant]"' in str(error)
    assert error.extra == "qdrant"


def test_atomic_write_replaces_whole_file_and_leaves_no_temp_files(tmp_path) -> None:  # type: ignore[no-untyped-def]
    target = tmp_path / "nested" / "state.json"
    atomic_write_json(target, {"b": 1, "a": "é"})
    assert target.read_text(encoding="utf-8") == '{\n  "a": "é",\n  "b": 1\n}\n'
    atomic_write_text(target, "second")
    assert target.read_text(encoding="utf-8") == "second"
    assert [path.name for path in target.parent.iterdir()] == ["state.json"]


def test_read_write_lock_excludes_writers_while_readers_are_active() -> None:
    lock = ReadWriteLock()
    order: list[str] = []
    reader_inside = threading.Event()
    release_reader = threading.Event()

    def reader() -> None:
        with lock.read():
            order.append("reader-in")
            reader_inside.set()
            release_reader.wait(timeout=5)
            order.append("reader-out")

    def writer() -> None:
        with lock.write():
            order.append("writer")

    first = threading.Thread(target=reader)
    first.start()
    assert reader_inside.wait(timeout=5)
    with lock.read():  # a second reader is admitted while the first is active
        order.append("second-reader")
    second = threading.Thread(target=writer)
    second.start()
    second.join(timeout=0.05)
    assert second.is_alive()  # the writer is waiting for the reader
    release_reader.set()
    first.join(timeout=5)
    second.join(timeout=5)
    assert order == ["reader-in", "second-reader", "reader-out", "writer"]
