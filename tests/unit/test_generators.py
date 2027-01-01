"""Generation providers, tested at the transport boundary.

No model is loaded and no server is contacted: HTTP providers get a fake
transport, the Transformers provider a fake tokenizer/model pair.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ragforge.contracts.errors import (
    ConfigError,
    MalformedResponseError,
    MissingExtraError,
    ProviderError,
    ProviderTimeoutError,
    ReplayMissError,
)
from ragforge.contracts.generation import GenerationPurpose, GenerationRequest
from ragforge.contracts.models import Evidence, SourceSpan
from ragforge.generation import (
    ABSTAIN_TOKEN,
    ExtractiveGenerator,
    OllamaGenerator,
    OpenAICompatibleGenerator,
    RecordingGenerator,
    ReplayGenerator,
    TransformersGenerator,
    call_with_retry,
)
from ragforge.generation.http import validate_base_url
from tests.helpers import FakeTransport, ScriptedGenerator, no_sleep


def request(**overrides: Any) -> GenerationRequest:
    values: dict[str, Any] = {
        "purpose": GenerationPurpose.ANSWER,
        "system": "SYSTEM",
        "prompt": "PROMPT",
        "max_output_tokens": 64,
        "temperature": 0.0,
        "seed": 7,
    }
    values.update(overrides)
    return GenerationRequest(**values)


def evidence(label: str, text: str) -> Evidence:
    return Evidence(
        label=label,
        chunk_id=f"chunk-{label}",
        document_id="doc",
        source="doc.md",
        text=text,
        span=SourceSpan(start=0, end=len(text)),
    )


# --------------------------------------------------------------------------- retry policy


def test_retry_only_retries_retryable_errors_with_exponential_backoff() -> None:
    delays: list[float] = []
    attempts = iter(
        [ProviderError("busy", retryable=True, status=503), ProviderTimeoutError("slow"), "ok"]
    )

    def operation() -> str:
        outcome = next(attempts)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    assert call_with_retry(operation, max_retries=3, base_delay=0.5, sleep=delays.append) == "ok"
    assert delays == [0.5, 1.0]


def test_retry_gives_up_after_the_limit_and_never_retries_client_errors() -> None:
    delays: list[float] = []
    calls = 0

    def always_busy() -> None:
        nonlocal calls
        calls += 1
        raise ProviderError("busy", retryable=True, status=503)

    with pytest.raises(ProviderError, match="busy"):
        call_with_retry(
            always_busy, max_retries=2, base_delay=1, max_delay=1.5, sleep=delays.append
        )
    assert calls == 3
    assert delays == [1, 1.5]  # capped at max_delay

    def bad_request() -> None:
        raise ProviderError("bad request", retryable=False, status=400)

    delays.clear()
    with pytest.raises(ProviderError, match="bad request"):
        call_with_retry(bad_request, max_retries=5, sleep=delays.append)
    assert delays == []


def test_base_url_validation_rejects_non_http_schemes() -> None:
    assert validate_base_url("http://127.0.0.1:11434/") == "http://127.0.0.1:11434"
    for bad in ("file:///etc/passwd", "ftp://host/x", "localhost:11434", "http://"):
        with pytest.raises(ConfigError, match="http\\(s\\) URL"):
            validate_base_url(bad)


# --------------------------------------------------------------------------- Ollama

OLLAMA_OK = {
    "model": "qwen2.5:1.5b",
    "message": {"role": "assistant", "content": "  Three times [E1].  "},
    "done_reason": "stop",
    "prompt_eval_count": 120,
    "eval_count": 9,
}


def test_ollama_sends_the_documented_payload_and_parses_the_reply() -> None:
    transport = FakeTransport([OLLAMA_OK])
    generator = OllamaGenerator(
        "qwen2.5:1.5b", base_url="http://127.0.0.1:11434/", context_window=2048, transport=transport
    )
    response = generator.generate(request(json_output=True))
    call = transport.calls[0]
    assert (call["method"], call["url"]) == ("POST", "http://127.0.0.1:11434/api/chat")
    assert call["payload"] == {
        "model": "qwen2.5:1.5b",
        "stream": False,
        "messages": [
            {"role": "system", "content": "SYSTEM"},
            {"role": "user", "content": "PROMPT"},
        ],
        "options": {"temperature": 0.0, "num_predict": 64, "num_ctx": 2048, "seed": 7},
        "format": "json",
    }
    assert response.text == "Three times [E1]."
    assert (response.prompt_tokens, response.completion_tokens) == (120, 9)
    assert response.model == "qwen2.5:1.5b"
    assert generator.identity.kind == "local"


def test_ollama_omits_seed_when_unset_and_tolerates_missing_counts() -> None:
    transport = FakeTransport([{"message": {"content": "hi"}}])
    response = OllamaGenerator("m", transport=transport).generate(request(seed=None))
    assert "seed" not in transport.calls[0]["payload"]["options"]
    assert "format" not in transport.calls[0]["payload"]
    assert response.prompt_tokens is None
    assert response.completion_tokens is None


def test_ollama_retries_transient_failures_then_succeeds() -> None:
    transport = FakeTransport(
        [
            ProviderError("HTTP 503", retryable=True, status=503),
            ProviderTimeoutError("slow"),
            OLLAMA_OK,
        ]
    )
    generator = OllamaGenerator("m", max_retries=2, transport=transport, sleep=no_sleep)
    assert generator.generate(request()).text == "Three times [E1]."
    assert len(transport.calls) == 3


def test_ollama_missing_model_explains_that_nothing_is_pulled_automatically() -> None:
    transport = FakeTransport([ProviderError("HTTP 404", retryable=False, status=404)])
    generator = OllamaGenerator("tiny:latest", transport=transport, sleep=no_sleep)
    with pytest.raises(ProviderError, match="ollama pull tiny:latest") as info:
        generator.generate(request())
    assert "does not download models" in str(info.value)
    assert len(transport.calls) == 1  # a 404 is not retried


@pytest.mark.parametrize(
    "body", [{}, {"message": "text"}, {"message": {"content": None}}, {"message": {}}]
)
def test_ollama_rejects_malformed_payloads(body: dict[str, Any]) -> None:
    generator = OllamaGenerator("m", transport=FakeTransport([body]))
    with pytest.raises(MalformedResponseError, match=r"message\.content"):
        generator.generate(request())


def test_ollama_lists_installed_models_and_validates_configuration() -> None:
    transport = FakeTransport([{"models": [{"name": "b:1"}, {"name": "a:2"}, "junk"]}])
    generator = OllamaGenerator("m", transport=transport)
    assert generator.installed_models() == ["a:2", "b:1"]
    assert transport.calls[0]["method"] == "GET"
    with pytest.raises(MalformedResponseError):
        OllamaGenerator("m", transport=FakeTransport([{}])).installed_models()
    with pytest.raises(ProviderError, match=r"generation\.model is required"):
        OllamaGenerator("")
    with pytest.raises(ConfigError):
        OllamaGenerator("m", base_url="file:///tmp/socket")


# --------------------------------------------------------------------------- OpenAI-compatible

OPENAI_OK = {
    "model": "served-model",
    "choices": [{"message": {"content": "Answer [E1]"}, "finish_reason": "length"}],
    "usage": {"prompt_tokens": 50, "completion_tokens": 5},
}


def test_openai_compatible_payload_headers_and_parsing() -> None:
    transport = FakeTransport([OPENAI_OK])
    generator = OpenAICompatibleGenerator(
        "my-model",
        base_url="https://llm.example/v1/",
        api_key_env="MY_KEY",
        transport=transport,
        environ={"MY_KEY": "sk-secret-value"},
    )
    response = generator.generate(request(json_output=True))
    call = transport.calls[0]
    assert call["url"] == "https://llm.example/v1/chat/completions"
    assert call["headers"] == {"Authorization": "Bearer sk-secret-value"}
    assert call["payload"] == {
        "model": "my-model",
        "messages": [
            {"role": "system", "content": "SYSTEM"},
            {"role": "user", "content": "PROMPT"},
        ],
        "max_tokens": 64,
        "temperature": 0.0,
        "seed": 7,
        "response_format": {"type": "json_object"},
    }
    assert response.text == "Answer [E1]"
    assert response.finish_reason == "length"
    assert (response.prompt_tokens, response.completion_tokens) == (50, 5)
    assert generator.identity.kind == "hosted"


def test_openai_compatible_never_exposes_the_key() -> None:
    generator = OpenAICompatibleGenerator(
        "m",
        base_url="https://llm.example/v1",
        api_key_env="MY_KEY",
        transport=FakeTransport([OPENAI_OK]),
        environ={"MY_KEY": "sk-secret-value"},
    )
    assert "sk-secret-value" not in repr(generator)
    assert "sk-secret-value" not in str(vars(generator.identity))
    generator.close()
    assert generator._api_key is None


def test_openai_compatible_requires_the_key_variable_only_when_configured() -> None:
    with pytest.raises(ConfigError, match="environment variable MISSING_KEY is not set"):
        OpenAICompatibleGenerator(
            "m", base_url="https://llm.example/v1", api_key_env="MISSING_KEY", environ={}
        )
    transport = FakeTransport([OPENAI_OK])
    keyless = OpenAICompatibleGenerator(
        "m", base_url="http://127.0.0.1:8080/v1", transport=transport, kind="local"
    )
    keyless.generate(request(seed=None))
    assert transport.calls[0]["headers"] == {}
    assert "seed" not in transport.calls[0]["payload"]
    assert keyless.identity.kind == "local"
    with pytest.raises(ConfigError, match=r"generation\.model is required"):
        OpenAICompatibleGenerator("", base_url="http://127.0.0.1/v1")


@pytest.mark.parametrize(
    ("body", "error"),
    [
        ({}, MalformedResponseError),
        ({"choices": []}, MalformedResponseError),
        ({"choices": [{"message": {"content": 5}}]}, MalformedResponseError),
        ({"error": {"message": "quota exceeded"}}, ProviderError),
    ],
)
def test_openai_compatible_rejects_malformed_payloads(
    body: dict[str, Any], error: type[Exception]
) -> None:
    generator = OpenAICompatibleGenerator(
        "m", base_url="http://127.0.0.1/v1", transport=FakeTransport([body])
    )
    with pytest.raises(error):
        generator.generate(request())


def test_openai_compatible_propagates_auth_errors_without_retry_and_retries_429() -> None:
    denied = FakeTransport([ProviderError("HTTP 401", retryable=False, status=401)])
    generator = OpenAICompatibleGenerator(
        "m", base_url="http://127.0.0.1/v1", transport=denied, sleep=no_sleep
    )
    with pytest.raises(ProviderError, match="401"):
        generator.generate(request())
    assert len(denied.calls) == 1
    limited = FakeTransport([ProviderError("HTTP 429", retryable=True, status=429), OPENAI_OK])
    generator = OpenAICompatibleGenerator(
        "m", base_url="http://127.0.0.1/v1", transport=limited, sleep=no_sleep
    )
    assert generator.generate(request()).text == "Answer [E1]"
    assert len(limited.calls) == 2
    missing_usage = FakeTransport([{"choices": [{"message": {"content": "x"}}]}])
    response = OpenAICompatibleGenerator(
        "m", base_url="http://127.0.0.1/v1", transport=missing_usage
    ).generate(request())
    assert response.prompt_tokens is None


# --------------------------------------------------------------------------- local Transformers


class _Ids(list):  # type: ignore[type-arg]
    @property
    def shape(self) -> tuple[int, int]:
        return (1, len(self))


class _FakeTokenizer:
    def __init__(self, prompt_tokens: int) -> None:
        self.prompt_tokens = prompt_tokens
        self.messages: list[dict[str, str]] = []

    def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: Any) -> _Ids:
        self.messages = messages
        assert kwargs == {"add_generation_prompt": True, "return_tensors": "pt"}
        return _Ids(range(self.prompt_tokens))

    def decode(self, tokens: list[int], skip_special_tokens: bool) -> str:
        assert skip_special_tokens is True
        return f" generated {len(tokens)} tokens "


class _FakeModel:
    def __init__(self, new_tokens: int, fail: bool = False) -> None:
        self.new_tokens = new_tokens
        self.fail = fail
        self.kwargs: dict[str, Any] = {}

    def generate(self, input_ids: _Ids, **kwargs: Any) -> list[list[int]]:
        if self.fail:
            raise RuntimeError("out of memory")
        self.kwargs = kwargs
        return [list(input_ids) + list(range(self.new_tokens))]


def test_transformers_generator_uses_chat_template_and_counts_tokens() -> None:
    tokenizer, model = _FakeTokenizer(10), _FakeModel(5)
    loads: list[tuple[str, str | None, int]] = []

    def loader(name: str, revision: str | None, threads: int) -> tuple[Any, Any]:
        loads.append((name, revision, threads))
        return tokenizer, model

    generator = TransformersGenerator("org/tiny-lm", revision="rev1", threads=2, loader=loader)
    assert loads == []  # nothing is loaded before the first request
    response = generator.generate(request(max_output_tokens=32))
    assert loads == [("org/tiny-lm", "rev1", 2)]
    assert tokenizer.messages == [
        {"role": "system", "content": "SYSTEM"},
        {"role": "user", "content": "PROMPT"},
    ]
    assert model.kwargs == {"max_new_tokens": 32, "do_sample": False}
    assert response.text == "generated 5 tokens"
    assert (response.prompt_tokens, response.completion_tokens) == (10, 5)
    assert response.finish_reason == "stop"
    generator.generate(request(temperature=0.7, max_output_tokens=5))
    assert model.kwargs == {"max_new_tokens": 5, "do_sample": True, "temperature": 0.7}
    assert len(loads) == 1
    generator.close()


def test_transformers_generator_enforces_context_window_and_wraps_failures() -> None:
    generator = TransformersGenerator(
        "m", context_window=40, loader=lambda *_: (_FakeTokenizer(30), _FakeModel(1))
    )
    with pytest.raises(ProviderError, match="exceeds the context window of 40"):
        generator.generate(request(max_output_tokens=20))
    failing = TransformersGenerator(
        "m", loader=lambda *_: (_FakeTokenizer(3), _FakeModel(1, fail=True))
    )
    with pytest.raises(ProviderError, match="local generation failed: out of memory"):
        failing.generate(request())
    truncated = TransformersGenerator("m", loader=lambda *_: (_FakeTokenizer(3), _FakeModel(8)))
    assert truncated.generate(request(max_output_tokens=8)).finish_reason == "length"
    with pytest.raises(ConfigError):
        TransformersGenerator("")


def test_transformers_generator_reports_the_missing_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real_import = builtins.__import__

    def blocked(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in {"torch", "transformers"}:
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)
    with pytest.raises(MissingExtraError, match=r"ragforge-amir\[local-llm\]"):
        TransformersGenerator("org/tiny-lm").generate(request())


# --------------------------------------------------------------------------- replay


def test_replay_miss_is_queued_once_and_answered_after_recording(tmp_path: Path) -> None:
    recording = tmp_path / "rec.jsonl"
    generator = ReplayGenerator(recording, model="claude-test")
    ask = request(prompt="What is the retry limit?")
    with pytest.raises(ReplayMissError) as info:
        generator.generate(ask)
    with pytest.raises(ReplayMissError):
        generator.generate(ask)
    pending = [json.loads(line) for line in generator.pending_path.read_text("utf-8").splitlines()]
    assert len(pending) == 1  # the same request is queued only once
    assert pending[0]["key"] == info.value.request_key == ask.key("claude-test")
    assert pending[0]["prompt"] == "What is the retry limit?"
    assert pending[0]["system"] == "SYSTEM"
    assert pending[0]["purpose"] == "answer"

    recording.write_text(
        json.dumps({"key": pending[0]["key"], "text": "3 [E1]", "completion_tokens": 4}) + "\n",
        encoding="utf-8",
    )
    replayed = ReplayGenerator(recording, model="claude-test").generate(ask)
    assert replayed.text == "3 [E1]"
    assert replayed.completion_tokens == 4
    assert replayed.prompt_tokens is None


def test_replay_key_changes_with_anything_that_changes_the_output() -> None:
    base = request()
    assert base.key("m") == request().key("m")
    assert base.key("m") != base.key("other-model")
    assert base.key("m") != request(prompt="PROMPT 2").key("m")
    assert base.key("m") != request(system="SYSTEM 2").key("m")
    assert base.key("m") != request(max_output_tokens=65).key("m")
    assert base.key("m") != request(purpose=GenerationPurpose.GRADE).key("m")
    assert base.key("m") == request(seed=99).key("m")  # the seed is not part of the key


def test_recording_wrapper_produces_a_replayable_file(tmp_path: Path) -> None:
    recording = tmp_path / "nested" / "rec.jsonl"
    inner = ScriptedGenerator({"answer": "Recorded answer [E1]"}, report_tokens=True)
    recorder = RecordingGenerator(inner, recording)
    original = recorder.generate(request())
    recorder.close()
    assert inner.closed
    replay = ReplayGenerator(recording, model="scripted").generate(request())
    assert replay.text == original.text == "Recorded answer [E1]"
    assert (replay.prompt_tokens, replay.completion_tokens) == (11, 7)


def test_corrupt_recordings_are_reported_with_line_numbers(tmp_path: Path) -> None:
    recording = tmp_path / "rec.jsonl"
    recording.write_text('{"key": "a", "text": "ok"}\n\nnot json\n', encoding="utf-8")
    with pytest.raises(ConfigError, match=r"rec\.jsonl:3: invalid JSON"):
        ReplayGenerator(recording, model="m")
    recording.write_text('{"key": "a"}\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="needs a string 'text'"):
        ReplayGenerator(recording, model="m")


# --------------------------------------------------------------------------- extractive demo


def test_extractive_generator_copies_covering_sentences_with_citations() -> None:
    generator = ExtractiveGenerator()
    response = generator.generate(
        request(
            question="Who leads the team that maintains the Ledger database?",
            evidence=(
                evidence("E1", "The Ledger database is maintained by Team Lyra. It is PostgreSQL."),
                evidence("E2", "The lead of Team Lyra is Ines Okafor. Team Vega has another lead."),
            ),
        )
    )
    assert response.text == (
        "The Ledger database is maintained by Team Lyra. [E1] "
        "The lead of Team Lyra is Ines Okafor. [E2]"
    )
    assert generator.identity.kind == "test"


def test_extractive_generator_abstains_and_is_explicit_about_its_limits() -> None:
    generator = ExtractiveGenerator()
    off_topic = (evidence("E1", "Invoices are exported as PDF files."),)
    assert generator.generate(request(question="Who is the CEO?", evidence=off_topic)).text == (
        ABSTAIN_TOKEN
    )
    assert generator.generate(request(question="Who is the CEO?")).text == ABSTAIN_TOKEN
    assert generator.generate(request(question="the of and", evidence=off_topic)).text == (
        ABSTAIN_TOKEN
    )
    direct = request(purpose=GenerationPurpose.DIRECT_ANSWER, question="What is 2 + 2?")
    assert generator.generate(direct).text == ABSTAIN_TOKEN
    with pytest.raises(ProviderError, match="cannot perform 'plan' requests"):
        generator.generate(request(purpose=GenerationPurpose.PLAN))


def test_extractive_generator_skips_headings_and_is_deterministic() -> None:
    generator = ExtractiveGenerator()
    ask = request(
        question="What is the retry policy?",
        evidence=(evidence("E1", "## Retry policy\n\nThe retry policy allows 3 attempts."),),
    )
    first = generator.generate(ask).text
    assert first == "The retry policy allows 3 attempts. [E1]"
    assert generator.generate(ask).text == first
