"""Typed request/response for text generation providers."""

from __future__ import annotations

from enum import StrEnum

from pydantic import Field

from ragforge.contracts.ids import stable_hash
from ragforge.contracts.models import Evidence, Model


class GenerationPurpose(StrEnum):
    """Why the pipeline is calling the model. Recorded in traces and replay logs."""

    ANSWER = "answer"
    DIRECT_ANSWER = "direct_answer"
    REWRITE = "rewrite"
    DECOMPOSE = "decompose"
    GRADE = "grade"
    VERIFY = "verify"
    REVISE = "revise"
    PLAN = "plan"


class GeneratorIdentity(Model):
    """Which model produced an answer. ``kind`` separates real models from the
    deterministic demo generator and from replayed recordings."""

    provider: str
    model: str
    revision: str | None = None
    kind: str = Field(description="'test', 'local', 'hosted' or 'replay'.")


class GenerationRequest(Model):
    """One model call.

    ``question`` and ``evidence`` repeat, in structured form, what is already
    rendered into ``prompt``. Real providers ignore them; the deterministic
    demo generator uses them so it never has to parse prompt text.
    """

    purpose: GenerationPurpose
    system: str
    prompt: str
    question: str = ""
    evidence: tuple[Evidence, ...] = ()
    max_output_tokens: int = Field(default=256, ge=1)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    seed: int | None = None
    json_output: bool = False

    def key(self, model: str) -> str:
        """Stable hash of everything that determines the response (replay key)."""
        return stable_hash(
            model,
            self.purpose.value,
            self.system,
            self.prompt,
            str(self.max_output_tokens),
            f"{self.temperature:.3f}",
            str(self.json_output),
        )[:32]


class GenerationResponse(Model):
    """Provider output. Token counts are None when the provider did not report them."""

    text: str
    model: str
    finish_reason: str = "stop"
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_ms: float = 0.0
