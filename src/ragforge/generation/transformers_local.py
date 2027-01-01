"""Local CPU generation with Hugging Face Transformers (``local-llm`` extra).

Intended for small instruction-tuned checkpoints (roughly 0.1-3B parameters).
The model is loaded on first use. RAGForge does not pick or download a model
for you implicitly: ``generation.model`` must name it, and loading it will
download the weights unless they are already in the Hugging Face cache.
"""

from __future__ import annotations

import time
from typing import Any

from ragforge.contracts.errors import ConfigError, MissingExtraError, ProviderError
from ragforge.contracts.generation import GenerationRequest, GenerationResponse, GeneratorIdentity


class TransformersGenerator:
    """Runs a causal LM with its chat template.

    ``loader`` is for tests: it receives ``(model, revision, threads)`` and
    returns ``(tokenizer, model)`` objects with the small surface used below
    (``apply_chat_template``, ``decode``, ``generate``).
    """

    def __init__(
        self,
        model: str,
        *,
        revision: str | None = None,
        context_window: int = 2_048,
        threads: int = 4,
        loader: Any | None = None,
    ) -> None:
        if not model:
            raise ConfigError("generation.model is required for the transformers provider")
        self.context_window = context_window
        self.threads = threads
        self._loader = loader or _load_model
        self._loaded: tuple[Any, Any] | None = None
        self.identity = GeneratorIdentity(
            provider="transformers", model=model, revision=revision, kind="local"
        )

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        if self._loaded is None:
            self._loaded = self._loader(self.identity.model, self.identity.revision, self.threads)
        tokenizer, model = self._loaded
        messages = [
            {"role": "system", "content": request.system},
            {"role": "user", "content": request.prompt},
        ]
        started = time.perf_counter()
        try:
            input_ids = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, return_tensors="pt"
            )
            prompt_tokens = int(input_ids.shape[-1])
            if prompt_tokens + request.max_output_tokens > self.context_window:
                raise ProviderError(
                    f"prompt of {prompt_tokens} tokens plus {request.max_output_tokens} output "
                    f"tokens exceeds the context window of {self.context_window}"
                )
            sampling = request.temperature > 0
            kwargs: dict[str, Any] = {
                "max_new_tokens": request.max_output_tokens,
                "do_sample": sampling,
            }
            if sampling:
                kwargs["temperature"] = request.temperature
            output = model.generate(input_ids, **kwargs)
            new_tokens = output[0][prompt_tokens:]
            text = tokenizer.decode(new_tokens, skip_special_tokens=True)
        except ProviderError:
            raise
        except (RuntimeError, ValueError, IndexError) as exc:
            raise ProviderError(f"local generation failed: {exc}") from exc
        completion_tokens = len(new_tokens)
        return GenerationResponse(
            text=str(text).strip(),
            model=self.identity.model,
            finish_reason="length" if completion_tokens >= request.max_output_tokens else "stop",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=(time.perf_counter() - started) * 1000.0,
        )

    def close(self) -> None:
        self._loaded = None


def _load_model(name: str, revision: str | None, threads: int) -> tuple[Any, Any]:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise MissingExtraError(f"local model {name!r}", "local-llm") from exc
    torch.set_num_threads(threads)
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(name, revision=revision)
    model.eval()
    return tokenizer, model
