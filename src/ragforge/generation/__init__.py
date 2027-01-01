"""Generation providers, prompt templates and the HTTP transport."""

from ragforge.generation.extractive import ExtractiveGenerator
from ragforge.generation.http import HttpTransport, UrllibTransport, call_with_retry
from ragforge.generation.ollama import OllamaGenerator
from ragforge.generation.openai_compat import OpenAICompatibleGenerator
from ragforge.generation.prompts import ABSTAIN_TOKEN, PROMPT_VERSION
from ragforge.generation.replay import RecordingGenerator, ReplayGenerator
from ragforge.generation.transformers_local import TransformersGenerator

__all__ = [
    "ABSTAIN_TOKEN",
    "PROMPT_VERSION",
    "ExtractiveGenerator",
    "HttpTransport",
    "OllamaGenerator",
    "OpenAICompatibleGenerator",
    "RecordingGenerator",
    "ReplayGenerator",
    "TransformersGenerator",
    "UrllibTransport",
    "call_with_retry",
]
