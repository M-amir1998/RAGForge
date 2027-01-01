"""The bundled RAG strategies and their registration."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from ragforge import registry
from ragforge.contracts.errors import StrategyError
from ragforge.contracts.models import MetadataValue
from ragforge.contracts.protocols import Strategy
from ragforge.strategies import single_shot
from ragforge.strategies.adaptive import AdaptiveParams, AdaptiveStrategy
from ragforge.strategies.advanced import AdvancedParams, AdvancedStrategy
from ragforge.strategies.agentic import AgenticParams, AgenticStrategy
from ragforge.strategies.corrective import CorrectiveParams, CorrectiveStrategy
from ragforge.strategies.graph import GraphParams, GraphStrategy
from ragforge.strategies.multi_hop import MultiHopParams, MultiHopStrategy
from ragforge.strategies.self_eval import SelfEvalParams, SelfEvaluatingStrategy
from ragforge.strategies.single_shot import SingleShotStrategy


@dataclass(frozen=True)
class StrategyInfo:
    name: str
    description: str
    llm_steps: tuple[str, ...]


def _no_params(name: str, params: Mapping[str, MetadataValue]) -> None:
    if params:
        raise StrategyError(f"strategy {name!r} takes no parameters, got {sorted(params)}")


def _bad_params(name: str, exc: ValidationError) -> StrategyError:
    details = "; ".join(
        f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}" for error in exc.errors()
    )
    return StrategyError(f"invalid parameters for strategy {name!r}: {details}")


def _naive(params: Mapping[str, MetadataValue]) -> Strategy:
    _no_params("naive", params)
    return single_shot.naive()


def _bm25(params: Mapping[str, MetadataValue]) -> Strategy:
    _no_params("bm25", params)
    return single_shot.bm25()


def _hybrid(params: Mapping[str, MetadataValue]) -> Strategy:
    _no_params("hybrid", params)
    return single_shot.hybrid()


def _with_params(
    name: str, strategy: Callable[[Any], Strategy], model: type[BaseModel]
) -> registry.StrategyFactory:
    """Factory that validates the parameter mapping with the strategy's own model."""

    def factory(params: Mapping[str, MetadataValue]) -> Strategy:
        try:
            return strategy(model.model_validate(dict(params)))
        except ValidationError as exc:
            raise _bad_params(name, exc) from exc

    return factory


BUILTIN_STRATEGIES: dict[str, registry.StrategyFactory] = {
    "naive": _naive,
    "bm25": _bm25,
    "hybrid": _hybrid,
    "advanced": _with_params("advanced", AdvancedStrategy, AdvancedParams),
    "graph": _with_params("graph", GraphStrategy, GraphParams),
    "corrective": _with_params("corrective", CorrectiveStrategy, CorrectiveParams),
    "self-eval": _with_params("self-eval", SelfEvaluatingStrategy, SelfEvalParams),
    "adaptive": _with_params("adaptive", AdaptiveStrategy, AdaptiveParams),
    "agentic": _with_params("agentic", AgenticStrategy, AgenticParams),
    "multi-hop": _with_params("multi-hop", MultiHopStrategy, MultiHopParams),
}


def _register_builtins() -> None:
    for name, factory in BUILTIN_STRATEGIES.items():
        if name not in registry.strategies:
            registry.strategies.register(name, factory)


_register_builtins()


def create_strategy(name: str, params: Mapping[str, MetadataValue] | None = None) -> Strategy:
    """Instantiate a registered strategy with validated parameters."""
    return registry.strategies.get(name)(params or {})


def list_strategies() -> list[StrategyInfo]:
    """Describe every registered strategy with its default parameters."""
    infos = []
    for name in registry.strategies.names():
        strategy = create_strategy(name)
        infos.append(StrategyInfo(strategy.name, strategy.description, strategy.llm_steps))
    return infos


__all__ = [
    "BUILTIN_STRATEGIES",
    "AdaptiveParams",
    "AdaptiveStrategy",
    "AdvancedParams",
    "AdvancedStrategy",
    "AgenticParams",
    "AgenticStrategy",
    "CorrectiveParams",
    "CorrectiveStrategy",
    "GraphParams",
    "GraphStrategy",
    "MultiHopParams",
    "MultiHopStrategy",
    "SelfEvalParams",
    "SelfEvaluatingStrategy",
    "SingleShotStrategy",
    "StrategyInfo",
    "create_strategy",
    "list_strategies",
]
