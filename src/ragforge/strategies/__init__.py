"""The bundled RAG strategies and their registration."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from pydantic import ValidationError

from ragforge import registry
from ragforge.contracts.errors import StrategyError
from ragforge.contracts.models import MetadataValue
from ragforge.contracts.protocols import Strategy
from ragforge.strategies import single_shot
from ragforge.strategies.advanced import AdvancedParams, AdvancedStrategy
from ragforge.strategies.graph import GraphParams, GraphStrategy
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


def _advanced(params: Mapping[str, MetadataValue]) -> Strategy:
    try:
        return AdvancedStrategy(AdvancedParams.model_validate(dict(params)))
    except ValidationError as exc:
        raise _bad_params("advanced", exc) from exc


def _graph(params: Mapping[str, MetadataValue]) -> Strategy:
    try:
        return GraphStrategy(GraphParams.model_validate(dict(params)))
    except ValidationError as exc:
        raise _bad_params("graph", exc) from exc


def _register_builtins() -> None:
    for name, factory in (
        ("naive", _naive),
        ("bm25", _bm25),
        ("hybrid", _hybrid),
        ("advanced", _advanced),
        ("graph", _graph),
    ):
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
    "AdvancedParams",
    "AdvancedStrategy",
    "GraphParams",
    "GraphStrategy",
    "SingleShotStrategy",
    "StrategyInfo",
    "create_strategy",
    "list_strategies",
]
