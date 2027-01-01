"""Shared fixtures and the offline guard for the default test suite."""

from __future__ import annotations

import socket
from collections.abc import Callable, Iterator
from importlib import resources
from pathlib import Path
from typing import Any

import pytest

from ragforge import PipelineConfig, RAGPipeline

_LOOPBACK = {"127.0.0.1", "::1", "localhost"}


@pytest.fixture(autouse=True)
def _no_external_network(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any test that opens a non-loopback connection.

    The default suite must run offline. Tests that really need the network
    carry the ``network`` marker and are opt-in.
    """
    if request.node.get_closest_marker("network"):
        return
    original = socket.socket.connect

    def guarded(self: socket.socket, address: Any) -> Any:
        host = address[0] if isinstance(address, tuple) else address
        if host not in _LOOPBACK:
            raise AssertionError(f"test tried to open a network connection to {host!r}")
        return original(self, address)

    monkeypatch.setattr(socket.socket, "connect", guarded)


@pytest.fixture(scope="session")
def demo_root() -> Path:
    """Directory of the bundled demo corpus (documents/, questions.jsonl)."""
    return Path(str(resources.files("ragforge.resources").joinpath("demo")))


@pytest.fixture
def make_config(tmp_path: Path) -> Callable[..., PipelineConfig]:
    """Build a config whose index lives in the test's temporary directory."""

    def factory(**sections: Any) -> PipelineConfig:
        data: dict[str, Any] = {
            "index": {"path": str(tmp_path / "index")},
            "chunking": {"strategy": "markdown", "chunk_tokens": 120, "overlap_tokens": 20},
            "graph": {"enabled": True},
        }
        for key, value in sections.items():
            data[key] = {**data.get(key, {}), **value} if isinstance(value, dict) else value
        return PipelineConfig.from_dict(data)

    return factory


@pytest.fixture
def pipeline(make_config: Callable[..., PipelineConfig], demo_root: Path) -> Iterator[RAGPipeline]:
    """A pipeline with the demo corpus ingested (fresh per test)."""
    with RAGPipeline.from_config(make_config()) as instance:
        report = instance.ingest([demo_root / "documents"])
        assert report.ok, report.failures
        yield instance


@pytest.fixture(scope="module")
def shared_pipeline(
    tmp_path_factory: pytest.TempPathFactory, demo_root: Path
) -> Iterator[RAGPipeline]:
    """Read-only pipeline shared by the tests of one module (faster)."""
    directory = tmp_path_factory.mktemp("shared-index")
    config = PipelineConfig.from_dict(
        {
            "index": {"path": str(directory / "index")},
            "chunking": {"strategy": "markdown", "chunk_tokens": 120, "overlap_tokens": 20},
            "graph": {"enabled": True},
        }
    )
    with RAGPipeline.from_config(config) as instance:
        assert instance.ingest([demo_root / "documents"]).ok
        yield instance
