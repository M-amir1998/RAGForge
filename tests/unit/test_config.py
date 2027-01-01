from __future__ import annotations

from pathlib import Path

import pytest

from ragforge import PipelineConfig
from ragforge.contracts.errors import ConfigError


def test_defaults_are_offline_components() -> None:
    config = PipelineConfig()
    assert config.embedding.provider == "hashing"
    assert config.generation.provider == "extractive"
    assert config.schema_version == 1
    assert config.privacy.record_content is False


def test_unknown_keys_are_rejected_with_their_location() -> None:
    with pytest.raises(ConfigError, match=r"retrieval\.topk"):
        PipelineConfig.from_dict({"retrieval": {"topk": 3}})


def test_unsupported_schema_version_is_rejected() -> None:
    with pytest.raises(ConfigError, match="unsupported schema_version 2"):
        PipelineConfig.from_dict({"schema_version": 2})


@pytest.mark.parametrize(
    ("section", "values"),
    [
        ("chunking", {"chunk_tokens": 50, "overlap_tokens": 50}),
        ("retrieval", {"top_k": 0}),
        ("retrieval", {"bm25": {"b": 1.5}}),
        ("budget", {"max_seconds": 0}),
        ("embedding", {"dimension": 2}),
    ],
)
def test_out_of_range_values_are_rejected(section: str, values: dict[str, object]) -> None:
    with pytest.raises(ConfigError):
        PipelineConfig.from_dict({section: values})


def test_from_file_anchors_relative_paths_at_the_config_directory(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / "ragforge.yaml").write_text(
        "index:\n  path: state/index\ngeneration:\n  replay_path: rec.jsonl\n", encoding="utf-8"
    )
    config = PipelineConfig.from_file(project / "ragforge.yaml")
    assert Path(config.index.path) == project.resolve() / "state" / "index"
    assert Path(config.generation.replay_path or "") == project.resolve() / "rec.jsonl"


def test_from_file_reports_missing_invalid_and_non_mapping_files(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="cannot read config file"):
        PipelineConfig.from_file(tmp_path / "absent.yaml")
    broken = tmp_path / "broken.yaml"
    broken.write_text("index: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid YAML"):
        PipelineConfig.from_file(broken)
    listing = tmp_path / "list.yaml"
    listing.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="top level must be a mapping"):
        PipelineConfig.from_file(listing)


def test_empty_file_yields_defaults_and_yaml_round_trips(tmp_path: Path) -> None:
    empty = tmp_path / "empty.yaml"
    empty.write_text("", encoding="utf-8")
    config = PipelineConfig.from_file(empty)
    assert config.strategy.name == "hybrid"
    copy = tmp_path / "copy.yaml"
    copy.write_text(config.to_yaml(), encoding="utf-8")
    assert PipelineConfig.from_file(copy) == config


def test_with_overrides_merges_sections_and_revalidates() -> None:
    config = PipelineConfig().with_overrides(retrieval={"top_k": 9}, strategy={"name": "naive"})
    assert config.retrieval.top_k == 9
    assert config.retrieval.rrf_k == 60
    assert config.strategy.name == "naive"
    with pytest.raises(ConfigError):
        PipelineConfig().with_overrides(retrieval={"top_k": -1})
