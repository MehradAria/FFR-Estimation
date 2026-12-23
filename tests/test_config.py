"""Tests for configuration validation and YAML/JSON serialization."""

from __future__ import annotations

from pathlib import Path

import pytest

from ffr_estimation.config import (
    PUBLISHED_BACKBONES,
    SUPPORTED_BACKBONES,
    DataConfig,
    ExperimentConfig,
    ModelConfig,
    TrainConfig,
)


def test_backbone_lists_match_paper_and_extra() -> None:
    assert len(PUBLISHED_BACKBONES) == 9
    assert "InceptionV3" not in PUBLISHED_BACKBONES
    assert "InceptionV3" in SUPPORTED_BACKBONES
    assert len(SUPPORTED_BACKBONES) == 10


def test_default_yaml_loads_and_round_trips(tmp_path: Path) -> None:
    default_yaml = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    cfg = ExperimentConfig.from_yaml(default_yaml)
    assert cfg.model.backbone == "DenseNet169"
    assert cfg.data.image_size == (380, 380)
    assert cfg.data.preprocessing == "unit_scale"
    assert cfg.data.positive_class == "FFRL"

    saved_yaml = tmp_path / "roundtrip.yaml"
    cfg.to_yaml(saved_yaml)
    reloaded = ExperimentConfig.from_yaml(saved_yaml)
    assert reloaded.to_dict() == cfg.to_dict()

    saved_json = tmp_path / "roundtrip.json"
    cfg.to_json(saved_json)
    assert saved_json.is_file()


def test_invalid_configs_raise_value_error() -> None:
    with pytest.raises(ValueError, match="Unsupported backbone"):
        ModelConfig(backbone="NonExistentNet")
    with pytest.raises(ValueError, match="positive_class"):
        DataConfig(classes=("FFRH", "FFRL"), positive_class="INVALID")
    with pytest.raises(ValueError, match="val_split"):
        DataConfig(val_split=1.0)
    with pytest.raises(ValueError, match="preprocessing"):
        DataConfig(preprocessing="bad_mode")
    with pytest.raises(ValueError, match="At least one"):
        TrainConfig(phase1_epochs=0, phase2_epochs=0)
    with pytest.raises(ValueError, match="min_lr"):
        TrainConfig(phase1_lr=1e-4, phase1_min_lr=1e-2)
    with pytest.raises(FileNotFoundError):
        ExperimentConfig.from_yaml("/tmp/definitely_missing_config.yaml")
