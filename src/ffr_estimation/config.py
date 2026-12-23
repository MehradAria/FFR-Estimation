"""Validated dataclass configurations and YAML/JSON serialization for FFR-Estimation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

VALID_PREPROCESSING_MODES = ("unit_scale", "backbone")
VALID_MIXED_PRECISION = ("none", "mixed_float16", "mixed_bfloat16")

PUBLISHED_BACKBONES: tuple[str, ...] = (
    "DenseNet121",
    "DenseNet169",
    "DenseNet201",
    "InceptionResNetV2",
    "VGG16",
    "VGG19",
    "ResNet50V2",
    "Xception",
    "MobileNetV3Large",
)

# InceptionV3 was mentioned in the original README (10 networks) though omitted from
# Table 5 of Arefinia et al. (2024) (9 networks); supported as an optional extra.
OPTIONAL_BACKBONES: tuple[str, ...] = ("InceptionV3",)
SUPPORTED_BACKBONES: tuple[str, ...] = PUBLISHED_BACKBONES + OPTIONAL_BACKBONES


@dataclass
class AugmentationConfig:
    """Data augmentation parameters applied strictly to the training split."""

    enabled: bool = True
    rotation_factor: float = 0.3
    translation_height: float = 0.15
    translation_width: float = 0.15
    zoom_factor: float = 0.15
    contrast_factor: float = 0.15

    def __post_init__(self) -> None:
        if not 0.0 <= self.rotation_factor <= 1.0:
            raise ValueError(f"rotation_factor must be in [0.0, 1.0], got {self.rotation_factor}")
        if not 0.0 <= self.translation_height < 1.0:
            raise ValueError(
                f"translation_height must be in [0.0, 1.0), got {self.translation_height}"
            )
        if not 0.0 <= self.translation_width < 1.0:
            raise ValueError(
                f"translation_width must be in [0.0, 1.0), got {self.translation_width}"
            )
        if not 0.0 <= self.zoom_factor < 1.0:
            raise ValueError(f"zoom_factor must be in [0.0, 1.0), got {self.zoom_factor}")
        if not 0.0 <= self.contrast_factor <= 1.0:
            raise ValueError(f"contrast_factor must be in [0.0, 1.0], got {self.contrast_factor}")


@dataclass
class DataConfig:
    """Dataset discovery, preprocessing, splitting, and batching configuration."""

    train_dir: str = "data/Train"
    test_dir: str | None = "data/Test"
    metadata_csv: str | None = None
    classes: tuple[str, ...] = ("FFRH", "FFRL")
    positive_class: str = "FFRL"
    image_size: tuple[int, int] = (380, 380)
    batch_size: int = 32
    val_split: float = 0.2
    equalize_histogram: bool = True
    preprocessing: str = "unit_scale"
    cache: bool = True
    shuffle_buffer: int = 1000
    group_column: str = "patient_id"
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)

    def __post_init__(self) -> None:
        # Normalize list inputs from YAML/JSON into tuples
        self.classes = tuple(self.classes)
        self.image_size = (int(self.image_size[0]), int(self.image_size[1]))

        if len(self.classes) < 2:
            raise ValueError(f"At least 2 classes are required, got {self.classes}")
        if len(set(self.classes)) != len(self.classes):
            raise ValueError(f"Class names must be unique, got {self.classes}")
        if self.positive_class not in self.classes:
            raise ValueError(
                f"positive_class '{self.positive_class}' must be one of {self.classes}"
            )
        if self.image_size[0] < 32 or self.image_size[1] < 32:
            raise ValueError(f"image_size dimensions must be >= 32, got {self.image_size}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if not 0.0 < self.val_split < 1.0:
            raise ValueError(f"val_split must be in (0.0, 1.0), got {self.val_split}")
        if self.preprocessing not in VALID_PREPROCESSING_MODES:
            raise ValueError(
                f"preprocessing must be one of {VALID_PREPROCESSING_MODES}, "
                f"got '{self.preprocessing}'"
            )
        if self.shuffle_buffer < 1:
            raise ValueError(f"shuffle_buffer must be >= 1, got {self.shuffle_buffer}")


@dataclass
class ModelConfig:
    """Feature extractor and classification head configuration."""

    backbone: str = "DenseNet169"
    weights: str | None = "imagenet"
    dense_units: tuple[int, ...] = (512, 256)
    dropout_rate: float = 0.2
    l1_reg: float = 1e-5
    l2_reg: float = 1e-4
    label_smoothing: float = 0.2
    unfreeze_from_stage: int = 2
    freeze_backbone_bn: bool = True
    freeze_head_bn: bool = False

    def __post_init__(self) -> None:
        self.dense_units = tuple(int(u) for u in self.dense_units)
        if self.backbone not in SUPPORTED_BACKBONES:
            raise ValueError(
                f"Unsupported backbone '{self.backbone}'. Choose from {SUPPORTED_BACKBONES}."
            )
        if self.weights not in ("imagenet", None) and not Path(self.weights).exists():
            # Also allow local .h5/.weights.h5 paths
            raise ValueError(
                f"weights must be 'imagenet', None, or an existing file path; got '{self.weights}'"
            )
        if not self.dense_units or any(u < 1 for u in self.dense_units):
            raise ValueError(
                f"dense_units must be a non-empty sequence of positive ints, got {self.dense_units}"
            )
        if not 0.0 <= self.dropout_rate < 1.0:
            raise ValueError(f"dropout_rate must be in [0.0, 1.0), got {self.dropout_rate}")
        if self.l1_reg < 0.0 or self.l2_reg < 0.0:
            raise ValueError("l1_reg and l2_reg must be non-negative.")
        if not 0.0 <= self.label_smoothing < 1.0:
            raise ValueError(f"label_smoothing must be in [0.0, 1.0), got {self.label_smoothing}")
        if self.unfreeze_from_stage < 0:
            raise ValueError(f"unfreeze_from_stage must be >= 0, got {self.unfreeze_from_stage}")


@dataclass
class TrainConfig:
    """Two-phase transfer-learning, scheduling, and runtime configuration."""

    seed: int = 42
    deterministic: bool = False
    mixed_precision: str = "none"
    xla_jit: bool = False
    phase1_epochs: int = 120
    phase1_lr: float = 1e-3
    phase1_min_lr: float = 1e-5
    phase1_early_stopping: int = 10
    phase2_epochs: int = 600
    phase2_lr: float = 1e-4
    phase2_min_lr: float = 1e-6
    phase2_early_stopping: int = 100
    reduce_lr_factor: float = 0.8
    reduce_lr_patience: int = 10
    reduce_lr_min_delta: float = 1e-4
    use_class_weight: bool = True
    cosine_restarts: bool = False
    n_folds: int = 5
    output_dir: str = "outputs"

    def __post_init__(self) -> None:
        if self.mixed_precision not in VALID_MIXED_PRECISION:
            raise ValueError(
                f"mixed_precision must be one of {VALID_MIXED_PRECISION}, "
                f"got '{self.mixed_precision}'"
            )
        if self.phase1_epochs < 0 or self.phase2_epochs < 0:
            raise ValueError("Epoch counts must be non-negative.")
        if self.phase1_epochs == 0 and self.phase2_epochs == 0:
            raise ValueError("At least one of phase1_epochs or phase2_epochs must be > 0.")
        if self.phase1_lr <= 0.0 or self.phase2_lr <= 0.0:
            raise ValueError("Learning rates must be strictly positive.")
        if not 0.0 <= self.phase1_min_lr <= self.phase1_lr:
            raise ValueError("phase1_min_lr must satisfy 0 <= min_lr <= phase1_lr.")
        if not 0.0 <= self.phase2_min_lr <= self.phase2_lr:
            raise ValueError("phase2_min_lr must satisfy 0 <= min_lr <= phase2_lr.")
        if not 0.0 < self.reduce_lr_factor < 1.0:
            raise ValueError(f"reduce_lr_factor must be in (0.0, 1.0), got {self.reduce_lr_factor}")
        if self.reduce_lr_patience < 1:
            raise ValueError("reduce_lr_patience must be >= 1.")
        if self.phase1_early_stopping < 1 or self.phase2_early_stopping < 1:
            raise ValueError("Early stopping patience values must be >= 1.")
        if self.n_folds < 2:
            raise ValueError(f"n_folds must be >= 2, got {self.n_folds}")


@dataclass
class ExperimentConfig:
    """Top-level configuration combining data, model, and training settings."""

    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict[str, Any]:
        """Convert config tree to a JSON/YAML-serializable dictionary."""
        raw = asdict(self)
        raw["data"]["classes"] = list(self.data.classes)
        raw["data"]["image_size"] = list(self.data.image_size)
        raw["model"]["dense_units"] = list(self.model.dense_units)
        return raw

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ExperimentConfig:
        """Construct and validate an ExperimentConfig from a nested mapping."""
        data_raw = dict(payload.get("data", {}))
        aug_raw = data_raw.pop("augmentation", None)
        if isinstance(aug_raw, dict):
            data_raw["augmentation"] = AugmentationConfig(**aug_raw)
        elif isinstance(aug_raw, AugmentationConfig):
            data_raw["augmentation"] = aug_raw

        model_raw = dict(payload.get("model", {}))
        train_raw = dict(payload.get("training", {}))
        return cls(
            data=DataConfig(**data_raw),
            model=ModelConfig(**model_raw),
            training=TrainConfig(**train_raw),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentConfig:
        """Load and validate an ExperimentConfig from a YAML file."""
        cfg_path = Path(path)
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Config file not found: {cfg_path}")
        with cfg_path.open("r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"Expected a YAML mapping in {cfg_path}, got {type(loaded).__name__}")
        return cls.from_dict(loaded)

    def to_yaml(self, path: str | Path) -> Path:
        """Persist configuration to YAML."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(self.to_dict(), fh, sort_keys=False)
        return out_path

    def to_json(self, path: str | Path) -> Path:
        """Persist configuration to JSON."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)
        return out_path
