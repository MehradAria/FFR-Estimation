"""Shared pytest fixtures for FFR-Estimation tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from tensorflow import keras

from ffr_estimation.data import generate_synthetic_dataset
from ffr_estimation.models import attach_classification_head


@pytest.fixture(scope="session")
def synthetic_dataset_dir(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Create a tiny patient-disjoint synthetic PNG dataset shared across session tests."""
    root = tmp_path_factory.mktemp("ffr_synth_data")
    return generate_synthetic_dataset(
        output_dir=root,
        n_patients=12,
        images_per_patient=2,
        image_size=(64, 64),
        classes=("FFRH", "FFRL"),
        test_fraction=0.33,
        seed=42,
    )


@pytest.fixture
def tiny_classifier_model() -> keras.Model:
    """Fast functional CNN mirroring the FFR classification head layout."""
    keras.utils.set_random_seed(42)
    inp = keras.Input(shape=(32, 32, 3), name="input_image")
    x = keras.layers.Conv2D(8, 3, padding="same", activation="relu", name="conv_1")(inp)
    x = keras.layers.BatchNormalization(name="conv_1_bn")(x)
    x = keras.layers.Conv2D(12, 3, padding="same", activation="relu", name="last_conv")(x)
    x = keras.layers.GlobalAveragePooling2D(name="gap")(x)
    base = keras.Model(inputs=inp, outputs=x, name="tiny_base")
    model = attach_classification_head(
        base_model=base,
        num_classes=2,
        dense_units=(16, 8),
        dropout_rate=0.2,
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


@pytest.fixture
def sample_unit_image() -> np.ndarray:
    """Deterministic float32 image in [0, 1]."""
    rng = np.random.default_rng(7)
    return rng.uniform(0.0, 1.0, size=(32, 32, 3)).astype(np.float32)


@pytest.fixture
def tmp_image_path(tmp_path: Path) -> Path:
    """Write a small RGB PNG file to a temporary path."""
    from PIL import Image

    rng = np.random.default_rng(123)
    arr = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    out = tmp_path / "sample.png"
    Image.fromarray(arr, mode="RGB").save(out)
    return out
