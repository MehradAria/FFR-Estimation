"""Tests for backbone registry, fine-tuning bug fixes, and FFRClassifier round-trip."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from tensorflow import keras

from ffr_estimation.config import SUPPORTED_BACKBONES, ModelConfig
from ffr_estimation.models import (
    BACKBONE_REGISTRY,
    FFRClassifier,
    build_model,
    fine_tune_model,
)


def test_all_registered_backbones_build_forward_pass() -> None:
    assert tuple(BACKBONE_REGISTRY.keys()) == SUPPORTED_BACKBONES
    # Spot-check input shape compatibility on fast representatives (full DenseNet169 tested below)
    for name in ("DenseNet169", "MobileNetV3Large", "Xception"):
        cfg = ModelConfig(backbone=name, weights=None)
        model = build_model(cfg, image_size=(96, 96), num_classes=2)
        out = model(np.zeros((2, 96, 96, 3), dtype=np.float32), training=False).numpy()
        assert out.shape == (2, 2)
        np.testing.assert_allclose(out.sum(axis=1), 1.0, atol=1e-5)
        keras.backend.clear_session()


def test_densenet169_fine_tune_does_not_freeze_block10_to_block19() -> None:
    """Regression test for original bug: `if not 'block1' in layer.name` froze block10..19."""
    cfg = ModelConfig(backbone="DenseNet169", weights=None, unfreeze_from_stage=2)
    model = build_model(cfg, image_size=(64, 64), num_classes=2)

    custom_opt = keras.optimizers.Adam(learning_rate=3e-5)
    fine_tune_model(
        model,
        optimizer=custom_opt,
        loss=keras.losses.CategoricalCrossentropy(),
        backbone_name="DenseNet169",
        unfreeze_from_stage=2,
        freeze_backbone_bn=True,
        freeze_head_bn=False,
    )

    # Confirm explicit optimizer argument is respected (not overridden by a global)
    assert pytest.approx(float(model.optimizer.learning_rate.numpy())) == 3e-5

    by_name = {layer.name: layer for layer in model.layers}
    # Stem and stage 1 (conv2_block*) remain frozen
    assert by_name["conv1_conv"].trainable is False
    assert by_name["conv2_block1_1_conv"].trainable is False

    # Later dense block layers containing "block1" substring MUST be trainable!
    for conv_name in (
        "conv3_block1_1_conv",
        "conv3_block10_1_conv",
        "conv4_block12_1_conv",
        "conv5_block16_1_conv",
    ):
        assert conv_name in by_name
        assert by_name[conv_name].trainable is True, f"{conv_name} should be unfrozen"

    # Backbone BatchNorm layers remain frozen; head BatchNorm layers remain trainable
    assert by_name["conv3_block10_1_bn"].trainable is False
    assert by_name["head_bn_1"].trainable is True
    assert by_name["head_dense_1"].trainable is True
    assert by_name["classifier"].trainable is True
    keras.backend.clear_session()


def test_xception_fine_tune_does_not_freeze_block10_to_block14() -> None:
    cfg = ModelConfig(backbone="Xception", weights=None, unfreeze_from_stage=2)
    model = build_model(cfg, image_size=(71, 71), num_classes=2)
    fine_tune_model(
        model,
        optimizer=keras.optimizers.Adam(learning_rate=1e-4),
        loss="categorical_crossentropy",
        backbone_name="Xception",
        unfreeze_from_stage=2,
        freeze_backbone_bn=True,
    )
    by_name = {layer.name: layer for layer in model.layers}
    assert by_name["block1_conv1"].trainable is False
    assert by_name["block10_sepconv1"].trainable is True
    assert by_name["block14_sepconv2"].trainable is True
    keras.backend.clear_session()


def test_ffr_classifier_keras_round_trip(
    tiny_classifier_model: keras.Model,
    tmp_path: Path,
    tmp_image_path: Path,
) -> None:
    model_path = tmp_path / "best_model.keras"
    meta_path = tmp_path / "metadata.json"
    tiny_classifier_model.save(model_path)
    meta_path.write_text(
        '{"classes": ["FFRH", "FFRL"], "positive_class": "FFRL", '
        '"image_size": [32, 32], "equalize_histogram": true, "preprocessing": "unit_scale"}',
        encoding="utf-8",
    )

    clf_orig = FFRClassifier(
        tiny_classifier_model,
        classes=("FFRH", "FFRL"),
        image_size=(32, 32),
    )
    clf_loaded = FFRClassifier.from_saved(model_path, metadata_path=meta_path)

    probs_orig = clf_orig.predict_proba([tmp_image_path])
    probs_loaded = clf_loaded.predict_proba([tmp_image_path])
    np.testing.assert_allclose(probs_orig, probs_loaded, atol=1e-5)

    results = clf_loaded.predict([tmp_image_path])
    assert len(results) == 1
    assert results[0].class_name in ("FFRH", "FFRL")
    assert pytest.approx(sum(results[0].probabilities.values()), abs=1e-5) == 1.0
