"""Tests for non-mutating native TF Grad-CAM, Grad-CAM++, and Score-CAM."""

from __future__ import annotations

import numpy as np
import pytest
from tensorflow import keras

from ffr_estimation.config import ModelConfig
from ffr_estimation.explainability import (
    SUPPORTED_CAM_METHODS,
    find_last_conv_layer,
    generate_attention_map,
)
from ffr_estimation.models import build_model


def test_cam_methods_do_not_mutate_model_predictions(
    tiny_classifier_model: keras.Model,
    sample_unit_image: np.ndarray,
) -> None:
    """Regression test: original `clone=False` mutated softmax into linear permanently!"""
    preds_before = tiny_classifier_model.predict(sample_unit_image[np.newaxis, ...], verbose=0)
    act_before = tiny_classifier_model.layers[-1].activation

    for method in SUPPORTED_CAM_METHODS:
        res = generate_attention_map(
            tiny_classifier_model,
            sample_unit_image,
            method=method,
            target_class=1,
            max_channels=6,
        )
        assert res.heatmap.shape == (32, 32)
        assert res.heatmap.dtype == np.float32
        assert np.all(np.isfinite(res.heatmap))
        assert float(res.heatmap.min()) >= 0.0
        assert float(res.heatmap.max()) <= 1.0
        assert res.target_class == 1

    preds_after = tiny_classifier_model.predict(sample_unit_image[np.newaxis, ...], verbose=0)
    assert tiny_classifier_model.layers[-1].activation == act_before
    np.testing.assert_allclose(preds_before, preds_after, atol=1e-7)
    np.testing.assert_allclose(preds_after.sum(axis=1), 1.0, atol=1e-6)


def test_gradcam_and_gradcam_pp_work_on_densenet169() -> None:
    cfg = ModelConfig(backbone="DenseNet169", weights=None)
    model = build_model(cfg, image_size=(64, 64), num_classes=2)
    img = np.random.default_rng(1).uniform(0.0, 1.0, size=(64, 64, 3)).astype(np.float32)

    last_conv = find_last_conv_layer(model, hint="relu")
    assert isinstance(last_conv, str)

    preds_before = model.predict(img[np.newaxis, ...], verbose=0)
    for method in ("GradCAM", "GradCAM++"):
        res = generate_attention_map(model, img, method=method)
        assert res.heatmap.shape == (64, 64)
        assert np.all(np.isfinite(res.heatmap))
        assert float(res.heatmap.max()) <= 1.0
    preds_after = model.predict(img[np.newaxis, ...], verbose=0)
    np.testing.assert_allclose(preds_before, preds_after, atol=1e-7)
    keras.backend.clear_session()


def test_invalid_cam_method_raises(
    tiny_classifier_model: keras.Model,
    sample_unit_image: np.ndarray,
) -> None:
    with pytest.raises(ValueError, match="Unsupported CAM method"):
        generate_attention_map(tiny_classifier_model, sample_unit_image, method="UnknownCAM")
