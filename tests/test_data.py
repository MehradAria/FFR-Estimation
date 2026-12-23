"""Tests for dataset discovery, leak-free splitting, equalization, and tf.data pipelines."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tensorflow as tf
from PIL import Image

from ffr_estimation.config import DataConfig
from ffr_estimation.data import (
    SampleRecord,
    build_dataset,
    compute_class_weights,
    count_classes,
    dataset_to_numpy,
    discover_samples,
    equalize_histogram,
    equalize_histogram_numpy,
    load_image_array,
    make_cv_splits,
    split_train_val,
)


def test_discover_samples_matches_exact_parent_dir_not_substring(tmp_path: Path) -> None:
    """Adversarial regression test: parent path contains 'FFRH' while label dir is 'FFRL'."""
    root = tmp_path / "FFRH_cohort" / "Train"
    (root / "FFRL").mkdir(parents=True)
    (root / "FFRH").mkdir(parents=True)
    img = Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8))
    img.save(root / "FFRL" / "img_0.png")
    img.save(root / "FFRH" / "img_1.png")
    # Non-image file should be ignored
    (root / "FFRH" / "notes.txt").write_text("ignore", encoding="utf-8")

    samples = discover_samples(root, classes=("FFRH", "FFRL"))
    assert len(samples) == 2
    by_name = {Path(s.path).name: s for s in samples}
    assert by_name["img_0.png"].label_name == "FFRL"
    assert by_name["img_0.png"].label_index == 1
    assert by_name["img_1.png"].label_name == "FFRH"
    assert by_name["img_1.png"].label_index == 0


def test_equalize_histogram_matches_numpy_reference_and_constant_image() -> None:
    rng = np.random.default_rng(0)
    arr = rng.integers(30, 180, size=(37, 41, 3), dtype=np.uint8)
    expected = equalize_histogram_numpy(arr)
    actual = equalize_histogram(tf.convert_to_tensor(arr, dtype=tf.uint8)).numpy()
    np.testing.assert_array_equal(actual, expected)

    # Constant image edge case must not divide by zero or produce NaN
    const_img = np.full((16, 16, 3), 127, dtype=np.uint8)
    eq_const = equalize_histogram(tf.convert_to_tensor(const_img, dtype=tf.uint8)).numpy()
    np.testing.assert_array_equal(eq_const, const_img)


def test_load_image_array_no_double_normalization_regression() -> None:
    """uint8 [0, 255], float32 [0, 1], and float32 [0, 255] must yield identical tensors."""
    rng = np.random.default_rng(99)
    arr_u8 = rng.integers(10, 240, size=(48, 48, 3), dtype=np.uint8)
    arr_f01 = arr_u8.astype(np.float32) / 255.0
    arr_f255 = arr_u8.astype(np.float32)

    out_u8 = load_image_array(arr_u8, (32, 32), equalize=False, preprocessing="unit_scale")
    out_f01 = load_image_array(arr_f01, (32, 32), equalize=False, preprocessing="unit_scale")
    out_f255 = load_image_array(arr_f255, (32, 32), equalize=False, preprocessing="unit_scale")

    np.testing.assert_allclose(out_u8, out_f01, atol=1e-5)
    np.testing.assert_allclose(out_u8, out_f255, atol=1e-5)
    assert float(out_f01.max()) > 0.5  # Would be < 0.004 under the old x/255 bug!


def test_compute_class_weights_and_zero_guard() -> None:
    samples = [
        SampleRecord("a.png", "FFRH", 0),
        SampleRecord("b.png", "FFRH", 0),
        SampleRecord("c.png", "FFRH", 0),
        SampleRecord("d.png", "FFRL", 1),
    ]
    counts = count_classes(samples, ("FFRH", "FFRL"))
    assert counts == {"FFRH": 3, "FFRL": 1}

    weights = compute_class_weights(samples, ("FFRH", "FFRL"))
    assert pytest.approx(weights[0]) == 4 / (2 * 3)
    assert pytest.approx(weights[1]) == 4 / (2 * 1)

    with pytest.raises(ValueError, match="has 0 samples"):
        compute_class_weights(samples[:3], ("FFRH", "FFRL"))


def test_patient_grouped_splits_have_zero_leakage(synthetic_dataset_dir: dict[str, Any]) -> None:
    train_samples = discover_samples(
        synthetic_dataset_dir["train_dir"],
        classes=("FFRH", "FFRL"),
        metadata_csv=synthetic_dataset_dir["metadata_csv"],
    )
    test_samples = discover_samples(
        synthetic_dataset_dir["test_dir"],
        classes=("FFRH", "FFRL"),
        metadata_csv=synthetic_dataset_dir["metadata_csv"],
    )
    assert {s.patient_id for s in train_samples}.isdisjoint({s.patient_id for s in test_samples})

    tr, va = split_train_val(train_samples, val_split=0.25, seed=42)
    assert {s.patient_id for s in tr}.isdisjoint({s.patient_id for s in va})

    folds = make_cv_splits(train_samples, n_folds=3, seed=42)
    assert len(folds) == 3
    for fold_tr, fold_va in folds:
        assert {s.patient_id for s in fold_tr}.isdisjoint({s.patient_id for s in fold_va})


def test_split_warns_without_patient_ids() -> None:
    samples = [
        SampleRecord(f"img_{i}.png", "FFRH" if i % 2 == 0 else "FFRL", i % 2) for i in range(10)
    ]
    with pytest.warns(UserWarning, match="No patient_id metadata supplied"):
        split_train_val(samples, val_split=0.2, seed=42)


def test_test_dataset_order_is_deterministic(synthetic_dataset_dir: dict[str, Any]) -> None:
    test_samples = discover_samples(
        synthetic_dataset_dir["test_dir"],
        classes=("FFRH", "FFRL"),
        metadata_csv=synthetic_dataset_dir["metadata_csv"],
    )
    cfg = DataConfig(image_size=(32, 32), batch_size=4, cache=False)
    ds = build_dataset(test_samples, cfg, is_training=False)

    x1, y1 = dataset_to_numpy(ds)
    x2, y2 = dataset_to_numpy(ds)
    np.testing.assert_array_equal(x1, x2)
    np.testing.assert_array_equal(y1, y2)
    assert y1.shape == (len(test_samples), 2)

    empty_ds = tf.data.Dataset.from_tensor_slices(
        (np.empty((0, 32, 32, 3), np.float32), np.empty((0, 2), np.float32))
    ).batch(2)
    with pytest.raises(ValueError, match="empty tf.data.Dataset"):
        dataset_to_numpy(empty_ds)
