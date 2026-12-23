"""Dataset discovery, leak-free splitting, preprocessing, tf.data pipelines, and synthetic demo data."""

from __future__ import annotations

import csv
import logging
import math
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image, ImageDraw
from sklearn.model_selection import (
    GroupShuffleSplit,
    StratifiedGroupKFold,
    StratifiedKFold,
    StratifiedShuffleSplit,
)
from tensorflow import keras

from ffr_estimation.config import DataConfig

logger = logging.getLogger(__name__)

SUPPORTED_IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".gif"})


@dataclass(frozen=True)
class SampleRecord:
    """Single image sample with verified label and optional patient group ID."""

    path: str
    label_name: str
    label_index: int
    patient_id: str | None = None


def _is_remote_uri(path_str: str) -> bool:
    return "://" in path_str


def _parent_name(path_str: str) -> str:
    if _is_remote_uri(path_str):
        return PurePosixPath(path_str.split("://", 1)[1]).parent.name
    return Path(path_str).parent.name


def _suffix(path_str: str) -> str:
    if _is_remote_uri(path_str):
        return PurePosixPath(path_str.split("://", 1)[1]).suffix.lower()
    return Path(path_str).suffix.lower()


def _join_uri_or_path(base: str, pattern: str) -> str:
    if _is_remote_uri(base):
        return f"{base.rstrip('/')}/{pattern.lstrip('/')}"
    return str(Path(base) / pattern)


def _match_class_from_path(path_str: str, classes: tuple[str, ...]) -> str | None:
    """Return class label only if the immediate parent directory matches exactly.

    Fixes the original notebook's brittle `if subfolder in filename` check, which
    miscounted samples when a parent path happened to contain 'FFRH' or 'FFRL'.
    """
    parent = _parent_name(path_str)
    if parent in classes:
        return parent
    return None


def discover_samples(
    root_dir: str | Path,
    classes: Sequence[str] = ("FFRH", "FFRL"),
    metadata_csv: str | Path | None = None,
    group_column: str = "patient_id",
) -> list[SampleRecord]:
    """Discover labeled image samples from a directory tree (local or GCS) or metadata CSV.

    Directory mode expects `<root_dir>/<class_name>/<image_file>`.
    CSV mode expects columns `path`, `label`, and optionally `<group_column>`.
    """
    classes_tuple = tuple(classes)
    class_to_idx = {name: idx for idx, name in enumerate(classes_tuple)}

    if metadata_csv is not None:
        return _discover_from_csv(
            metadata_csv=Path(metadata_csv),
            base_dir=str(root_dir),
            classes=classes_tuple,
            class_to_idx=class_to_idx,
            group_column=group_column,
        )

    root_str = str(root_dir)
    if not _is_remote_uri(root_str) and not Path(root_str).is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root_str}")

    raw_files = sorted(tf.io.gfile.glob(_join_uri_or_path(root_str, "*/*")))
    records: list[SampleRecord] = []
    for file_path in raw_files:
        if _suffix(file_path) not in SUPPORTED_IMAGE_EXTENSIONS:
            continue
        label_name = _match_class_from_path(file_path, classes_tuple)
        if label_name is None:
            continue
        records.append(
            SampleRecord(
                path=file_path,
                label_name=label_name,
                label_index=class_to_idx[label_name],
            )
        )

    if not records:
        raise ValueError(
            f"No supported images ({sorted(SUPPORTED_IMAGE_EXTENSIONS)}) found under "
            f"'{root_str}/<class>/' for classes {classes_tuple}."
        )
    return records


def _discover_from_csv(
    metadata_csv: Path,
    base_dir: str,
    classes: tuple[str, ...],
    class_to_idx: dict[str, int],
    group_column: str,
) -> list[SampleRecord]:
    if not metadata_csv.is_file():
        raise FileNotFoundError(f"Metadata CSV not found: {metadata_csv}")

    df = pd.read_csv(metadata_csv)
    required = {"path", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Metadata CSV missing required columns: {sorted(missing)}")

    # Optionally filter rows matching a split folder when CSV stores both Train & Test
    has_group = group_column in df.columns
    has_split = "split" in df.columns
    target_split = Path(base_dir).name.lower()

    if has_split and target_split in set(df["split"].astype(str).str.lower()):
        df = df[df["split"].astype(str).str.lower() == target_split]

    records: list[SampleRecord] = []
    for row in df.to_dict(orient="records"):
        raw_path = str(row["path"])
        if _is_remote_uri(raw_path) or Path(raw_path).is_absolute():
            resolved = raw_path
        elif Path(raw_path).exists():
            resolved = str(Path(raw_path))
        elif (metadata_csv.parent / raw_path).exists():
            resolved = str(metadata_csv.parent / raw_path)
        else:
            resolved = _join_uri_or_path(base_dir, raw_path)

        label_name = str(row["label"])
        if label_name not in class_to_idx:
            raise ValueError(
                f"Unknown label '{label_name}' in {metadata_csv}. Expected one of {classes}."
            )
        patient_val = row.get(group_column) if has_group else None
        patient_id = None if pd.isna(patient_val) or patient_val is None else str(patient_val)
        records.append(
            SampleRecord(
                path=resolved,
                label_name=label_name,
                label_index=class_to_idx[label_name],
                patient_id=patient_id,
            )
        )

    if not records:
        raise ValueError(f"Metadata CSV '{metadata_csv}' yielded zero samples for '{base_dir}'.")
    return records


def count_classes(
    samples: Sequence[SampleRecord],
    classes: Sequence[str],
) -> dict[str, int]:
    """Count samples per class preserving canonical `classes` ordering."""
    counts = {cls_name: 0 for cls_name in classes}
    for sample in samples:
        if sample.label_name not in counts:
            raise ValueError(
                f"Sample label '{sample.label_name}' is not in classes {tuple(classes)}."
            )
        counts[sample.label_name] += 1
    return counts


def compute_class_weights(
    samples: Sequence[SampleRecord],
    classes: Sequence[str],
) -> dict[int, float]:
    """Compute balanced inverse-frequency class weights ordered by class index.

    Formula: total / (num_classes * class_count). Guards against zero-count classes.
    """
    counts = count_classes(samples, classes)
    total = len(samples)
    num_classes = len(classes)

    weights: dict[int, float] = {}
    for idx, cls_name in enumerate(classes):
        cls_count = counts[cls_name]
        if cls_count == 0:
            raise ValueError(
                f"Cannot compute class weights: class '{cls_name}' has 0 samples. "
                "Provide samples for every class or disable use_class_weight."
            )
        weights[idx] = total / (num_classes * cls_count)
    return weights


def split_train_val(
    samples: Sequence[SampleRecord],
    val_split: float = 0.2,
    seed: int = 42,
) -> tuple[list[SampleRecord], list[SampleRecord]]:
    """Split samples into training and validation subsets without leaking patients.

    Uses GroupShuffleSplit when patient IDs are available (preferred for medical video
    frames), and falls back to StratifiedShuffleSplit with a warning otherwise.
    """
    if not 0.0 < val_split < 1.0:
        raise ValueError(f"val_split must be in (0.0, 1.0), got {val_split}")
    if len(samples) < 2:
        raise ValueError(f"Need at least 2 samples to split train/val, got {len(samples)}")

    labels = np.array([s.label_index for s in samples])
    indices = np.arange(len(samples))
    groups_raw = [s.patient_id for s in samples]
    all_have_groups = all(g is not None and g != "" for g in groups_raw)

    if all_have_groups:
        groups = np.array(groups_raw)
        n_groups = len(set(groups_raw))
        if n_groups < 2:
            raise ValueError(
                f"Need at least 2 distinct patient groups for a leak-free split, got {n_groups}."
            )
        # Prefer StratifiedGroupKFold when feasible for class balance across groups
        n_splits = max(2, round(1.0 / val_split))
        if n_groups >= n_splits and len(np.unique(labels)) >= 2:
            sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            train_idx, val_idx = next(sgkf.split(indices, labels, groups))
        else:
            gss = GroupShuffleSplit(n_splits=1, test_size=val_split, random_state=seed)
            train_idx, val_idx = next(gss.split(indices, labels, groups))
        logger.info(
            "Performed patient-grouped train/val split (%d train, %d val across %d patients).",
            len(train_idx),
            len(val_idx),
            n_groups,
        )
    else:
        warnings.warn(
            "No patient_id metadata supplied; falling back to frame-level StratifiedShuffleSplit. "
            "If multiple frames come from the same patient, this can leak patient identity "
            "between train and validation splits.",
            UserWarning,
            stacklevel=2,
        )
        sss = StratifiedShuffleSplit(n_splits=1, test_size=val_split, random_state=seed)
        train_idx, val_idx = next(sss.split(indices, labels))

    return [samples[i] for i in train_idx], [samples[i] for i in val_idx]


def make_cv_splits(
    samples: Sequence[SampleRecord],
    n_folds: int = 5,
    seed: int = 42,
) -> list[tuple[list[SampleRecord], list[SampleRecord]]]:
    """Generate stratified (and patient-grouped when possible) k-fold CV splits."""
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")

    labels = np.array([s.label_index for s in samples])
    indices = np.arange(len(samples))
    groups_raw = [s.patient_id for s in samples]
    all_have_groups = all(g is not None and g != "" for g in groups_raw)

    if all_have_groups:
        groups = np.array(groups_raw)
        n_groups = len(set(groups_raw))
        if n_groups < n_folds:
            raise ValueError(
                f"Cannot create {n_folds} patient-grouped folds with only {n_groups} patients."
            )
        splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        raw_splits = splitter.split(indices, labels, groups)
    else:
        warnings.warn(
            "No patient_id metadata supplied; falling back to frame-level StratifiedKFold.",
            UserWarning,
            stacklevel=2,
        )
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        raw_splits = skf.split(indices, labels)

    return [([samples[i] for i in tr], [samples[i] for i in va]) for tr, va in raw_splits]


def _equalize_channel_uint8(channel: tf.Tensor) -> tf.Tensor:
    """Equalize a single 2D uint8 channel via its cumulative distribution function (CDF)."""
    flat = tf.cast(tf.reshape(channel, [-1]), tf.int32)
    # Upper bound 256 ensures integer value 255 lands strictly in bin 255.
    hist = tf.histogram_fixed_width(flat, value_range=[0, 256], nbins=256)
    cdf = tf.cumsum(hist)
    nonzero = tf.boolean_mask(cdf, cdf > 0)
    total = tf.size(flat, out_type=tf.int32)

    def _apply_lut() -> tf.Tensor:
        cdf_min = nonzero[0]
        denom = total - cdf_min

        def _remap() -> tf.Tensor:
            scaled = tf.cast(cdf - cdf_min, tf.float32) * (255.0 / tf.cast(denom, tf.float32))
            lut = tf.cast(tf.clip_by_value(tf.round(scaled), 0.0, 255.0), tf.uint8)
            return tf.gather(lut, flat)

        # Constant image (single unique intensity) -> leave unchanged to avoid div-by-zero
        mapped = tf.cond(denom > 0, _remap, lambda: channel_flat_uint8())
        return tf.reshape(mapped, tf.shape(channel))

    def channel_flat_uint8() -> tf.Tensor:
        return tf.cast(flat, tf.uint8)

    return tf.cond(tf.size(nonzero) > 0, _apply_lut, lambda: channel)


def equalize_histogram(image: tf.Tensor) -> tf.Tensor:
    """Apply channel-wise histogram equalization to a uint8 image tensor (H, W, C).

    Pure-TensorFlow replacement for the EOL `tensorflow_addons.image.equalize`.
    Implements the paper's Eq. 2 CDF redistribution without third-party dependencies.
    """
    if image.dtype != tf.uint8:
        image = tf.cast(tf.clip_by_value(tf.round(image), 0.0, 255.0), tf.uint8)
    channels = tf.unstack(image, axis=-1)
    equalized = [_equalize_channel_uint8(ch) for ch in channels]
    return tf.stack(equalized, axis=-1)


def equalize_histogram_numpy(image: np.ndarray) -> np.ndarray:
    """Reference NumPy channel-wise histogram equalization on uint8 (H, W, C) arrays."""
    if image.dtype != np.uint8:
        raise ValueError(f"Expected uint8 image array, got dtype={image.dtype}")
    out = np.empty_like(image)
    for c in range(image.shape[-1]):
        ch = image[..., c]
        hist = np.bincount(ch.ravel(), minlength=256)
        cdf = hist.cumsum()
        nonzero = cdf[cdf > 0]
        if nonzero.size == 0 or ch.size == nonzero[0]:
            out[..., c] = ch
            continue
        cdf_min = nonzero[0]
        lut = np.round((cdf - cdf_min) * 255.0 / (ch.size - cdf_min)).clip(0, 255).astype(np.uint8)
        out[..., c] = lut[ch]
    return out


def build_augmentation(data_config: DataConfig) -> keras.Sequential | None:
    """Build the Keras 3 training-only augmentation pipeline matching Table 3."""
    aug = data_config.augmentation
    if not aug.enabled:
        return None
    return keras.Sequential(
        [
            keras.layers.RandomRotation(factor=aug.rotation_factor, fill_mode="nearest"),
            keras.layers.RandomTranslation(
                height_factor=aug.translation_height,
                width_factor=aug.translation_width,
                fill_mode="reflect",
            ),
            keras.layers.RandomZoom(height_factor=aug.zoom_factor),
            keras.layers.RandomContrast(factor=aug.contrast_factor),
        ],
        name="augmentation",
    )


def preprocess_image_tensor(
    raw_uint8: tf.Tensor,
    image_size: tuple[int, int],
    equalize: bool = True,
    preprocessing: str = "unit_scale",
    preprocess_fn: Callable[[tf.Tensor], tf.Tensor] | None = None,
) -> tf.Tensor:
    """Decode-agnostic preprocessing from uint8 (H, W, 3) to model-ready float32.

    When `preprocessing == "unit_scale"` (paper notebook default), outputs floats in [0, 1].
    When `preprocessing == "backbone"`, resizes in [0, 255] float32 and calls the
    backbone's `preprocess_input` function.
    """
    img = raw_uint8
    if equalize:
        img = equalize_histogram(img)
    if preprocessing == "backbone":
        if preprocess_fn is None:
            raise ValueError("preprocess_fn must be provided when preprocessing='backbone'.")
        img_f = tf.cast(img, tf.float32)
        img_f = tf.image.resize(img_f, image_size)
        return tf.cast(preprocess_fn(img_f), tf.float32)

    img_f = tf.image.convert_image_dtype(img, tf.float32)
    return tf.cast(tf.image.resize(img_f, image_size), tf.float32)


def load_image_array(
    image_input: str | Path | np.ndarray | Image.Image,
    image_size: tuple[int, int],
    equalize: bool = True,
    preprocessing: str = "unit_scale",
    preprocess_fn: Callable[[tf.Tensor], tf.Tensor] | None = None,
) -> np.ndarray:
    """Load and preprocess a single image safely without double-division by 255.

    Accepts a file path, PIL Image, or NumPy array (`uint8` in [0, 255] or
    `float` in [0, 1] / [0, 255]).
    """
    if isinstance(image_input, (str, Path)):
        raw_bytes = tf.io.read_file(str(image_input))
        img = tf.io.decode_image(raw_bytes, channels=3, expand_animations=False)
        img.set_shape([None, None, 3])
    elif isinstance(image_input, Image.Image):
        arr = np.asarray(image_input.convert("RGB"), dtype=np.uint8)
        img = tf.convert_to_tensor(arr, dtype=tf.uint8)
    elif isinstance(image_input, np.ndarray):
        arr = image_input
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        elif arr.ndim != 3 or arr.shape[-1] != 3:
            raise ValueError(f"Expected image shape (H, W) or (H, W, 3), got {arr.shape}")
        if arr.dtype == np.uint8:
            img = tf.convert_to_tensor(arr, dtype=tf.uint8)
        elif np.issubdtype(arr.dtype, np.floating):
            arr_max = float(np.nanmax(arr)) if arr.size else 0.0
            arr_min = float(np.nanmin(arr)) if arr.size else 0.0
            if arr_min < 0.0 or not np.isfinite(arr_min) or not np.isfinite(arr_max):
                raise ValueError("Floating-point input images must be finite and non-negative.")
            if arr_max <= 1.0:
                uint8_arr = np.round(arr * 255.0).clip(0, 255).astype(np.uint8)
            elif arr_max <= 255.0:
                uint8_arr = np.round(arr).clip(0, 255).astype(np.uint8)
            else:
                raise ValueError(f"Floating-point image values exceed 255.0 (max={arr_max:.3f}).")
            img = tf.convert_to_tensor(uint8_arr, dtype=tf.uint8)
        else:
            raise ValueError(f"Unsupported image dtype: {arr.dtype}")
    else:
        raise TypeError(f"Unsupported image input type: {type(image_input).__name__}")

    tensor = preprocess_image_tensor(
        raw_uint8=img,
        image_size=image_size,
        equalize=equalize,
        preprocessing=preprocessing,
        preprocess_fn=preprocess_fn,
    )
    return np.asarray(tensor.numpy(), dtype=np.float32)


def build_dataset(
    samples: Sequence[SampleRecord],
    data_config: DataConfig,
    is_training: bool,
    preprocess_fn: Callable[[tf.Tensor], tf.Tensor] | None = None,
    seed: int = 42,
) -> tf.data.Dataset:
    """Build a deterministic, leak-free `tf.data.Dataset` pipeline.

    - Supports PNG, JPEG, BMP, and GIF images via `tf.io.decode_image`.
    - Uses `tf.cast(..., tf.float32)` one-hot labels (fixes original `int(tensor)` bug).
    - Applies augmentation ONLY when `is_training=True` and in [0, 1] scale before
      backbone-specific `preprocess_input`.
    - NEVER shuffles validation or test datasets so evaluation indices stay reproducible.
    """
    if not samples:
        raise ValueError("Cannot build a dataset from an empty sample list.")

    paths = [s.path for s in samples]
    label_indices = [s.label_index for s in samples]
    num_classes = len(data_config.classes)
    image_size = data_config.image_size
    equalize = data_config.equalize_histogram
    use_backbone_prep = data_config.preprocessing == "backbone"

    if use_backbone_prep and preprocess_fn is None:
        raise ValueError("preprocess_fn is required when data_config.preprocessing='backbone'.")

    ds = tf.data.Dataset.from_tensor_slices((paths, label_indices))

    def _load(path: tf.Tensor, label_idx: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        raw = tf.io.read_file(path)
        img = tf.io.decode_image(raw, channels=3, expand_animations=False)
        img.set_shape([None, None, 3])
        if equalize:
            img = equalize_histogram(img)
        img_unit = tf.image.convert_image_dtype(img, tf.float32)
        img_unit = tf.image.resize(img_unit, image_size)
        label_oh = tf.one_hot(label_idx, depth=num_classes, dtype=tf.float32)
        return img_unit, label_oh

    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)

    if is_training and data_config.cache:
        ds = ds.cache()

    if is_training:
        buffer_size = min(data_config.shuffle_buffer, len(samples))
        ds = ds.shuffle(buffer_size=buffer_size, seed=seed, reshuffle_each_iteration=True)

    ds = ds.batch(data_config.batch_size)

    if is_training:
        aug_layer = build_augmentation(data_config)
        if aug_layer is not None:
            ds = ds.map(
                lambda x, y: (tf.clip_by_value(aug_layer(x, training=True), 0.0, 1.0), y),
                num_parallel_calls=tf.data.AUTOTUNE,
            )

    if use_backbone_prep and preprocess_fn is not None:
        prep = preprocess_fn
        ds = ds.map(
            lambda x, y: (tf.cast(prep(x * 255.0), tf.float32), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    return ds.prefetch(buffer_size=tf.data.AUTOTUNE)


def dataset_to_numpy(dataset: tf.data.Dataset) -> tuple[np.ndarray, np.ndarray]:
    """Materialize a batched `(images, labels)` `tf.data.Dataset` into NumPy arrays.

    Raises a clear `ValueError` on an empty dataset (fixes original `UnboundLocalError`).
    """
    images_chunks: list[np.ndarray] = []
    labels_chunks: list[np.ndarray] = []
    for batch_x, batch_y in dataset:
        images_chunks.append(np.asarray(batch_x.numpy()))
        labels_chunks.append(np.asarray(batch_y.numpy()))

    if not images_chunks:
        raise ValueError("Cannot convert an empty tf.data.Dataset to NumPy arrays.")
    return np.concatenate(images_chunks, axis=0), np.concatenate(labels_chunks, axis=0)


def generate_synthetic_dataset(
    output_dir: str | Path,
    n_patients: int = 20,
    images_per_patient: int = 4,
    image_size: tuple[int, int] = (128, 128),
    classes: tuple[str, str] = ("FFRH", "FFRL"),
    test_fraction: float = 0.25,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate a synthetic angiography-like PNG dataset strictly for testing & demos.

    WARNING: Images are purely procedural geometric shapes (curved vessel silhouette
    with narrower vs. wider focal constriction) and contain NO real clinical data.
    Train and test splits are strictly patient-disjoint.
    """
    if n_patients < 4:
        raise ValueError(f"n_patients must be >= 4, got {n_patients}")
    if images_per_patient < 1:
        raise ValueError(f"images_per_patient must be >= 1, got {images_per_patient}")
    if not 0.0 < test_fraction < 1.0:
        raise ValueError(f"test_fraction must be in (0.0, 1.0), got {test_fraction}")

    rng = np.random.default_rng(seed)
    out_root = Path(output_dir)
    for split_name in ("Train", "Test"):
        for cls_name in classes:
            (out_root / split_name / cls_name).mkdir(parents=True, exist_ok=True)

    # Balanced patient assignment: half FFRH (index 0), half FFRL (index 1)
    n_pos = n_patients // 2
    patient_labels = [classes[0]] * (n_patients - n_pos) + [classes[1]] * n_pos
    patient_ids = [f"SYN_P{idx:03d}" for idx in range(n_patients)]

    # Patient-disjoint stratified split into Train and Test
    pos_indices = [i for i, lbl in enumerate(patient_labels) if lbl == classes[1]]
    neg_indices = [i for i, lbl in enumerate(patient_labels) if lbl == classes[0]]
    rng.shuffle(pos_indices)
    rng.shuffle(neg_indices)

    n_test_pos = max(1, round(len(pos_indices) * test_fraction))
    n_test_neg = max(1, round(len(neg_indices) * test_fraction))
    test_patient_set = set(pos_indices[:n_test_pos] + neg_indices[:n_test_neg])

    height, width = image_size
    rows: list[dict[str, str]] = []
    for p_idx in range(n_patients):
        split_name = "Test" if p_idx in test_patient_set else "Train"
        cls_name = patient_labels[p_idx]
        patient_id = patient_ids[p_idx]
        is_stenotic = cls_name == classes[1]

        for frame_idx in range(images_per_patient):
            img_arr = _render_synthetic_angiogram(
                height=height,
                width=width,
                is_stenotic=is_stenotic,
                rng=rng,
            )
            rel_path = Path(split_name) / cls_name / f"{patient_id}_frame{frame_idx:02d}.png"
            full_path = out_root / rel_path
            Image.fromarray(img_arr, mode="RGB").save(full_path)
            rows.append(
                {
                    "split": split_name,
                    "path": str(rel_path),
                    "label": cls_name,
                    "patient_id": patient_id,
                    "synthetic": "true",
                }
            )

    csv_path = out_root / "metadata.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["split", "path", "label", "patient_id", "synthetic"]
        )
        writer.writeheader()
        writer.writerows(rows)

    return {
        "output_dir": str(out_root),
        "train_dir": str(out_root / "Train"),
        "test_dir": str(out_root / "Test"),
        "metadata_csv": str(csv_path),
        "total_images": len(rows),
        "synthetic": True,
    }


def _render_synthetic_angiogram(
    height: int,
    width: int,
    is_stenotic: bool,
    rng: np.random.Generator,
) -> np.ndarray:
    """Render one synthetic grayscale X-ray-like image with a curved vessel."""
    base_bg = rng.normal(loc=182.0, scale=14.0, size=(height, width))
    # Subtle fluoroscopy illumination gradient
    yy, xx = np.mgrid[0:height, 0:width]
    gradient = 18.0 * np.sin(math.pi * yy / max(height, 1)) - 10.0 * (xx / max(width, 1) - 0.5)
    canvas = np.clip(base_bg + gradient, 40, 245).astype(np.uint8)
    pil_img = Image.fromarray(canvas, mode="L")
    draw = ImageDraw.Draw(pil_img)

    # Curved LAD-like coronary vessel path
    phase = float(rng.uniform(-0.18, 0.18))
    x_start = width * float(rng.uniform(0.15, 0.28))
    y_start = height * float(rng.uniform(0.08, 0.18))
    x_end = width * float(rng.uniform(0.68, 0.85))
    y_end = height * float(rng.uniform(0.82, 0.94))
    stenosis_t = float(rng.uniform(0.38, 0.62))

    base_vessel_width = max(3.0, min(height, width) * 0.065)
    n_steps = 60
    points = []
    for k in range(n_steps + 1):
        t = k / n_steps
        x = x_start + (x_end - x_start) * t + width * phase * math.sin(math.pi * t)
        y = y_start + (y_end - y_start) * t
        points.append((x, y, t))

    vessel_tone = int(rng.integers(32, 62))
    for k in range(n_steps):
        x0, y0, t0 = points[k]
        x1, y1, _ = points[k + 1]
        taper = 1.0 - 0.35 * t0
        if is_stenotic:
            # Focal constriction modeling intermediate-to-severe lumen narrowing
            pinch = 1.0 - 0.72 * math.exp(-((t0 - stenosis_t) ** 2) / 0.008)
        else:
            pinch = 1.0 - 0.18 * math.exp(-((t0 - stenosis_t) ** 2) / 0.025)
        w = max(1, round(base_vessel_width * taper * pinch))
        draw.line([(x0, y0), (x1, y1)], fill=vessel_tone, width=w)

    gray = np.asarray(pil_img, dtype=np.float32)
    noise = rng.normal(0.0, 6.0, size=gray.shape)
    noisy = np.clip(gray + noise, 0, 255).astype(np.uint8)
    return np.stack([noisy, noisy, noisy], axis=-1)
