"""Two-phase transfer learning, cross-validation, and multi-backbone benchmarking."""

from __future__ import annotations

import copy
import datetime as dt
import json
import logging
import platform
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

from ffr_estimation.config import ExperimentConfig
from ffr_estimation.data import (
    SampleRecord,
    build_dataset,
    compute_class_weights,
    dataset_to_numpy,
    make_cv_splits,
)
from ffr_estimation.evaluation import EvaluationReport, evaluate_predictions
from ffr_estimation.explainability import find_last_conv_layer
from ffr_estimation.models import (
    build_model,
    fine_tune_model,
    get_backbone_spec,
)
from ffr_estimation.reproducibility import (
    configure_runtime,
    get_distribution_strategy,
    set_global_seed,
)
from ffr_estimation.schedules import CosineAnnealingScheduler

logger = logging.getLogger(__name__)


@dataclass
class TrainingResult:
    """Artifacts returned from a two-phase training run."""

    model: keras.Model
    model_path: Path
    metadata_path: Path
    history: dict[str, list[float]]
    phase1_epochs_run: int
    elapsed_seconds: float


def _merge_histories(
    hist1: dict[str, list[float]],
    hist2: dict[str, list[float]],
) -> dict[str, list[float]]:
    merged: dict[str, list[float]] = {}
    all_keys = list(dict.fromkeys(list(hist1.keys()) + list(hist2.keys())))
    for key in all_keys:
        vals1 = [float(v) for v in hist1.get(key, [])]
        vals2 = [float(v) for v in hist2.get(key, [])]
        merged[key] = vals1 + vals2
    return merged


def _build_metadata(
    config: ExperimentConfig,
    last_conv_layer: str,
    phase1_epochs_run: int,
    elapsed_seconds: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "backbone": config.model.backbone,
        "classes": list(config.data.classes),
        "positive_class": config.data.positive_class,
        "image_size": list(config.data.image_size),
        "equalize_histogram": config.data.equalize_histogram,
        "preprocessing": config.data.preprocessing,
        "last_conv_layer": last_conv_layer,
        "seed": config.training.seed,
        "phase1_epochs_run": phase1_epochs_run,
        "elapsed_seconds": round(elapsed_seconds, 3),
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "tensorflow": tf.__version__,
            "keras": keras.__version__,
        },
    }
    if extra:
        meta.update(extra)
    return meta


def train_two_phase(
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    config: ExperimentConfig,
    class_weight: dict[int, float] | None = None,
    output_dir: str | Path | None = None,
    prefer_tpu: bool = False,
) -> TrainingResult:
    """Run two-phase transfer learning (frozen head warmup -> stage-aware fine-tuning).

    Fixes the original notebook's `model.fit(..., validation_split=0.2)` crash by
    requiring an explicit, leak-free `val_ds`. Saves checkpoints in modern `.keras` format.
    """
    t0 = time.perf_counter()
    set_global_seed(config.training.seed, deterministic=config.training.deterministic)
    configure_runtime(config.training.mixed_precision, xla_jit=config.training.xla_jit)
    strategy = get_distribution_strategy(prefer_tpu=prefer_tpu)

    out_dir = Path(output_dir or config.training.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "best_model.keras"
    history_path = out_dir / "history.json"
    metadata_path = out_dir / "metadata.json"

    loss = keras.losses.CategoricalCrossentropy(label_smoothing=config.model.label_smoothing)
    num_classes = len(config.data.classes)

    with strategy.scope():
        phase1_opt = keras.optimizers.Adam(learning_rate=config.training.phase1_lr)
        model = build_model(
            model_config=config.model,
            image_size=config.data.image_size,
            num_classes=num_classes,
            optimizer=phase1_opt,
            loss=loss,
            metrics=["accuracy"],
        )

    hist1_dict: dict[str, list[float]] = {}
    phase1_epochs_run = 0
    if config.training.phase1_epochs > 0:
        logger.info(
            "Starting Phase 1 (frozen %s head warmup) for up to %d epochs.",
            config.model.backbone,
            config.training.phase1_epochs,
        )
        p1_callbacks: list[keras.callbacks.Callback] = [
            CosineAnnealingScheduler(
                t_max=config.training.phase1_epochs,
                eta_max=config.training.phase1_lr,
                eta_min=config.training.phase1_min_lr,
                restarts=config.training.cosine_restarts,
            ),
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=config.training.phase1_early_stopping,
                min_delta=1e-5,
                restore_best_weights=True,
                verbose=0,
            ),
        ]
        h1 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=config.training.phase1_epochs,
            callbacks=p1_callbacks,
            class_weight=class_weight,
            shuffle=False,
            verbose=0,
        )
        hist1_dict = {k: [float(v) for v in vals] for k, vals in h1.history.items()}
        phase1_epochs_run = len(hist1_dict.get("loss", []))
        logger.info(
            "Phase 1 finished after %d epochs (last val_loss=%.4f, val_acc=%.4f).",
            phase1_epochs_run,
            hist1_dict["val_loss"][-1],
            hist1_dict["val_accuracy"][-1],
        )

    hist2_dict: dict[str, list[float]] = {}
    if config.training.phase2_epochs > 0:
        logger.info(
            "Starting Phase 2 (fine-tuning %s from stage %d) for up to %d epochs.",
            config.model.backbone,
            config.model.unfreeze_from_stage,
            config.training.phase2_epochs,
        )
        with strategy.scope():
            phase2_opt = keras.optimizers.Adam(learning_rate=config.training.phase2_lr)
            model = fine_tune_model(
                model=model,
                optimizer=phase2_opt,
                loss=loss,
                metrics=["accuracy"],
                backbone_name=config.model.backbone,
                unfreeze_from_stage=config.model.unfreeze_from_stage,
                freeze_backbone_bn=config.model.freeze_backbone_bn,
                freeze_head_bn=config.model.freeze_head_bn,
            )

        p2_callbacks: list[keras.callbacks.Callback] = [
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=config.training.reduce_lr_factor,
                patience=config.training.reduce_lr_patience,
                mode="min",
                min_delta=config.training.reduce_lr_min_delta,
                cooldown=1,
                min_lr=config.training.phase2_min_lr,
                verbose=0,
            ),
            keras.callbacks.ModelCheckpoint(
                filepath=str(model_path),
                monitor="val_accuracy",
                save_best_only=True,
                save_weights_only=False,
                mode="max",
                verbose=0,
            ),
            keras.callbacks.EarlyStopping(
                monitor="val_accuracy",
                patience=config.training.phase2_early_stopping,
                min_delta=1e-5,
                restore_best_weights=True,
                mode="max",
                verbose=0,
            ),
        ]
        h2 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=config.training.phase2_epochs,
            callbacks=p2_callbacks,
            class_weight=class_weight,
            shuffle=False,
            verbose=0,
        )
        hist2_dict = {k: [float(v) for v in vals] for k, vals in h2.history.items()}
        logger.info(
            "Phase 2 finished after %d epochs (best val_acc=%.4f).",
            len(hist2_dict.get("loss", [])),
            max(hist2_dict["val_accuracy"]),
        )
    else:
        model.save(model_path)

    # Guarantee best_model.keras exists even if val_accuracy did not improve past epoch 0
    if not model_path.is_file():
        model.save(model_path)

    merged_history = _merge_histories(hist1_dict, hist2_dict)
    elapsed = time.perf_counter() - t0
    last_conv = find_last_conv_layer(
        model,
        hint=get_backbone_spec(config.model.backbone).last_conv_hint,
    )

    config.to_yaml(out_dir / "config.yaml")
    with history_path.open("w", encoding="utf-8") as fh:
        json.dump(
            {"phase1_epochs_run": phase1_epochs_run, "history": merged_history},
            fh,
            indent=2,
        )
    metadata = _build_metadata(config, last_conv, phase1_epochs_run, elapsed)
    with metadata_path.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    return TrainingResult(
        model=model,
        model_path=model_path,
        metadata_path=metadata_path,
        history=merged_history,
        phase1_epochs_run=phase1_epochs_run,
        elapsed_seconds=elapsed,
    )


def evaluate_model_on_dataset(
    model: keras.Model,
    dataset: tf.data.Dataset,
    classes: Sequence[str],
    positive_class: str,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> tuple[EvaluationReport, np.ndarray, np.ndarray, np.ndarray]:
    """Run deterministic inference on `dataset` and return report + `(x, y_true, y_prob)`."""
    x_data, y_true = dataset_to_numpy(dataset)
    y_prob = np.asarray(model.predict(x_data, verbose=0), dtype=np.float32)
    report = evaluate_predictions(
        y_true=y_true,
        y_prob=y_prob,
        classes=classes,
        positive_class=positive_class,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    return report, x_data, y_true, y_prob


def run_cross_validation(
    samples: Sequence[SampleRecord],
    config: ExperimentConfig,
    output_dir: str | Path | None = None,
    n_bootstrap: int = 500,
) -> dict[str, Any]:
    """Run stratified (patient-grouped when metadata includes IDs) K-fold CV."""
    out_root = Path(output_dir or config.training.output_dir) / "cv"
    out_root.mkdir(parents=True, exist_ok=True)
    spec = get_backbone_spec(config.model.backbone)

    splits = make_cv_splits(samples, n_folds=config.training.n_folds, seed=config.training.seed)
    fold_rows: list[dict[str, Any]] = []

    for fold_idx, (tr_samples, va_samples) in enumerate(splits, start=1):
        fold_dir = out_root / f"fold_{fold_idx}"
        fold_cfg = copy.deepcopy(config)
        fold_cfg.training.seed = config.training.seed + fold_idx - 1

        train_ds = build_dataset(
            tr_samples,
            fold_cfg.data,
            is_training=True,
            preprocess_fn=spec.preprocess_input,
            seed=fold_cfg.training.seed,
        )
        val_ds = build_dataset(
            va_samples,
            fold_cfg.data,
            is_training=False,
            preprocess_fn=spec.preprocess_input,
            seed=fold_cfg.training.seed,
        )
        cw = (
            compute_class_weights(tr_samples, fold_cfg.data.classes)
            if fold_cfg.training.use_class_weight
            else None
        )
        result = train_two_phase(train_ds, val_ds, fold_cfg, class_weight=cw, output_dir=fold_dir)
        best_model = keras.models.load_model(result.model_path)
        report, _, _, _ = evaluate_model_on_dataset(
            best_model,
            val_ds,
            classes=fold_cfg.data.classes,
            positive_class=fold_cfg.data.positive_class,
            n_bootstrap=n_bootstrap,
            seed=fold_cfg.training.seed,
        )
        report.to_json(fold_dir / "metrics.json")
        pos_m = report.per_class[fold_cfg.data.positive_class]
        fold_rows.append(
            {
                "fold": fold_idx,
                "accuracy": report.accuracy,
                "balanced_accuracy": report.balanced_accuracy,
                "roc_auc": report.roc_auc,
                "sensitivity_pos": pos_m.sensitivity,
                "specificity_pos": pos_m.specificity,
                "precision_pos": pos_m.precision,
                "npv_pos": pos_m.npv,
                "f1_pos": pos_m.f1_score,
            }
        )
        keras.backend.clear_session()

    df = pd.DataFrame(fold_rows)
    df.to_csv(out_root / "cv_folds.csv", index=False)

    summary: dict[str, dict[str, float | None]] = {}
    for col in (
        "accuracy",
        "balanced_accuracy",
        "roc_auc",
        "sensitivity_pos",
        "specificity_pos",
        "f1_pos",
    ):
        valid = df[col].dropna()
        summary[col] = {
            "mean": float(valid.mean()) if not valid.empty else None,
            "std": float(valid.std(ddof=1)) if len(valid) > 1 else 0.0 if len(valid) == 1 else None,
        }

    payload = {
        "backbone": config.model.backbone,
        "n_folds": len(splits),
        "summary": summary,
        "folds": fold_rows,
    }
    with (out_root / "cv_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return payload


def run_benchmark(
    train_samples: Sequence[SampleRecord],
    val_samples: Sequence[SampleRecord],
    test_samples: Sequence[SampleRecord],
    config: ExperimentConfig,
    backbones: Sequence[str],
    output_dir: str | Path | None = None,
    n_bootstrap: int = 1000,
) -> pd.DataFrame:
    """Train and evaluate multiple backbones on identical splits (reproduces Table 5/6)."""
    out_root = Path(output_dir or config.training.output_dir) / "benchmark"
    out_root.mkdir(parents=True, exist_ok=True)
    cw = (
        compute_class_weights(train_samples, config.data.classes)
        if config.training.use_class_weight
        else None
    )

    rows: list[dict[str, Any]] = []
    for bb_name in backbones:
        spec = get_backbone_spec(bb_name)
        bb_cfg = copy.deepcopy(config)
        bb_cfg.model.backbone = bb_name
        bb_dir = out_root / bb_name

        train_ds = build_dataset(
            train_samples,
            bb_cfg.data,
            is_training=True,
            preprocess_fn=spec.preprocess_input,
            seed=bb_cfg.training.seed,
        )
        val_ds = build_dataset(
            val_samples,
            bb_cfg.data,
            is_training=False,
            preprocess_fn=spec.preprocess_input,
            seed=bb_cfg.training.seed,
        )
        test_ds = build_dataset(
            test_samples,
            bb_cfg.data,
            is_training=False,
            preprocess_fn=spec.preprocess_input,
            seed=bb_cfg.training.seed,
        )

        result = train_two_phase(train_ds, val_ds, bb_cfg, class_weight=cw, output_dir=bb_dir)
        best_model = keras.models.load_model(result.model_path)
        report, _, _, _ = evaluate_model_on_dataset(
            best_model,
            test_ds,
            classes=bb_cfg.data.classes,
            positive_class=bb_cfg.data.positive_class,
            n_bootstrap=n_bootstrap,
            seed=bb_cfg.training.seed,
        )
        report.to_json(bb_dir / "metrics.json")
        pos_m = report.per_class[bb_cfg.data.positive_class]
        rows.append(
            {
                "backbone": bb_name,
                "published_in_paper": spec.published_in_paper,
                "accuracy": report.accuracy,
                "roc_auc": report.roc_auc,
                "sensitivity_pos": pos_m.sensitivity,
                "specificity_pos": pos_m.specificity,
                "precision_pos": pos_m.precision,
                "npv_pos": pos_m.npv,
                "f1_pos": pos_m.f1_score,
                "elapsed_seconds": round(result.elapsed_seconds, 2),
            }
        )
        keras.backend.clear_session()

    df = pd.DataFrame(rows).sort_values(
        by=["accuracy", "roc_auc"], ascending=False, na_position="last"
    )
    df.to_csv(out_root / "benchmark_results.csv", index=False)
    return df
