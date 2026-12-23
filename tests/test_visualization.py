"""Headless Agg smoke tests for all visualization helpers."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ffr_estimation.visualization import (
    plot_attention_comparison,
    plot_class_distribution,
    plot_confusion_matrix,
    plot_learning_curves,
    plot_prediction_grid,
    plot_roc_curve,
    plot_sample_grid,
)


def test_all_plots_render_small_batches_without_leaking_figures(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    imgs = rng.uniform(0.0, 1.0, size=(3, 32, 32, 3)).astype(np.float32)  # N=3 < 15 regression!
    y_true = np.array([[1, 0], [0, 1], [1, 0]], dtype=np.float32)
    y_prob = np.array([[0.8, 0.2], [0.3, 0.7], [0.6, 0.4]], dtype=np.float32)
    classes = ("FFRH", "FFRL")

    paths = [
        tmp_path / "dist.png",
        tmp_path / "grid.png",
        tmp_path / "curves.png",
        tmp_path / "cm_raw.png",
        tmp_path / "cm_norm.png",
        tmp_path / "roc.png",
        tmp_path / "preds.png",
        tmp_path / "cam.png",
    ]

    plot_class_distribution({"FFRH": 12, "FFRL": 7}, save_path=paths[0])
    plot_sample_grid(imgs, y_true, classes, max_items=16, save_path=paths[1])
    plot_learning_curves(
        {
            "loss": [1.0, 0.8],
            "val_loss": [1.1, 0.9],
            "accuracy": [0.5, 0.7],
            "val_accuracy": [0.5, 0.6],
        },
        phase_boundary=1,
        save_path=paths[2],
    )
    # Include a zero row to test safe division during normalization
    plot_confusion_matrix(np.array([[2, 1], [0, 0]]), classes, normalize=False, save_path=paths[3])
    plot_confusion_matrix(np.array([[2, 1], [0, 0]]), classes, normalize=True, save_path=paths[4])
    plot_roc_curve(np.array([0, 1, 0]), y_prob[:, 1], ci_bounds=(0.4, 1.0), save_path=paths[5])
    plot_prediction_grid(imgs, y_true, y_prob, classes, max_items=16, save_path=paths[6])
    plot_attention_comparison(
        imgs[0],
        {"GradCAM": np.linspace(0, 1, 32 * 32).reshape(32, 32), "GradCAM++": np.zeros((32, 32))},
        predicted_class="FFRH",
        predicted_prob=0.8,
        target_class="FFRH",
        save_path=paths[7],
    )

    for p in paths:
        assert p.is_file() and p.stat().st_size > 1000
    assert len(plt.get_fignums()) == 0
