"""Headless-safe visualization helpers for EDA, training curves, metrics, and XAI maps."""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.figure import Figure
from sklearn import metrics


def _finalize_figure(fig: Figure, save_path: str | Path | None, show: bool) -> Figure:
    if fig.get_layout_engine() is None:
        fig.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def _to_display_image(image: np.ndarray) -> np.ndarray:
    """Convert `[0, 1]` float, `[0, 255]` uint8, or backbone-normalized image for display."""
    arr = np.asarray(image)
    if arr.dtype == np.uint8:
        return arr
    arr_f = arr.astype(np.float32)
    arr_min = float(np.nanmin(arr_f))
    arr_max = float(np.nanmax(arr_f))
    if arr_min >= -1e-5 and arr_max <= 1.0 + 1e-5:
        return np.clip(arr_f, 0.0, 1.0)
    if arr_max > arr_min:
        return (arr_f - arr_min) / (arr_max - arr_min)
    return np.zeros_like(arr_f)


def plot_class_distribution(
    class_counts: Mapping[str, int],
    title: str = "Sample Distribution by Class",
    save_path: str | Path | None = None,
    show: bool = False,
) -> Figure:
    """Plot bar chart of sample counts per class.

    Fixes the original notebook bug where `[CLASS_COUNT['FFRH'], CLASS_COUNT['FFRH']]`
    plotted the high-FFR count twice.
    """
    names = list(class_counts.keys())
    counts = [int(class_counts[name]) for name in names]

    sns.set_theme(style="darkgrid")
    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.bar(names, counts, color=sns.color_palette("deep", n_colors=max(1, len(names))))
    for bar, count in zip(bars, counts, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{count:,}",
            ha="center",
            va="bottom",
            fontsize=11,
        )
    ax.set_title(title, fontsize=14)
    ax.set_xlabel("Class", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    return _finalize_figure(fig, save_path, show)


def plot_sample_grid(
    images: np.ndarray,
    labels: np.ndarray,
    classes: Sequence[str],
    max_items: int = 16,
    title: str = "Sample Batch",
    save_path: str | Path | None = None,
    show: bool = False,
) -> Figure:
    """Display a grid of samples dynamically sized to `min(len(images), max_items)`.

    Fixes the original notebook bug that hardcoded `range(15)` inside a 5x5 subplot grid.
    """
    n_items = min(len(images), len(labels), max_items)
    if n_items < 1:
        raise ValueError("Need at least 1 image to plot.")

    n_cols = min(4, n_items)
    n_rows = math.ceil(n_items / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.0 * n_cols, 3.0 * n_rows))
    axes_flat = np.atleast_1d(axes).ravel()

    label_indices = np.argmax(labels, axis=1) if labels.ndim == 2 else labels.astype(int)

    for idx in range(n_items):
        ax = axes_flat[idx]
        ax.imshow(_to_display_image(images[idx]))
        ax.set_title(classes[int(label_indices[idx])], fontsize=11)
        ax.axis("off")

    for idx in range(n_items, len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.suptitle(title, fontsize=14)
    return _finalize_figure(fig, save_path, show)


def plot_learning_curves(
    history: Mapping[str, Sequence[float]],
    phase_boundary: int | None = None,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Figure:
    """Plot training and validation loss/accuracy curves with optional phase boundary."""
    sns.set_theme(style="darkgrid")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    loss = history.get("loss", [])
    val_loss = history.get("val_loss", [])
    acc = history.get("accuracy", [])
    val_acc = history.get("val_accuracy", [])

    epochs_loss = range(1, len(loss) + 1)
    axes[0].plot(epochs_loss, loss, label="Training loss")
    if val_loss:
        axes[0].plot(range(1, len(val_loss) + 1), val_loss, linestyle="--", label="Validation loss")
    axes[0].set_title("Training and Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")

    epochs_acc = range(1, len(acc) + 1)
    axes[1].plot(epochs_acc, acc, label="Training accuracy")
    if val_acc:
        axes[1].plot(
            range(1, len(val_acc) + 1), val_acc, linestyle="--", label="Validation accuracy"
        )
    axes[1].set_title("Training and Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")

    for ax in axes:
        if phase_boundary is not None and phase_boundary > 0:
            ax.axvline(
                phase_boundary,
                color="gray",
                linestyle=":",
                linewidth=1.5,
                label="Fine-tuning start",
            )
        ax.legend()

    return _finalize_figure(fig, save_path, show)


def plot_confusion_matrix(
    cm: np.ndarray,
    classes: Sequence[str],
    normalize: bool = False,
    title: str | None = None,
    cmap_name: str = "Blues",
    save_path: str | Path | None = None,
    show: bool = False,
) -> Figure:
    """Plot raw or row-normalized confusion matrix with safe zero-row handling."""
    matrix = np.asarray(cm, dtype=np.float64)
    total = float(matrix.sum())
    accuracy = float(np.trace(matrix) / total) if total > 0 else 0.0
    misclass = 1.0 - accuracy

    display_matrix = matrix.copy()
    if normalize:
        row_sums = display_matrix.sum(axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            display_matrix = np.where(row_sums > 0, display_matrix / row_sums, 0.0)

    cmap = matplotlib.colormaps[cmap_name]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    im = ax.imshow(display_matrix, interpolation="nearest", cmap=cmap)
    ax.set_title(title or ("Normalized Confusion Matrix" if normalize else "Confusion Matrix"))
    fig.colorbar(im, ax=ax)

    tick_marks = np.arange(len(classes))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(classes)

    max_val = float(display_matrix.max()) if display_matrix.size else 0.0
    thresh = max_val / 1.5 if normalize else max_val / 2.0
    for i, j in itertools.product(range(display_matrix.shape[0]), range(display_matrix.shape[1])):
        val = display_matrix[i, j]
        label = f"{val:0.4f}" if normalize else f"{int(round(val)):,}"
        ax.text(
            j,
            i,
            label,
            ha="center",
            va="center",
            color="white" if val > thresh else "black",
        )

    ax.set_ylabel("True label")
    ax.set_xlabel(f"Predicted label\nAccuracy={accuracy:0.4f}; Misclass={misclass:0.4f}")
    return _finalize_figure(fig, save_path, show)


def plot_roc_curve(
    y_true_binary: np.ndarray,
    y_score: np.ndarray,
    positive_class: str = "FFRL",
    ci_bounds: tuple[float | None, float | None] | None = None,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Figure:
    """Plot ROC curve computed strictly from continuous predicted probabilities."""
    y_true_arr = np.asarray(y_true_binary, dtype=np.int64)
    y_score_arr = np.asarray(y_score, dtype=np.float64)
    if len(np.unique(y_true_arr)) < 2:
        raise ValueError("ROC curve requires both positive and negative ground-truth classes.")

    fpr, tpr, _ = metrics.roc_curve(y_true_arr, y_score_arr)
    roc_auc = float(metrics.auc(fpr, tpr))

    label = f"{positive_class} (AUC = {roc_auc:.3f}"
    if ci_bounds is not None and ci_bounds[0] is not None and ci_bounds[1] is not None:
        label += f", 95% CI [{ci_bounds[0]:.3f}, {ci_bounds[1]:.3f}]"
    label += ")"

    sns.set_theme(style="darkgrid")
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Chance (AUC = 0.500)")
    ax.plot(fpr, tpr, linewidth=2.2, label=label)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title("Receiver Operating Characteristic (ROC) Curve")
    ax.legend(loc="lower right")
    return _finalize_figure(fig, save_path, show)


def plot_prediction_grid(
    images: np.ndarray,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    classes: Sequence[str],
    max_items: int = 16,
    seed: int = 42,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Figure:
    """Plot a deterministic random subset of predictions colored by correctness."""
    total = len(y_prob)
    n_items = min(total, max_items)
    if n_items < 1:
        raise ValueError("Need at least 1 prediction to plot.")

    rng = np.random.default_rng(seed)
    chosen = rng.choice(total, size=n_items, replace=False)

    n_cols = min(4, n_items)
    n_rows = math.ceil(n_items / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 3.4 * n_rows))
    axes_flat = np.atleast_1d(axes).ravel()

    true_idx = np.argmax(y_true, axis=1) if y_true.ndim == 2 else y_true.astype(int)
    pred_idx = np.argmax(y_prob, axis=1)

    for slot, sample_idx in enumerate(chosen):
        ax = axes_flat[slot]
        p = int(pred_idx[sample_idx])
        t = int(true_idx[sample_idx])
        prob = float(y_prob[sample_idx, p])
        color = "tab:green" if p == t else "tab:red"
        ax.imshow(_to_display_image(images[sample_idx]))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel(
            f"i={sample_idx} | P={classes[p]} ({prob:.2f}) | T={classes[t]}",
            color=color,
            fontsize=9,
        )

    for slot in range(n_items, len(axes_flat)):
        axes_flat[slot].axis("off")

    fig.suptitle("Test Set Predictions", fontsize=14)
    return _finalize_figure(fig, save_path, show)


def plot_attention_comparison(
    image: np.ndarray,
    heatmaps: Mapping[str, np.ndarray],
    predicted_class: str,
    predicted_prob: float,
    target_class: str,
    colormap: str = "jet",
    alpha: float = 0.45,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Figure:
    """Display original image alongside normalized [0, 1] CAM overlays with an accurate colorbar.

    Fixes the original notebook bug where an RGB uint8 heatmap was passed with `cmap='jet'`
    and produced a misleading `[0, 255]` colorbar.
    """
    n_cols = 1 + len(heatmaps)
    fig, axes = plt.subplots(1, n_cols, figsize=(4.2 * n_cols, 4.4), layout="constrained")
    axes_flat = np.atleast_1d(axes).ravel()

    base_disp = _to_display_image(image)
    axes_flat[0].imshow(base_disp)
    axes_flat[0].set_title("Input Image")
    axes_flat[0].axis("off")

    cmap = matplotlib.colormaps[colormap]
    mappable = matplotlib.cm.ScalarMappable(
        norm=matplotlib.colors.Normalize(vmin=0.0, vmax=1.0),
        cmap=cmap,
    )

    for col_idx, (method_name, heatmap) in enumerate(heatmaps.items(), start=1):
        ax = axes_flat[col_idx]
        norm_map = np.clip(np.asarray(heatmap, dtype=np.float32), 0.0, 1.0)
        ax.imshow(base_disp)
        ax.imshow(norm_map, cmap=cmap, vmin=0.0, vmax=1.0, alpha=alpha)
        ax.set_title(method_name)
        ax.axis("off")

    fig.colorbar(mappable, ax=axes_flat[1:].tolist(), fraction=0.03, pad=0.02, label="Attention")
    fig.suptitle(
        f"Predicted: {predicted_class} ({predicted_prob:.3f}) | Target: {target_class}",
        fontsize=13,
    )
    return _finalize_figure(fig, save_path, show)
