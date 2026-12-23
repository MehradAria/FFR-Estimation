"""Evaluation metrics with continuous-probability ROC/AUC, 95% bootstrap CI, and reporting."""

from __future__ import annotations

import json
import math
import warnings
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats
from sklearn import metrics


@dataclass
class PerClassMetrics:
    """One-vs-rest diagnostic metrics for a single class."""

    class_name: str
    sensitivity: float
    specificity: float
    precision: float
    npv: float
    f1_score: float
    support: int


@dataclass
class EvaluationReport:
    """Comprehensive diagnostic classification evaluation report."""

    classes: list[str]
    positive_class: str
    accuracy: float
    balanced_accuracy: float
    correct_count: int
    total_count: int
    roc_auc: float | None
    auc_ci_low: float | None
    auc_ci_high: float | None
    auc_p_value: float | None
    confusion_matrix: list[list[int]]
    normalized_confusion_matrix: list[list[float]]
    per_class: dict[str, PerClassMetrics]
    weighted_avg: dict[str, float]
    macro_avg: dict[str, float]
    classification_report_text: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize evaluation report to a JSON-compatible dictionary."""
        payload = asdict(self)
        return payload

    def to_json(self, path: str | Path) -> Path:
        """Write JSON metrics report to disk."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)
        return out_path

    def to_markdown(self) -> str:
        """Format a clean Markdown summary table matching the paper's Table 4 style."""
        lines = [
            "### Evaluation Metrics",
            "",
            f"- **Accuracy:** {self.accuracy:.4f} ({self.correct_count}/{self.total_count})",
            f"- **Balanced Accuracy:** {self.balanced_accuracy:.4f}",
        ]
        if self.roc_auc is not None:
            ci_str = ""
            if self.auc_ci_low is not None and self.auc_ci_high is not None:
                ci_str = f" (95% CI: [{self.auc_ci_low:.3f}, {self.auc_ci_high:.3f}])"
            p_str = ""
            if self.auc_p_value is not None:
                p_str = f", p = {self.auc_p_value:.4g}"
            lines.append(
                f"- **ROC AUC ({self.positive_class}):** {self.roc_auc:.4f}{ci_str}{p_str}"
            )
        else:
            lines.append(f"- **ROC AUC ({self.positive_class}):** undefined (single class present)")

        lines.extend(
            [
                "",
                "| Class | Sensitivity (Recall) | Specificity | Precision (PPV) | NPV | F1-Score | Support |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for cls_name in self.classes:
            m = self.per_class[cls_name]
            lines.append(
                f"| {cls_name} | {m.sensitivity:.4f} | {m.specificity:.4f} | "
                f"{m.precision:.4f} | {m.npv:.4f} | {m.f1_score:.4f} | {m.support} |"
            )
        w = self.weighted_avg
        lines.append(
            f"| **Weighted avg** | {w['sensitivity']:.4f} | {w['specificity']:.4f} | "
            f"{w['precision']:.4f} | {w['npv']:.4f} | {w['f1_score']:.4f} | {self.total_count} |"
        )
        return "\n".join(lines) + "\n"


def _safe_div(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator > 0 else 0.0


def bootstrap_auc_ci(
    y_true_binary: np.ndarray,
    y_score: np.ndarray,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float | None, float | None]:
    """Compute a stratified bootstrap confidence interval for binary ROC AUC."""
    pos_idx = np.where(y_true_binary == 1)[0]
    neg_idx = np.where(y_true_binary == 0)[0]
    if pos_idx.size == 0 or neg_idx.size == 0 or n_bootstrap < 1:
        return None, None

    rng = np.random.default_rng(seed)
    boot_aucs = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        sample_pos = rng.choice(pos_idx, size=pos_idx.size, replace=True)
        sample_neg = rng.choice(neg_idx, size=neg_idx.size, replace=True)
        sample_idx = np.concatenate([sample_pos, sample_neg])
        boot_aucs[b] = metrics.roc_auc_score(y_true_binary[sample_idx], y_score[sample_idx])

    alpha = 1.0 - confidence
    low = float(np.quantile(boot_aucs, alpha / 2.0))
    high = float(np.quantile(boot_aucs, 1.0 - alpha / 2.0))
    return low, high


def auc_p_value_vs_chance(
    y_true_binary: np.ndarray,
    y_score: np.ndarray,
) -> float | None:
    """Compute two-sided Mann-Whitney U p-value testing H0: AUC = 0.5."""
    pos_scores = y_score[y_true_binary == 1]
    neg_scores = y_score[y_true_binary == 0]
    if pos_scores.size == 0 or neg_scores.size == 0:
        return None
    if np.all(y_score == y_score[0]):
        return None
    res = stats.mannwhitneyu(pos_scores, neg_scores, alternative="two-sided")
    pval = float(res.pvalue)
    return pval if math.isfinite(pval) else None


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    classes: Sequence[str] = ("FFRH", "FFRL"),
    positive_class: str = "FFRL",
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> EvaluationReport:
    """Evaluate predicted class probabilities without hard-rounding before ROC/AUC.

    Fixes the original notebook bugs where `preds = np.round(preds, 0)` overwrote
    continuous probabilities prior to `roc_auc_score` and `plot_roc_curve`, and adds
    Sensitivity, Specificity, PPV, NPV, balanced accuracy, AUC 95% CI, and p-value.

    Args:
        y_true: Either 1D integer class indices `(N,)` or 2D one-hot array `(N, C)`.
        y_prob: Continuous predicted probability matrix `(N, C)` in `[0, 1]`.
        classes: Ordered sequence of class names.
        positive_class: Clinical positive class used for binary ROC/AUC (default: `FFRL`).
        n_bootstrap: Number of stratified bootstrap resamples for AUC 95% CI.
        seed: Random seed for bootstrap reproducibility.
    """
    classes_list = list(classes)
    num_classes = len(classes_list)
    if positive_class not in classes_list:
        raise ValueError(f"positive_class '{positive_class}' not in classes {classes_list}")

    probs = np.asarray(y_prob, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] != num_classes:
        raise ValueError(f"Expected y_prob shape (N, {num_classes}), got {probs.shape}")
    if not np.all(np.isfinite(probs)):
        raise ValueError("y_prob contains non-finite values (NaN or inf).")
    if probs.min() < -1e-6 or probs.max() > 1.0 + 1e-6:
        raise ValueError(
            f"y_prob must lie in [0, 1], got range [{probs.min():.4f}, {probs.max():.4f}]."
        )
    probs = np.clip(probs, 0.0, 1.0)

    true_arr = np.asarray(y_true)
    if true_arr.ndim == 2:
        if true_arr.shape != probs.shape:
            raise ValueError(f"y_true shape {true_arr.shape} != y_prob shape {probs.shape}")
        y_true_idx = np.argmax(true_arr, axis=1)
    elif true_arr.ndim == 1:
        if true_arr.shape[0] != probs.shape[0]:
            raise ValueError(f"y_true length {true_arr.shape[0]} != y_prob rows {probs.shape[0]}")
        y_true_idx = true_arr.astype(np.int64)
    else:
        raise ValueError(f"y_true must be 1D indices or 2D one-hot, got ndim={true_arr.ndim}")

    if y_true_idx.size == 0:
        raise ValueError("Cannot evaluate empty arrays.")

    y_pred_idx = np.argmax(probs, axis=1)
    labels_all = list(range(num_classes))

    cm = metrics.confusion_matrix(y_true_idx, y_pred_idx, labels=labels_all)
    row_sums = cm.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        cm_norm = np.where(row_sums > 0, cm.astype(np.float64) / row_sums, 0.0)

    total = int(cm.sum())
    correct = int(np.trace(cm))
    accuracy = _safe_div(correct, total)

    per_class: dict[str, PerClassMetrics] = {}
    for idx, cls_name in enumerate(classes_list):
        tp = float(cm[idx, idx])
        fn = float(cm[idx, :].sum() - tp)
        fp = float(cm[:, idx].sum() - tp)
        tn = float(total - tp - fn - fp)

        sens = _safe_div(tp, tp + fn)
        spec = _safe_div(tn, tn + fp)
        prec = _safe_div(tp, tp + fp)
        npv = _safe_div(tn, tn + fn)
        f1 = _safe_div(2.0 * prec * sens, prec + sens)
        per_class[cls_name] = PerClassMetrics(
            class_name=cls_name,
            sensitivity=sens,
            specificity=spec,
            precision=prec,
            npv=npv,
            f1_score=f1,
            support=int(tp + fn),
        )

    metric_keys = ("sensitivity", "specificity", "precision", "npv", "f1_score")
    macro_avg = {
        k: float(np.mean([getattr(per_class[c], k) for c in classes_list])) for k in metric_keys
    }
    weighted_avg = {
        k: _safe_div(
            sum(getattr(per_class[c], k) * per_class[c].support for c in classes_list),
            total,
        )
        for k in metric_keys
    }
    present_recalls = [per_class[c].sensitivity for c in classes_list if per_class[c].support > 0]
    balanced_accuracy = float(np.mean(present_recalls)) if present_recalls else 0.0

    pos_idx = classes_list.index(positive_class)
    roc_auc: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    p_value: float | None = None

    if num_classes == 2:
        y_true_bin = (y_true_idx == pos_idx).astype(np.int64)
        y_score = probs[:, pos_idx]
        if len(np.unique(y_true_bin)) < 2:
            warnings.warn(
                "Only one class is present in y_true; ROC AUC is undefined.",
                UserWarning,
                stacklevel=2,
            )
        else:
            roc_auc = float(metrics.roc_auc_score(y_true_bin, y_score))
            if not math.isfinite(roc_auc):
                roc_auc = None
            else:
                ci_low, ci_high = bootstrap_auc_ci(
                    y_true_bin, y_score, n_bootstrap=n_bootstrap, seed=seed
                )
                p_value = auc_p_value_vs_chance(y_true_bin, y_score)
    else:
        if len(np.unique(y_true_idx)) == num_classes:
            roc_auc = float(
                metrics.roc_auc_score(y_true_idx, probs, multi_class="ovr", average="macro")
            )

    report_text = metrics.classification_report(
        y_true_idx,
        y_pred_idx,
        labels=labels_all,
        target_names=classes_list,
        zero_division=0,
    )

    return EvaluationReport(
        classes=classes_list,
        positive_class=positive_class,
        accuracy=accuracy,
        balanced_accuracy=balanced_accuracy,
        correct_count=correct,
        total_count=total,
        roc_auc=roc_auc,
        auc_ci_low=ci_low,
        auc_ci_high=ci_high,
        auc_p_value=p_value,
        confusion_matrix=cm.tolist(),
        normalized_confusion_matrix=cm_norm.tolist(),
        per_class=per_class,
        weighted_avg=weighted_avg,
        macro_avg=macro_avg,
        classification_report_text=str(report_text),
    )
