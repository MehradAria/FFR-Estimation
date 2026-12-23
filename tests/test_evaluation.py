"""Tests for evaluation metrics, continuous-probability ROC/AUC, and edge cases."""

from __future__ import annotations

import numpy as np
import pytest

from ffr_estimation.evaluation import evaluate_predictions


def test_roc_auc_uses_continuous_probabilities_not_rounded_labels() -> None:
    """Regression test: rounding before AUC loses ranking signal completely."""
    y_true = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    # All samples strictly below 0.5 for class 1, yet strictly ranked pos > neg!
    p_pos = np.array([0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.42, 0.48])
    y_prob = np.column_stack([1.0 - p_pos, p_pos])

    report = evaluate_predictions(
        y_true=y_true,
        y_prob=y_prob,
        classes=("FFRH", "FFRL"),
        positive_class="FFRL",
        n_bootstrap=200,
        seed=42,
    )
    # Hard-label AUC would be 0.50; true probability AUC MUST be 1.0!
    assert report.roc_auc == 1.0
    assert report.auc_ci_low is not None and report.auc_ci_high is not None
    assert report.auc_ci_low <= report.roc_auc <= report.auc_ci_high
    assert report.auc_p_value is not None and report.auc_p_value < 0.01


def test_diagnostic_metrics_match_hand_computed_confusion_matrix() -> None:
    # Confusion matrix for positive class FFRL (idx=1):
    # True FFRL: 3 TP, 1 FN  -> sens=0.75
    # True FFRH: 4 TN, 2 FP  -> spec=4/6
    y_true = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1])
    y_true_oh = np.eye(2)[y_true]
    p_pos = np.array([0.1, 0.2, 0.3, 0.4, 0.7, 0.8, 0.3, 0.6, 0.8, 0.9])
    y_prob = np.column_stack([1.0 - p_pos, p_pos])

    report = evaluate_predictions(
        y_true_oh, y_prob, classes=("FFRH", "FFRL"), positive_class="FFRL"
    )
    assert report.total_count == 10
    assert report.correct_count == 7
    assert pytest.approx(report.accuracy) == 0.7
    assert report.confusion_matrix == [[4, 2], [1, 3]]

    ffrl = report.per_class["FFRL"]
    assert pytest.approx(ffrl.sensitivity) == 3 / 4
    assert pytest.approx(ffrl.specificity) == 4 / 6
    assert pytest.approx(ffrl.precision) == 3 / 5
    assert pytest.approx(ffrl.npv) == 4 / 5
    assert pytest.approx(ffrl.f1_score) == 2 * (0.6 * 0.75) / (0.6 + 0.75)

    md = report.to_markdown()
    assert "ROC AUC (FFRL)" in md
    assert "FFRH" in md and "FFRL" in md


def test_single_class_edge_case_returns_none_auc() -> None:
    y_true = np.zeros(5, dtype=int)
    y_prob = np.tile([0.8, 0.2], (5, 1))
    with pytest.warns(UserWarning, match="Only one class"):
        report = evaluate_predictions(y_true, y_prob)
    assert report.roc_auc is None
    assert report.auc_ci_low is None
    assert report.auc_p_value is None


def test_tied_constant_scores_return_none_p_value() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.tile([0.5, 0.5], (4, 1))
    report = evaluate_predictions(y_true, y_prob, n_bootstrap=50)
    assert report.roc_auc == 0.5
    assert report.auc_p_value is None
    assert "nan" not in report.to_markdown().lower()


def test_invalid_probabilities_raise() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        evaluate_predictions(np.array([0, 1]), np.array([[np.nan, 0.5], [0.2, 0.8]]))
    with pytest.raises(ValueError, match="lie in \\[0, 1\\]"):
        evaluate_predictions(np.array([0, 1]), np.array([[1.5, -0.5], [0.2, 0.8]]))
