"""End-to-end CLI smoke test using synthetic geometric images."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ffr_estimation.cli import main


def test_cli_demo_evaluate_predict_explain(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "demo_run"
    rc = main(
        [
            "demo",
            "--output-dir",
            str(out_dir),
            "--image-size",
            "64",
            "--batch-size",
            "4",
            "--n-patients",
            "12",
            "--images-per-patient",
            "2",
            "--epochs-p1",
            "1",
            "--epochs-p2",
            "1",
            "--backbone",
            "MobileNetV3Large",
            "--no-pretrained",
        ]
    )
    assert rc == 0
    model_path = out_dir / "best_model.keras"
    meta_path = out_dir / "metadata.json"
    metrics_path = out_dir / "metrics.json"
    assert model_path.is_file()
    assert meta_path.is_file()
    assert metrics_path.is_file()
    assert (out_dir / "plots" / "class_distribution.png").is_file()
    assert (out_dir / "plots" / "learning_curves.png").is_file()
    assert (out_dir / "plots" / "confusion_matrix.png").is_file()
    assert (out_dir / "plots" / "attention_maps.png").is_file()

    # Locate one generated test image
    test_images = sorted((out_dir / "synthetic_data" / "Test").rglob("*.png"))
    assert len(test_images) > 0
    capsys.readouterr()

    # Predict subcommand
    rc_pred = main(["predict", "--model", str(model_path), "--image", str(test_images[0])])
    assert rc_pred == 0
    pred_payload: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert pred_payload["predicted_class"] in ("FFRH", "FFRL")
    assert pytest.approx(sum(pred_payload["probabilities"].values()), abs=1e-4) == 1.0

    # Explain subcommand
    maps_dir = tmp_path / "maps"
    rc_exp = main(
        [
            "explain",
            "--model",
            str(model_path),
            "--image",
            str(test_images[0]),
            "--method",
            "GradCAM",
            "--output-dir",
            str(maps_dir),
        ]
    )
    assert rc_exp == 0
    exp_payload = json.loads(capsys.readouterr().out)
    assert Path(exp_payload["saved_to"]).is_file()

    # Evaluate subcommand
    eval_dir = tmp_path / "eval"
    rc_eval = main(
        [
            "evaluate",
            "--model",
            str(model_path),
            "--test-dir",
            str(out_dir / "synthetic_data" / "Test"),
            "--n-bootstrap",
            "50",
            "--output-dir",
            str(eval_dir),
        ]
    )
    assert rc_eval == 0
    assert (eval_dir / "metrics.json").is_file()
