"""Command-line interface for FFR-Estimation."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ffr_estimation.config import (
    PUBLISHED_BACKBONES,
    SUPPORTED_BACKBONES,
    ExperimentConfig,
)
from ffr_estimation.data import (
    build_dataset,
    compute_class_weights,
    count_classes,
    discover_samples,
    generate_synthetic_dataset,
    split_train_val,
)
from ffr_estimation.explainability import SUPPORTED_CAM_METHODS, generate_attention_map
from ffr_estimation.models import FFRClassifier, get_backbone_spec
from ffr_estimation.training import (
    evaluate_model_on_dataset,
    run_benchmark,
    run_cross_validation,
    train_two_phase,
)
from ffr_estimation.visualization import (
    plot_attention_comparison,
    plot_class_distribution,
    plot_confusion_matrix,
    plot_learning_curves,
    plot_prediction_grid,
    plot_roc_curve,
)

logger = logging.getLogger("ffr_estimation")


def _configure_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )


def _load_and_override_config(args: argparse.Namespace) -> ExperimentConfig:
    cfg = (
        ExperimentConfig.from_yaml(args.config)
        if getattr(args, "config", None)
        else ExperimentConfig()
    )
    if getattr(args, "train_dir", None):
        cfg.data.train_dir = args.train_dir
    if getattr(args, "test_dir", None):
        cfg.data.test_dir = args.test_dir
    if getattr(args, "metadata_csv", None):
        cfg.data.metadata_csv = args.metadata_csv
    if getattr(args, "output_dir", None):
        cfg.training.output_dir = args.output_dir
    if getattr(args, "backbone", None):
        cfg.model.backbone = args.backbone
    if getattr(args, "image_size", None):
        sz = int(args.image_size)
        cfg.data.image_size = (sz, sz)
    if getattr(args, "batch_size", None):
        cfg.data.batch_size = int(args.batch_size)
    if getattr(args, "epochs_p1", None) is not None:
        cfg.training.phase1_epochs = int(args.epochs_p1)
    if getattr(args, "epochs_p2", None) is not None:
        cfg.training.phase2_epochs = int(args.epochs_p2)
    if getattr(args, "no_pretrained", False):
        cfg.model.weights = None
    if getattr(args, "preprocessing", None):
        cfg.data.preprocessing = args.preprocessing
    if getattr(args, "seed", None) is not None:
        cfg.training.seed = int(args.seed)
    return cfg


def _save_evaluation_artifacts(
    out_dir: Path,
    model_path: Path,
    cfg: ExperimentConfig,
    x_test: np.ndarray,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cm: np.ndarray,
    ci_bounds: tuple[float | None, float | None],
    run_xai: bool = True,
) -> None:
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(
        cm, cfg.data.classes, normalize=False, save_path=plots_dir / "confusion_matrix.png"
    )
    plot_confusion_matrix(
        cm, cfg.data.classes, normalize=True, save_path=plots_dir / "confusion_matrix_norm.png"
    )
    pos_idx = cfg.data.classes.index(cfg.data.positive_class)
    y_true_idx = np.argmax(y_true, axis=1) if y_true.ndim == 2 else y_true.astype(int)
    y_true_bin = (y_true_idx == pos_idx).astype(int)
    if len(np.unique(y_true_bin)) == 2:
        plot_roc_curve(
            y_true_bin,
            y_prob[:, pos_idx],
            positive_class=cfg.data.positive_class,
            ci_bounds=ci_bounds,
            save_path=plots_dir / "roc_curve.png",
        )
    plot_prediction_grid(
        x_test,
        y_true,
        y_prob,
        classes=cfg.data.classes,
        seed=cfg.training.seed,
        save_path=plots_dir / "predictions_grid.png",
    )

    if run_xai and len(x_test) > 0:
        classifier = FFRClassifier.from_saved(model_path, metadata_path=out_dir / "metadata.json")
        sample_img = x_test[0]
        heatmaps: dict[str, np.ndarray] = {}
        last_res = None
        for method in SUPPORTED_CAM_METHODS:
            res = generate_attention_map(
                classifier.model,
                sample_img,
                method=method,
                max_channels=16,
            )
            heatmaps[method] = res.heatmap
            last_res = res
        if last_res is not None:
            plot_attention_comparison(
                sample_img,
                heatmaps,
                predicted_class=cfg.data.classes[last_res.predicted_class],
                predicted_prob=last_res.predicted_prob,
                target_class=cfg.data.classes[last_res.target_class],
                save_path=plots_dir / "attention_maps.png",
            )


def cmd_demo(args: argparse.Namespace) -> int:
    """Run an end-to-end smoke test on synthetic angiography-like images."""
    out_dir = Path(args.output_dir)
    data_dir = out_dir / "synthetic_data"
    logger.warning(
        "SYNTHETIC DEMO MODE: generating procedural geometric images solely for pipeline "
        "verification. These are NOT real clinical coronary angiography images."
    )
    info = generate_synthetic_dataset(
        output_dir=data_dir,
        n_patients=args.n_patients,
        images_per_patient=args.images_per_patient,
        image_size=(args.image_size, args.image_size),
        seed=args.seed,
    )

    cfg = _load_and_override_config(args)
    cfg.data.train_dir = info["train_dir"]
    cfg.data.test_dir = info["test_dir"]
    cfg.data.metadata_csv = info["metadata_csv"]
    cfg.data.cache = False
    cfg.training.output_dir = str(out_dir)

    spec = get_backbone_spec(cfg.model.backbone)
    full_train = discover_samples(
        cfg.data.train_dir, cfg.data.classes, cfg.data.metadata_csv, cfg.data.group_column
    )
    test_samples = discover_samples(
        cfg.data.test_dir, cfg.data.classes, cfg.data.metadata_csv, cfg.data.group_column
    )
    tr_samples, va_samples = split_train_val(full_train, cfg.data.val_split, cfg.training.seed)

    counts = count_classes(full_train, cfg.data.classes)
    plot_class_distribution(
        counts,
        title="Synthetic Training Class Distribution (DEMO)",
        save_path=out_dir / "plots" / "class_distribution.png",
    )

    train_ds = build_dataset(
        tr_samples,
        cfg.data,
        is_training=True,
        preprocess_fn=spec.preprocess_input,
        seed=cfg.training.seed,
    )
    val_ds = build_dataset(
        va_samples,
        cfg.data,
        is_training=False,
        preprocess_fn=spec.preprocess_input,
        seed=cfg.training.seed,
    )
    test_ds = build_dataset(
        test_samples,
        cfg.data,
        is_training=False,
        preprocess_fn=spec.preprocess_input,
        seed=cfg.training.seed,
    )

    cw = (
        compute_class_weights(tr_samples, cfg.data.classes)
        if cfg.training.use_class_weight
        else None
    )
    result = train_two_phase(train_ds, val_ds, cfg, class_weight=cw, output_dir=out_dir)
    plot_learning_curves(
        result.history,
        phase_boundary=result.phase1_epochs_run,
        save_path=out_dir / "plots" / "learning_curves.png",
    )

    report, x_test, y_true, y_prob = evaluate_model_on_dataset(
        result.model,
        test_ds,
        classes=cfg.data.classes,
        positive_class=cfg.data.positive_class,
        n_bootstrap=200,
        seed=cfg.training.seed,
    )
    report.to_json(out_dir / "metrics.json")
    (out_dir / "metrics_summary.md").write_text(report.to_markdown(), encoding="utf-8")

    _save_evaluation_artifacts(
        out_dir=out_dir,
        model_path=result.model_path,
        cfg=cfg,
        x_test=x_test,
        y_true=y_true,
        y_prob=y_prob,
        cm=np.array(report.confusion_matrix),
        ci_bounds=(report.auc_ci_low, report.auc_ci_high),
        run_xai=True,
    )

    logger.info("Synthetic demo complete. Artifacts written to: %s", out_dir)
    print(report.to_markdown())
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    cfg = _load_and_override_config(args)
    out_dir = Path(cfg.training.output_dir)
    spec = get_backbone_spec(cfg.model.backbone)

    full_train = discover_samples(
        cfg.data.train_dir, cfg.data.classes, cfg.data.metadata_csv, cfg.data.group_column
    )
    tr_samples, va_samples = split_train_val(full_train, cfg.data.val_split, cfg.training.seed)
    counts = count_classes(full_train, cfg.data.classes)
    plot_class_distribution(counts, save_path=out_dir / "plots" / "class_distribution.png")

    train_ds = build_dataset(
        tr_samples,
        cfg.data,
        is_training=True,
        preprocess_fn=spec.preprocess_input,
        seed=cfg.training.seed,
    )
    val_ds = build_dataset(
        va_samples,
        cfg.data,
        is_training=False,
        preprocess_fn=spec.preprocess_input,
        seed=cfg.training.seed,
    )
    cw = (
        compute_class_weights(tr_samples, cfg.data.classes)
        if cfg.training.use_class_weight
        else None
    )
    result = train_two_phase(train_ds, val_ds, cfg, class_weight=cw, output_dir=out_dir)
    plot_learning_curves(
        result.history,
        phase_boundary=result.phase1_epochs_run,
        save_path=out_dir / "plots" / "learning_curves.png",
    )

    if cfg.data.test_dir:
        test_samples = discover_samples(
            cfg.data.test_dir, cfg.data.classes, cfg.data.metadata_csv, cfg.data.group_column
        )
        test_ds = build_dataset(
            test_samples,
            cfg.data,
            is_training=False,
            preprocess_fn=spec.preprocess_input,
            seed=cfg.training.seed,
        )
        report, x_test, y_true, y_prob = evaluate_model_on_dataset(
            result.model,
            test_ds,
            classes=cfg.data.classes,
            positive_class=cfg.data.positive_class,
            seed=cfg.training.seed,
        )
        report.to_json(out_dir / "metrics.json")
        (out_dir / "metrics_summary.md").write_text(report.to_markdown(), encoding="utf-8")
        _save_evaluation_artifacts(
            out_dir=out_dir,
            model_path=result.model_path,
            cfg=cfg,
            x_test=x_test,
            y_true=y_true,
            y_prob=y_prob,
            cm=np.array(report.confusion_matrix),
            ci_bounds=(report.auc_ci_low, report.auc_ci_high),
            run_xai=True,
        )
        print(report.to_markdown())
    return 0


def cmd_cv(args: argparse.Namespace) -> int:
    cfg = _load_and_override_config(args)
    if args.folds:
        cfg.training.n_folds = int(args.folds)
    samples = discover_samples(
        cfg.data.train_dir, cfg.data.classes, cfg.data.metadata_csv, cfg.data.group_column
    )
    summary = run_cross_validation(samples, cfg, output_dir=cfg.training.output_dir)
    print(json.dumps(summary, indent=2))
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    cfg = _load_and_override_config(args)
    if not cfg.data.test_dir:
        raise ValueError("--test-dir is required for benchmarking.")
    backbones = list(args.backbones) if args.backbones else list(PUBLISHED_BACKBONES)
    full_train = discover_samples(
        cfg.data.train_dir, cfg.data.classes, cfg.data.metadata_csv, cfg.data.group_column
    )
    test_samples = discover_samples(
        cfg.data.test_dir, cfg.data.classes, cfg.data.metadata_csv, cfg.data.group_column
    )
    tr_samples, va_samples = split_train_val(full_train, cfg.data.val_split, cfg.training.seed)
    df = run_benchmark(
        tr_samples,
        va_samples,
        test_samples,
        cfg,
        backbones=backbones,
        output_dir=cfg.training.output_dir,
    )
    print(df.to_string(index=False))
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    classifier = FFRClassifier.from_saved(args.model, metadata_path=args.metadata)
    cfg = ExperimentConfig()
    cfg.data.classes = classifier.classes
    cfg.data.positive_class = classifier.positive_class
    cfg.data.image_size = classifier.image_size
    cfg.data.equalize_histogram = classifier.equalize_histogram
    cfg.data.preprocessing = classifier.preprocessing
    cfg.data.batch_size = int(args.batch_size)

    test_samples = discover_samples(
        args.test_dir, cfg.data.classes, args.metadata_csv, cfg.data.group_column
    )
    preprocess_fn = (
        get_backbone_spec(classifier.backbone_name).preprocess_input
        if classifier.preprocessing == "backbone" and classifier.backbone_name
        else None
    )
    test_ds = build_dataset(test_samples, cfg.data, is_training=False, preprocess_fn=preprocess_fn)
    report, x_test, y_true, y_prob = evaluate_model_on_dataset(
        classifier.model,
        test_ds,
        classes=cfg.data.classes,
        positive_class=cfg.data.positive_class,
        n_bootstrap=args.n_bootstrap,
    )
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report.to_json(out_dir / "metrics.json")
    (out_dir / "metrics_summary.md").write_text(report.to_markdown(), encoding="utf-8")
    _save_evaluation_artifacts(
        out_dir=out_dir,
        model_path=Path(args.model),
        cfg=cfg,
        x_test=x_test,
        y_true=y_true,
        y_prob=y_prob,
        cm=np.array(report.confusion_matrix),
        ci_bounds=(report.auc_ci_low, report.auc_ci_high),
        run_xai=False,
    )
    print(report.to_markdown())
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    classifier = FFRClassifier.from_saved(args.model, metadata_path=args.metadata)
    results = classifier.predict([args.image])
    res = results[0]
    payload = {
        "image": str(args.image),
        "predicted_class": res.class_name,
        "class_index": res.class_index,
        "is_ischemic": res.is_ischemic,
        "probabilities": res.probabilities,
    }
    print(json.dumps(payload, indent=2))
    return 0


def cmd_explain(args: argparse.Namespace) -> int:
    classifier = FFRClassifier.from_saved(args.model, metadata_path=args.metadata)
    img = classifier.preprocess(args.image)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    methods = list(SUPPORTED_CAM_METHODS) if args.method.lower() == "all" else [args.method]
    heatmaps: dict[str, np.ndarray] = {}
    last_res = None
    for method in methods:
        res = generate_attention_map(
            classifier.model,
            img,
            method=method,
            target_class=args.target_class,
            last_conv_layer=args.layer,
            max_channels=args.max_channels,
        )
        heatmaps[res.method] = res.heatmap
        last_res = res

    if last_res is not None:
        out_path = out_dir / f"{Path(args.image).stem}_attention.png"
        plot_attention_comparison(
            img,
            heatmaps,
            predicted_class=classifier.classes[last_res.predicted_class],
            predicted_prob=last_res.predicted_prob,
            target_class=classifier.classes[last_res.target_class],
            save_path=out_path,
        )
        print(
            json.dumps(
                {
                    "saved_to": str(out_path),
                    "methods": list(heatmaps.keys()),
                    "predicted_class": classifier.classes[last_res.predicted_class],
                    "predicted_prob": round(last_res.predicted_prob, 6),
                    "target_class": classifier.classes[last_res.target_class],
                    "last_conv_layer": last_res.last_conv_layer,
                },
                indent=2,
            )
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ffr-estimation",
        description="Non-invasive FFR estimation from coronary angiography images (Sci Rep 2024).",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def _add_common_train_args(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
        sp.add_argument("--backbone", type=str, choices=SUPPORTED_BACKBONES, default=None)
        sp.add_argument("--image-size", type=int, default=None)
        sp.add_argument("--batch-size", type=int, default=None)
        sp.add_argument("--epochs-p1", type=int, default=None)
        sp.add_argument("--epochs-p2", type=int, default=None)
        sp.add_argument("--preprocessing", choices=("unit_scale", "backbone"), default=None)
        sp.add_argument("--no-pretrained", action="store_true", help="Initialize weights=None.")
        sp.add_argument("--seed", type=int, default=42)
        sp.add_argument("--output-dir", type=str, default="outputs")

    p_demo = subparsers.add_parser("demo", help="Run end-to-end synthetic smoke test.")
    _add_common_train_args(p_demo)
    p_demo.add_argument("--n-patients", type=int, default=16)
    p_demo.add_argument("--images-per-patient", type=int, default=3)
    p_demo.set_defaults(func=cmd_demo, image_size=128, batch_size=8, epochs_p1=1, epochs_p2=1)

    p_train = subparsers.add_parser("train", help="Train a two-phase FFR classifier.")
    _add_common_train_args(p_train)
    p_train.add_argument("--train-dir", type=str, default=None)
    p_train.add_argument("--test-dir", type=str, default=None)
    p_train.add_argument("--metadata-csv", type=str, default=None)
    p_train.set_defaults(func=cmd_train)

    p_cv = subparsers.add_parser("cv", help="Run K-fold cross-validation.")
    _add_common_train_args(p_cv)
    p_cv.add_argument("--train-dir", type=str, default=None)
    p_cv.add_argument("--metadata-csv", type=str, default=None)
    p_cv.add_argument("--folds", type=int, default=None)
    p_cv.set_defaults(func=cmd_cv)

    p_bench = subparsers.add_parser("benchmark", help="Benchmark multiple CNN backbones.")
    _add_common_train_args(p_bench)
    p_bench.add_argument("--train-dir", type=str, default=None)
    p_bench.add_argument("--test-dir", type=str, default=None)
    p_bench.add_argument("--metadata-csv", type=str, default=None)
    p_bench.add_argument("--backbones", nargs="+", choices=SUPPORTED_BACKBONES, default=None)
    p_bench.set_defaults(func=cmd_benchmark)

    p_eval = subparsers.add_parser("evaluate", help="Evaluate a saved .keras model.")
    p_eval.add_argument("--model", type=str, required=True)
    p_eval.add_argument("--metadata", type=str, default=None)
    p_eval.add_argument("--test-dir", type=str, required=True)
    p_eval.add_argument("--metadata-csv", type=str, default=None)
    p_eval.add_argument("--batch-size", type=int, default=32)
    p_eval.add_argument("--n-bootstrap", type=int, default=1000)
    p_eval.add_argument("--output-dir", type=str, default="outputs/eval")
    p_eval.set_defaults(func=cmd_evaluate)

    p_pred = subparsers.add_parser("predict", help="Classify a single angiography image.")
    p_pred.add_argument("--model", type=str, required=True)
    p_pred.add_argument("--metadata", type=str, default=None)
    p_pred.add_argument("--image", type=str, required=True)
    p_pred.set_defaults(func=cmd_predict)

    p_exp = subparsers.add_parser("explain", help="Generate Grad-CAM/Grad-CAM++/Score-CAM maps.")
    p_exp.add_argument("--model", type=str, required=True)
    p_exp.add_argument("--metadata", type=str, default=None)
    p_exp.add_argument("--image", type=str, required=True)
    p_exp.add_argument("--method", type=str, default="all")
    p_exp.add_argument("--target-class", type=int, default=None)
    p_exp.add_argument("--layer", type=str, default=None)
    p_exp.add_argument("--max-channels", type=int, default=32)
    p_exp.add_argument("--output-dir", type=str, default="outputs/maps")
    p_exp.set_defaults(func=cmd_explain)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(verbose=args.verbose)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
