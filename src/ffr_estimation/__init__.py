"""Non-invasive Fractional Flow Reserve (FFR) estimation from coronary angiography."""

from ffr_estimation.config import (
    PUBLISHED_BACKBONES,
    SUPPORTED_BACKBONES,
    AugmentationConfig,
    DataConfig,
    ExperimentConfig,
    ModelConfig,
    TrainConfig,
)
from ffr_estimation.evaluation import EvaluationReport, evaluate_predictions
from ffr_estimation.explainability import AttentionMapResult, generate_attention_map
from ffr_estimation.models import (
    FFRClassifier,
    PredictionResult,
    build_model,
    fine_tune_model,
)
from ffr_estimation.training import TrainingResult, train_two_phase

__version__ = "2.0.0"

__all__ = [
    "__version__",
    "PUBLISHED_BACKBONES",
    "SUPPORTED_BACKBONES",
    "AugmentationConfig",
    "DataConfig",
    "ExperimentConfig",
    "ModelConfig",
    "TrainConfig",
    "FFRClassifier",
    "PredictionResult",
    "build_model",
    "fine_tune_model",
    "train_two_phase",
    "TrainingResult",
    "evaluate_predictions",
    "EvaluationReport",
    "generate_attention_map",
    "AttentionMapResult",
]
