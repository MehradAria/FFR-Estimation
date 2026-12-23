"""Backbone registry, model builder, stage-aware fine-tuning, and inference classifier."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from tensorflow import keras
from tensorflow.keras import applications as apps

from ffr_estimation.config import (
    PUBLISHED_BACKBONES,
    SUPPORTED_BACKBONES,
    ModelConfig,
)
from ffr_estimation.data import load_image_array

logger = logging.getLogger(__name__)

HEAD_LAYER_PREFIX = "head_"
CLASSIFIER_LAYER_NAME = "classifier"


@dataclass(frozen=True)
class BackboneSpec:
    """Metadata describing a supported Keras Applications feature extractor."""

    name: str
    builder: Callable[..., keras.Model]
    preprocess_input: Callable[[Any], Any]
    published_in_paper: bool
    # Ordered regex patterns marking the first layer of each major stage (stage 1, 2, 3, ...).
    # Stage index 0 = stem/first block boundary; stage index 1 = second block, etc.
    stage_start_patterns: tuple[str, ...]
    # Fallback regex for identifying the last spatial feature map if auto-scan needs hinting.
    last_conv_hint: str | None = None


def _make_registry() -> dict[str, BackboneSpec]:
    return {
        "DenseNet121": BackboneSpec(
            name="DenseNet121",
            builder=apps.DenseNet121,
            preprocess_input=apps.densenet.preprocess_input,
            published_in_paper=True,
            stage_start_patterns=(
                r"^conv1_conv$",
                r"^conv2_block1_0_",
                r"^conv3_block1_0_",
                r"^conv4_block1_0_",
                r"^conv5_block1_0_",
            ),
            last_conv_hint="relu",
        ),
        "DenseNet169": BackboneSpec(
            name="DenseNet169",
            builder=apps.DenseNet169,
            preprocess_input=apps.densenet.preprocess_input,
            published_in_paper=True,
            stage_start_patterns=(
                r"^conv1_conv$",
                r"^conv2_block1_0_",
                r"^conv3_block1_0_",
                r"^conv4_block1_0_",
                r"^conv5_block1_0_",
            ),
            last_conv_hint="relu",
        ),
        "DenseNet201": BackboneSpec(
            name="DenseNet201",
            builder=apps.DenseNet201,
            preprocess_input=apps.densenet.preprocess_input,
            published_in_paper=True,
            stage_start_patterns=(
                r"^conv1_conv$",
                r"^conv2_block1_0_",
                r"^conv3_block1_0_",
                r"^conv4_block1_0_",
                r"^conv5_block1_0_",
            ),
            last_conv_hint="relu",
        ),
        "InceptionResNetV2": BackboneSpec(
            name="InceptionResNetV2",
            builder=apps.InceptionResNetV2,
            preprocess_input=apps.inception_resnet_v2.preprocess_input,
            published_in_paper=True,
            stage_start_patterns=(
                r"^conv2d",
                r"^block35_1",
                r"^block17_1",
                r"^block8_1",
                r"^conv_7b$",
            ),
            last_conv_hint="conv_7b_ac",
        ),
        "VGG16": BackboneSpec(
            name="VGG16",
            builder=apps.VGG16,
            preprocess_input=apps.vgg16.preprocess_input,
            published_in_paper=True,
            stage_start_patterns=(
                r"^block1_conv1$",
                r"^block2_conv1$",
                r"^block3_conv1$",
                r"^block4_conv1$",
                r"^block5_conv1$",
            ),
            last_conv_hint="block5_conv3",
        ),
        "VGG19": BackboneSpec(
            name="VGG19",
            builder=apps.VGG19,
            preprocess_input=apps.vgg19.preprocess_input,
            published_in_paper=True,
            stage_start_patterns=(
                r"^block1_conv1$",
                r"^block2_conv1$",
                r"^block3_conv1$",
                r"^block4_conv1$",
                r"^block5_conv1$",
            ),
            last_conv_hint="block5_conv4",
        ),
        "ResNet50V2": BackboneSpec(
            name="ResNet50V2",
            builder=apps.ResNet50V2,
            preprocess_input=apps.resnet_v2.preprocess_input,
            published_in_paper=True,
            stage_start_patterns=(
                r"^conv1_conv$",
                r"^conv2_block1_preact_bn$",
                r"^conv3_block1_preact_bn$",
                r"^conv4_block1_preact_bn$",
                r"^conv5_block1_preact_bn$",
            ),
            last_conv_hint="post_relu",
        ),
        "Xception": BackboneSpec(
            name="Xception",
            builder=apps.Xception,
            preprocess_input=apps.xception.preprocess_input,
            published_in_paper=True,
            stage_start_patterns=(
                r"^block1_conv1$",
                r"^block2_sepconv1$",
                r"^block3_sepconv1_act$",
                r"^block5_sepconv1_act$",
                r"^block13_sepconv1_act$",
            ),
            last_conv_hint="block14_sepconv2_act",
        ),
        "MobileNetV3Large": BackboneSpec(
            name="MobileNetV3Large",
            builder=apps.MobileNetV3Large,
            preprocess_input=apps.mobilenet_v3.preprocess_input,
            published_in_paper=True,
            stage_start_patterns=(
                r"^conv$",
                r"^expanded_conv_depthwise$",
                r"^expanded_conv_2_expand$",
                r"^expanded_conv_6_expand$",
                r"^expanded_conv_12_expand$",
            ),
            last_conv_hint=None,
        ),
        "InceptionV3": BackboneSpec(
            name="InceptionV3",
            builder=apps.InceptionV3,
            preprocess_input=apps.inception_v3.preprocess_input,
            published_in_paper=False,
            stage_start_patterns=(r"^conv2d", r"^mixed0$", r"^mixed3$", r"^mixed8$", r"^mixed10$"),
            last_conv_hint="mixed10",
        ),
    }


BACKBONE_REGISTRY: dict[str, BackboneSpec] = _make_registry()


def get_backbone_spec(backbone_name: str) -> BackboneSpec:
    """Look up a registered backbone spec by name."""
    if backbone_name not in BACKBONE_REGISTRY:
        raise ValueError(
            f"Unknown backbone '{backbone_name}'. "
            f"Supported: {SUPPORTED_BACKBONES} (published paper subset: {PUBLISHED_BACKBONES})."
        )
    return BACKBONE_REGISTRY[backbone_name]


def _is_head_layer(layer: keras.layers.Layer) -> bool:
    return layer.name.startswith(HEAD_LAYER_PREFIX) or layer.name == CLASSIFIER_LAYER_NAME


def attach_classification_head(
    base_model: keras.Model,
    num_classes: int,
    dense_units: tuple[int, ...] = (512, 256),
    dropout_rate: float = 0.2,
    l1_reg: float = 1e-5,
    l2_reg: float = 1e-4,
    model_name: str = "LAD-FFR-Classifier",
) -> keras.Model:
    """Attach the paper's BatchNorm -> Dense(L1L2) -> BN -> Dropout -> Dense -> BN -> Softmax head."""
    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes}")

    x = keras.layers.BatchNormalization(axis=-1, name=f"{HEAD_LAYER_PREFIX}bn_1")(base_model.output)
    for idx, units in enumerate(dense_units, start=1):
        reg = keras.regularizers.L1L2(l1=l1_reg, l2=l2_reg) if idx == 1 else None
        x = keras.layers.Dense(
            units,
            activation="relu",
            kernel_regularizer=reg,
            name=f"{HEAD_LAYER_PREFIX}dense_{idx}",
        )(x)
        x = keras.layers.BatchNormalization(axis=-1, name=f"{HEAD_LAYER_PREFIX}bn_{idx + 1}")(x)
        if idx == 1 and dropout_rate > 0.0:
            x = keras.layers.Dropout(dropout_rate, name=f"{HEAD_LAYER_PREFIX}dropout_{idx}")(x)

    outputs = keras.layers.Dense(
        num_classes,
        activation="softmax",
        dtype="float32",  # Numerical stability when mixed precision is enabled
        name=CLASSIFIER_LAYER_NAME,
    )(x)
    return keras.Model(inputs=base_model.input, outputs=outputs, name=model_name)


def build_model(
    model_config: ModelConfig,
    image_size: tuple[int, int] = (380, 380),
    num_classes: int = 2,
    optimizer: keras.optimizers.Optimizer | None = None,
    loss: keras.losses.Loss | str | None = None,
    metrics: list[Any] | None = None,
) -> keras.Model:
    """Build and compile the LAD-FFR transfer-learning classifier."""
    spec = get_backbone_spec(model_config.backbone)
    input_tensor = keras.Input(shape=(image_size[0], image_size[1], 3), name="input_image")
    base_model = spec.builder(
        include_top=False,
        input_tensor=input_tensor,
        weights=model_config.weights,
        pooling="avg",
    )
    base_model.trainable = False

    model = attach_classification_head(
        base_model=base_model,
        num_classes=num_classes,
        dense_units=model_config.dense_units,
        dropout_rate=model_config.dropout_rate,
        l1_reg=model_config.l1_reg,
        l2_reg=model_config.l2_reg,
        model_name=f"LAD-FFR-{spec.name}",
    )

    compiled_optimizer = optimizer or keras.optimizers.Adam(learning_rate=1e-3)
    compiled_loss = loss or keras.losses.CategoricalCrossentropy(
        label_smoothing=model_config.label_smoothing
    )
    compiled_metrics = metrics if metrics is not None else ["accuracy"]
    model.compile(optimizer=compiled_optimizer, loss=compiled_loss, metrics=compiled_metrics)
    return model


def _resolve_unfreeze_index(
    backbone_layers: list[keras.layers.Layer],
    backbone_name: str | None,
    unfreeze_from_stage: int,
) -> int:
    """Return the index within `backbone_layers` where unfreezing should begin.

    Replaces the original notebook's buggy `model.layers[8:]` + `if not 'block1' in layer.name`,
    which accidentally matched `block10`..`block19` across all DenseNet blocks.
    """
    if unfreeze_from_stage <= 0:
        return 0

    if backbone_name is not None and backbone_name in BACKBONE_REGISTRY:
        patterns = BACKBONE_REGISTRY[backbone_name].stage_start_patterns
        # Clamp stage index to available stages
        target_stage = min(unfreeze_from_stage, len(patterns) - 1)
        regex = re.compile(patterns[target_stage])
        for idx, layer in enumerate(backbone_layers):
            if regex.search(layer.name):
                return idx

    # Architecture-agnostic fallback: freeze proportional prefix
    fraction = min(0.8, 0.15 * unfreeze_from_stage)
    return int(round(len(backbone_layers) * fraction))


def fine_tune_model(
    model: keras.Model,
    optimizer: keras.optimizers.Optimizer,
    loss: keras.losses.Loss | str,
    metrics: list[Any] | None = None,
    backbone_name: str | None = None,
    unfreeze_from_stage: int = 2,
    freeze_backbone_bn: bool = True,
    freeze_head_bn: bool = False,
) -> keras.Model:
    """Unfreeze backbone layers cleanly from `unfreeze_from_stage` onward and recompile.

    Fixes three bugs from the original notebook:
    1. Respects the `optimizer` argument instead of reading a global `Fine_Tune_OPTIMIZER`.
    2. Uses exact regex stage matching instead of `'block1' in layer.name`, so layers
       like `conv3_block10`, `conv4_block12`, and `conv5_block16` are properly unfrozen.
    3. Distinguishes backbone BatchNormalization layers from classification-head
       BatchNormalization layers using the `head_` prefix.
    """
    if unfreeze_from_stage < 0:
        raise ValueError(f"unfreeze_from_stage must be >= 0, got {unfreeze_from_stage}")

    backbone_layers = [layer for layer in model.layers if not _is_head_layer(layer)]
    head_layers = [layer for layer in model.layers if _is_head_layer(layer)]

    start_idx = _resolve_unfreeze_index(backbone_layers, backbone_name, unfreeze_from_stage)
    if start_idx == 0 and unfreeze_from_stage > 0:
        logger.warning(
            "Stage boundary resolved to layer 0 for backbone=%s, stage=%d.",
            backbone_name,
            unfreeze_from_stage,
        )

    for idx, layer in enumerate(backbone_layers):
        should_freeze = (
            isinstance(layer, keras.layers.InputLayer)
            or idx < start_idx
            or (freeze_backbone_bn and isinstance(layer, keras.layers.BatchNormalization))
        )
        layer.trainable = not should_freeze

    for layer in head_layers:
        if freeze_head_bn and isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True

    n_trainable_bb = sum(1 for layer in backbone_layers if layer.trainable)
    logger.info(
        "Fine-tuning backbone=%s: unfreezing from layer index %d/%d "
        "(%d trainable backbone layers, freeze_backbone_bn=%s, freeze_head_bn=%s).",
        backbone_name or "unknown",
        start_idx,
        len(backbone_layers),
        n_trainable_bb,
        freeze_backbone_bn,
        freeze_head_bn,
    )

    compiled_metrics = metrics if metrics is not None else ["accuracy"]
    model.compile(optimizer=optimizer, loss=loss, metrics=compiled_metrics)
    return model


@dataclass(frozen=True)
class PredictionResult:
    """Structured single-image FFR classification output."""

    class_name: str
    class_index: int
    probabilities: dict[str, float]
    is_ischemic: bool


class FFRClassifier:
    """High-level inference wrapper fulfilling the README `Classifier.predict(...)` API.

    Stores and loads companion metadata alongside `.keras` models so preprocessing,
    class order, and image dimensions always stay consistent between train and inference.
    """

    def __init__(
        self,
        model: keras.Model,
        classes: tuple[str, ...] = ("FFRH", "FFRL"),
        positive_class: str = "FFRL",
        image_size: tuple[int, int] = (380, 380),
        equalize_histogram: bool = True,
        preprocessing: str = "unit_scale",
        backbone_name: str | None = None,
    ) -> None:
        self.model = model
        self.classes = tuple(classes)
        self.positive_class = positive_class
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.equalize_histogram = equalize_histogram
        self.preprocessing = preprocessing
        self.backbone_name = backbone_name
        self._preprocess_fn = (
            get_backbone_spec(backbone_name).preprocess_input
            if preprocessing == "backbone" and backbone_name is not None
            else None
        )

    @classmethod
    def from_saved(
        cls,
        model_path: str | Path,
        metadata_path: str | Path | None = None,
    ) -> FFRClassifier:
        """Load a saved `.keras` model and its optional companion `metadata.json`."""
        m_path = Path(model_path)
        if not m_path.is_file():
            raise FileNotFoundError(f"Model file not found: {m_path}")

        meta_path = Path(metadata_path) if metadata_path else m_path.parent / "metadata.json"
        meta: dict[str, Any] = {}
        if meta_path.is_file():
            with meta_path.open("r", encoding="utf-8") as fh:
                meta = json.load(fh)
        else:
            logger.warning(
                "Metadata file '%s' not found; inferring image_size from model input shape.",
                meta_path,
            )

        model = keras.models.load_model(m_path, compile=False)
        input_shape = model.input_shape
        inferred_size = (
            (int(input_shape[1]), int(input_shape[2]))
            if isinstance(input_shape, tuple) and len(input_shape) >= 3
            else (380, 380)
        )

        return cls(
            model=model,
            classes=tuple(meta.get("classes", ("FFRH", "FFRL"))),
            positive_class=str(meta.get("positive_class", "FFRL")),
            image_size=tuple(meta.get("image_size", inferred_size)),
            equalize_histogram=bool(meta.get("equalize_histogram", True)),
            preprocessing=str(meta.get("preprocessing", "unit_scale")),
            backbone_name=meta.get("backbone"),
        )

    def preprocess(self, image_input: str | Path | np.ndarray | Image.Image) -> np.ndarray:
        """Preprocess one input image into model-ready float32 `(H, W, 3)` array."""
        return load_image_array(
            image_input=image_input,
            image_size=self.image_size,
            equalize=self.equalize_histogram,
            preprocessing=self.preprocessing,
            preprocess_fn=self._preprocess_fn,
        )

    def predict_proba(
        self,
        images: list[str | Path | np.ndarray | Image.Image],
        batch_size: int = 32,
    ) -> np.ndarray:
        """Predict probability vectors `(N, C)` without double-dividing by 255."""
        if not images:
            raise ValueError("images must be a non-empty list.")
        batch = np.stack([self.preprocess(img) for img in images], axis=0)
        preds = self.model.predict(batch, batch_size=batch_size, verbose=0)
        return np.asarray(preds, dtype=np.float32)

    def predict(
        self,
        images: list[str | Path | np.ndarray | Image.Image],
        batch_size: int = 32,
    ) -> list[PredictionResult]:
        """Classify a list of angiography images into structured `PredictionResult` objects."""
        probs_batch = self.predict_proba(images, batch_size=batch_size)
        results: list[PredictionResult] = []
        for probs in probs_batch:
            pred_idx = int(np.argmax(probs))
            pred_name = self.classes[pred_idx]
            results.append(
                PredictionResult(
                    class_name=pred_name,
                    class_index=pred_idx,
                    probabilities={name: float(probs[i]) for i, name in enumerate(self.classes)},
                    is_ischemic=(pred_name == self.positive_class),
                )
            )
        return results
