"""Non-mutating Grad-CAM, Grad-CAM++, and Score-CAM implemented in native TensorFlow/Keras 3."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import tensorflow as tf
from tensorflow import keras

SUPPORTED_CAM_METHODS = ("GradCAM", "GradCAM++", "ScoreCAM")


@dataclass(frozen=True)
class AttentionMapResult:
    """Normalized `[0, 1]` class activation heatmap and prediction context."""

    method: str
    heatmap: np.ndarray
    predicted_class: int
    predicted_prob: float
    target_class: int
    last_conv_layer: str


def find_last_conv_layer(model: keras.Model, hint: str | None = None) -> str:
    """Locate the final 4D spatial convolutional or activation layer in a Keras model."""
    if hint is not None:
        try:
            layer = model.get_layer(hint)
            shape = getattr(layer.output, "shape", None)
            if shape is not None and len(shape) == 4:
                return layer.name
        except ValueError:
            pass

    for layer in reversed(model.layers):
        if isinstance(layer, (keras.layers.GlobalAveragePooling2D, keras.layers.Flatten)):
            continue
        try:
            shape = layer.output.shape
        except (AttributeError, ValueError):
            continue
        if (
            len(shape) == 4
            and shape[1] is not None
            and shape[2] is not None
            and int(shape[1]) > 1
            and int(shape[2]) > 1
        ):
            return layer.name

    raise ValueError("Could not locate a 4D spatial feature-map layer for CAM visualization.")


def _normalize_heatmap(heatmap: np.ndarray) -> np.ndarray:
    """Normalize heatmap safely into [0, 1] without NaNs on constant/zero maps."""
    arr = np.asarray(heatmap, dtype=np.float32)
    arr = np.maximum(arr, 0.0)
    max_val = float(np.max(arr)) if arr.size else 0.0
    if max_val <= 1e-12 or not np.isfinite(max_val):
        return np.zeros_like(arr, dtype=np.float32)
    return arr / max_val


def _resize_to_image(heatmap_2d: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    resized = tf.image.resize(
        heatmap_2d[..., np.newaxis],
        size=target_hw,
        method="bilinear",
    )
    return np.asarray(resized.numpy()[..., 0], dtype=np.float32)


def _build_probe_model(
    model: keras.Model,
    last_conv_layer_name: str,
) -> tuple[keras.Model, keras.layers.Dense | None]:
    """Construct a read-only probe model outputting `(conv_features, penultimate_or_output)`.

    NEVER mutates `model.layers[-1].activation` (fixes the original notebook's
    `clone=False` in-place corruption bug).
    """
    conv_output = model.get_layer(last_conv_layer_name).output
    last_layer = model.layers[-1]
    single_input = model.inputs[0] if isinstance(model.inputs, list) else model.inputs

    if isinstance(last_layer, keras.layers.Dense):
        probe = keras.Model(
            inputs=single_input,
            outputs=[conv_output, last_layer.input],
        )
        return probe, last_layer

    probe = keras.Model(
        inputs=single_input,
        outputs=[conv_output, model.output],
    )
    return probe, None


def _compute_target_score(
    head_tensor: tf.Tensor,
    final_dense: keras.layers.Dense | None,
    target_class: int,
) -> tf.Tensor:
    """Compute pre-softmax logits when available, without altering the source model."""
    if final_dense is not None:
        logits = tf.linalg.matmul(head_tensor, final_dense.kernel)
        if final_dense.use_bias and final_dense.bias is not None:
            logits = tf.nn.bias_add(logits, final_dense.bias)
        return logits[:, target_class]
    return head_tensor[:, target_class]


def _prepare_single_batch(image: np.ndarray) -> tuple[tf.Tensor, tuple[int, int]]:
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[np.newaxis, ...]
    elif arr.ndim != 4 or arr.shape[0] != 1:
        raise ValueError(f"Expected image shape (H, W, C) or (1, H, W, C), got {arr.shape}")
    return tf.convert_to_tensor(arr, dtype=tf.float32), (int(arr.shape[1]), int(arr.shape[2]))


def _predict_context(
    model: keras.Model,
    img_batch: tf.Tensor,
    target_class: int | None,
) -> tuple[int, float, int]:
    preds = np.asarray(model(img_batch, training=False).numpy(), dtype=np.float32)[0]
    pred_idx = int(np.argmax(preds))
    pred_prob = float(preds[pred_idx])
    resolved_target = pred_idx if target_class is None else int(target_class)
    if not 0 <= resolved_target < preds.shape[0]:
        raise ValueError(
            f"target_class {resolved_target} out of range for {preds.shape[0]} classes."
        )
    return pred_idx, pred_prob, resolved_target


def compute_gradcam(
    model: keras.Model,
    image: np.ndarray,
    target_class: int | None = None,
    last_conv_layer: str | None = None,
) -> AttentionMapResult:
    """Compute Grad-CAM heatmap without mutating `model`."""
    img_batch, target_hw = _prepare_single_batch(image)
    pred_idx, pred_prob, resolved_target = _predict_context(model, img_batch, target_class)
    conv_name = find_last_conv_layer(model, hint=last_conv_layer)
    probe, final_dense = _build_probe_model(model, conv_name)

    with tf.GradientTape() as tape:
        conv_outputs, head_tensor = probe(img_batch, training=False)
        tape.watch(conv_outputs)
        score = _compute_target_score(head_tensor, final_dense, resolved_target)

    grads = tape.gradient(score, conv_outputs)
    if grads is None:
        raise RuntimeError(
            f"Gradient with respect to layer '{conv_name}' is None; ensure it connects to output."
        )
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam_2d = tf.reduce_sum(conv_outputs[0] * weights, axis=-1).numpy()
    heatmap = _normalize_heatmap(_resize_to_image(cam_2d, target_hw))

    return AttentionMapResult(
        method="GradCAM",
        heatmap=heatmap,
        predicted_class=pred_idx,
        predicted_prob=pred_prob,
        target_class=resolved_target,
        last_conv_layer=conv_name,
    )


def compute_gradcam_plus_plus(
    model: keras.Model,
    image: np.ndarray,
    target_class: int | None = None,
    last_conv_layer: str | None = None,
) -> AttentionMapResult:
    """Compute Grad-CAM++ heatmap (Chattopadhay et al., 2018) without mutating `model`."""
    img_batch, target_hw = _prepare_single_batch(image)
    pred_idx, pred_prob, resolved_target = _predict_context(model, img_batch, target_class)
    conv_name = find_last_conv_layer(model, hint=last_conv_layer)
    probe, final_dense = _build_probe_model(model, conv_name)

    with tf.GradientTape() as tape:
        conv_outputs, head_tensor = probe(img_batch, training=False)
        tape.watch(conv_outputs)
        score = _compute_target_score(head_tensor, final_dense, resolved_target)
    first_deriv = tape.gradient(score, conv_outputs)

    if first_deriv is None:
        raise RuntimeError(f"First gradient for layer '{conv_name}' is None.")

    # Exact Chattopadhay et al. (2018) Eq. 19 formula using score exponentiation
    # (exp(score) cancels between numerator and denominator). Using raw second
    # derivatives collapses to zero for piecewise-linear GAP/ReLU/Dense heads.
    second_deriv = tf.square(first_deriv)
    third_deriv = second_deriv * first_deriv
    global_sum = tf.reduce_sum(conv_outputs, axis=(1, 2), keepdims=True)
    alpha_denom = 2.0 * second_deriv + global_sum * third_deriv
    alpha_denom = tf.where(alpha_denom != 0.0, alpha_denom, tf.ones_like(alpha_denom))
    alphas = second_deriv / alpha_denom
    # Restrict weighting to positive-gradient pixels per paper specification
    weights = tf.reduce_sum(alphas * tf.nn.relu(first_deriv), axis=(1, 2))[0]

    cam_2d = tf.reduce_sum(conv_outputs[0] * weights, axis=-1).numpy()
    heatmap = _normalize_heatmap(_resize_to_image(cam_2d, target_hw))

    return AttentionMapResult(
        method="GradCAM++",
        heatmap=heatmap,
        predicted_class=pred_idx,
        predicted_prob=pred_prob,
        target_class=resolved_target,
        last_conv_layer=conv_name,
    )


def compute_scorecam(
    model: keras.Model,
    image: np.ndarray,
    target_class: int | None = None,
    last_conv_layer: str | None = None,
    max_channels: int = 32,
    batch_size: int = 16,
) -> AttentionMapResult:
    """Compute batched Score-CAM heatmap (Wang et al., 2020) without mutating `model`."""
    if max_channels < 1:
        raise ValueError(f"max_channels must be >= 1, got {max_channels}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    img_batch, target_hw = _prepare_single_batch(image)
    pred_idx, pred_prob, resolved_target = _predict_context(model, img_batch, target_class)
    conv_name = find_last_conv_layer(model, hint=last_conv_layer)

    single_input = model.inputs[0] if isinstance(model.inputs, list) else model.inputs
    conv_model = keras.Model(
        inputs=single_input,
        outputs=model.get_layer(conv_name).output,
    )
    conv_maps = conv_model(img_batch, training=False)[0].numpy()  # (h, w, C)
    n_channels = conv_maps.shape[-1]

    # Select top-variance/mean activation channels when capped for runtime efficiency
    channel_energy = np.mean(np.abs(conv_maps), axis=(0, 1))
    k = min(max_channels, n_channels)
    selected_idx = np.argsort(channel_energy)[::-1][:k]

    upsampled_masks: list[np.ndarray] = []
    valid_maps: list[np.ndarray] = []
    for ch in selected_idx:
        act_map = conv_maps[..., ch]
        lo, hi = float(act_map.min()), float(act_map.max())
        if hi - lo <= 1e-8:
            continue
        norm_act = (act_map - lo) / (hi - lo)
        mask = _resize_to_image(norm_act, target_hw)
        upsampled_masks.append(mask)
        valid_maps.append(np.maximum(act_map, 0.0))

    if not upsampled_masks:
        return AttentionMapResult(
            method="ScoreCAM",
            heatmap=np.zeros(target_hw, dtype=np.float32),
            predicted_class=pred_idx,
            predicted_prob=pred_prob,
            target_class=resolved_target,
            last_conv_layer=conv_name,
        )

    base_img = img_batch.numpy()[0]  # (H, W, 3)
    masked_images = np.stack(
        [base_img * mask[..., np.newaxis] for mask in upsampled_masks],
        axis=0,
    )

    scores: list[float] = []
    for start in range(0, len(masked_images), batch_size):
        chunk = masked_images[start : start + batch_size]
        preds = np.asarray(model(chunk, training=False).numpy(), dtype=np.float32)
        scores.extend(preds[:, resolved_target].tolist())

    cam_2d = np.zeros(conv_maps.shape[:2], dtype=np.float32)
    for weight, act_map in zip(scores, valid_maps, strict=True):
        cam_2d += weight * act_map

    heatmap = _normalize_heatmap(_resize_to_image(cam_2d, target_hw))
    return AttentionMapResult(
        method="ScoreCAM",
        heatmap=heatmap,
        predicted_class=pred_idx,
        predicted_prob=pred_prob,
        target_class=resolved_target,
        last_conv_layer=conv_name,
    )


def generate_attention_map(
    model: keras.Model,
    image: np.ndarray,
    method: str = "GradCAM",
    target_class: int | None = None,
    last_conv_layer: str | None = None,
    **kwargs: Any,
) -> AttentionMapResult:
    """Dispatch CAM generation across GradCAM, GradCAM++, and ScoreCAM."""
    key = method.lower().replace("_", "").replace("-", "")
    if key == "gradcam":
        return compute_gradcam(
            model, image, target_class=target_class, last_conv_layer=last_conv_layer
        )
    if key in ("gradcam++", "gradcamplusplus"):
        return compute_gradcam_plus_plus(
            model, image, target_class=target_class, last_conv_layer=last_conv_layer
        )
    if key == "scorecam":
        return compute_scorecam(
            model,
            image,
            target_class=target_class,
            last_conv_layer=last_conv_layer,
            max_channels=int(kwargs.get("max_channels", 32)),
            batch_size=int(kwargs.get("batch_size", 16)),
        )
    raise ValueError(f"Unsupported CAM method '{method}'. Choose from {SUPPORTED_CAM_METHODS}.")
