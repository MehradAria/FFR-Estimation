"""Reproducibility, hardware strategy, and runtime policy helpers."""

from __future__ import annotations

import logging
import os
import random

import numpy as np
import tensorflow as tf
from tensorflow import keras

logger = logging.getLogger(__name__)


def set_global_seed(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy, TensorFlow, and Keras RNGs for reproducible runs.

    Args:
        seed: Non-negative integer seed value.
        deterministic: If True, enables TensorFlow op determinism (may reduce throughput
            or raise errors on ops without deterministic GPU kernels).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)
    tf.random.set_seed(seed)

    if deterministic:
        tf.config.experimental.enable_op_determinism()
        logger.info("Enabled TensorFlow op determinism (seed=%d).", seed)
    else:
        logger.info("Set global RNG seed=%d.", seed)


def get_distribution_strategy(prefer_tpu: bool = False) -> tf.distribute.Strategy:
    """Select an appropriate TensorFlow distribution strategy without Kaggle lock-in.

    Args:
        prefer_tpu: When True, attempts to connect to a TPU cluster first before
            falling back to multi-GPU MirroredStrategy or the default strategy.

    Returns:
        An initialized `tf.distribute.Strategy`.
    """
    if prefer_tpu:
        try:
            resolver = tf.distribute.cluster_resolver.TPUClusterResolver()
            tf.config.experimental_connect_to_cluster(resolver)
            tf.tpu.experimental.initialize_tpu_system(resolver)
            strategy: tf.distribute.Strategy = tf.distribute.TPUStrategy(resolver)
            logger.info(
                "Using TPUStrategy with %d replicas.",
                strategy.num_replicas_in_sync,
            )
            return strategy
        except (ValueError, RuntimeError, OSError) as exc:
            logger.warning("TPU unavailable (%s); falling back to GPU/CPU strategy.", exc)

    gpus = tf.config.list_physical_devices("GPU")
    if len(gpus) > 1:
        strategy = tf.distribute.MirroredStrategy()
        logger.info(
            "Using MirroredStrategy across %d GPUs.",
            strategy.num_replicas_in_sync,
        )
        return strategy

    strategy = tf.distribute.get_strategy()
    device_label = f"{len(gpus)} GPU(s)" if gpus else "CPU"
    logger.info(
        "Using default strategy on %s (%d replica).",
        device_label,
        strategy.num_replicas_in_sync,
    )
    return strategy


def configure_runtime(
    mixed_precision_policy: str = "none",
    xla_jit: bool = False,
) -> str:
    """Apply mixed precision and XLA JIT settings truthfully.

    Unlike the original notebook (which imported `mixed_precision` and printed
    "Mixed precision enabled" without setting a policy), this function actually
    configures the global policy and logs the active policy name.

    Args:
        mixed_precision_policy: One of "none", "mixed_float16", or "mixed_bfloat16".
        xla_jit: Whether to enable XLA JIT optimization.

    Returns:
        The active Keras global dtype policy name after configuration.
    """
    valid_policies = {"none", "mixed_float16", "mixed_bfloat16"}
    if mixed_precision_policy not in valid_policies:
        raise ValueError(
            f"Unsupported mixed_precision_policy '{mixed_precision_policy}'. "
            f"Expected one of {sorted(valid_policies)}."
        )

    gpus = tf.config.list_physical_devices("GPU")
    if mixed_precision_policy == "none":
        keras.mixed_precision.set_global_policy("float32")
    elif mixed_precision_policy == "mixed_float16" and not gpus:
        logger.warning(
            "Requested mixed_float16 without a GPU; falling back to float32 for stability."
        )
        keras.mixed_precision.set_global_policy("float32")
    else:
        keras.mixed_precision.set_global_policy(mixed_precision_policy)

    active_policy = keras.mixed_precision.global_policy().name
    logger.info("Active mixed precision policy: %s", active_policy)

    if xla_jit:
        tf.config.optimizer.set_jit(True)
        logger.info("Enabled XLA JIT compilation.")

    return str(active_policy)
