"""Keras-3-compatible learning rate schedules."""

from __future__ import annotations

import logging
import math
from typing import Any

from tensorflow import keras

logger = logging.getLogger(__name__)


def _read_learning_rate(optimizer: Any) -> float:
    """Read scalar learning rate from a Keras 3 optimizer."""
    lr_attr = getattr(optimizer, "learning_rate", None)
    if lr_attr is None:
        raise ValueError("Optimizer must expose a 'learning_rate' attribute.")
    if hasattr(lr_attr, "numpy"):
        return float(lr_attr.numpy())
    if callable(lr_attr):
        return float(lr_attr(0))
    return float(lr_attr)


def _assign_learning_rate(optimizer: Any, value: float) -> None:
    """Assign scalar learning rate on a Keras 3 optimizer."""
    lr_attr = getattr(optimizer, "learning_rate", None)
    if lr_attr is None:
        raise ValueError("Optimizer must expose a 'learning_rate' attribute.")
    if hasattr(lr_attr, "assign"):
        lr_attr.assign(value)
    else:
        raise TypeError(
            "Optimizer learning_rate is not assignable (it may be a fixed LearningRateSchedule)."
        )


class CosineAnnealingScheduler(keras.callbacks.Callback):
    """Cosine annealing learning rate callback with optional SGDR warm restarts.

    Fixes Keras 3 incompatibilities present in the original notebook (which relied on
    removed `optimizer.lr` and `keras.backend.set_value` / `get_value` APIs).

    Args:
        t_max: Number of epochs in the initial cosine cycle (must be >= 1).
        eta_max: Peak learning rate at the start of each cycle. If None, inferred
            from the optimizer's initial learning rate at training start.
        eta_min: Minimum learning rate reached at the end of each cycle.
        restarts: If True, resets the cycle after `t_max` epochs (SGDR-style).
        t_mult: Cycle-length multiplier applied on each restart (used if restarts=True).
        verbose: Verbosity mode (0 = silent, >0 = log updates).
    """

    def __init__(
        self,
        t_max: int,
        eta_max: float | None = None,
        eta_min: float = 0.0,
        restarts: bool = False,
        t_mult: int = 1,
        verbose: int = 0,
    ) -> None:
        super().__init__()
        if t_max < 1:
            raise ValueError(f"t_max must be >= 1, got {t_max}")
        if eta_max is not None and eta_max <= 0.0:
            raise ValueError(f"eta_max must be > 0, got {eta_max}")
        if eta_min < 0.0:
            raise ValueError(f"eta_min must be >= 0, got {eta_min}")
        if eta_max is not None and eta_min > eta_max:
            raise ValueError(f"eta_min ({eta_min}) cannot exceed eta_max ({eta_max}).")
        if t_mult < 1:
            raise ValueError(f"t_mult must be >= 1, got {t_mult}")

        self.t_max = int(t_max)
        self.eta_max = float(eta_max) if eta_max is not None else None
        self.eta_min = float(eta_min)
        self.restarts = restarts
        self.t_mult = int(t_mult)
        self.verbose = verbose
        self._resolved_eta_max: float = float(eta_max) if eta_max is not None else 0.0

    def compute_lr(self, epoch: int) -> float:
        """Compute the scheduled learning rate for a 0-indexed epoch."""
        if epoch < 0:
            raise ValueError(f"epoch must be >= 0, got {epoch}")

        eta_max = self._resolved_eta_max
        if self.restarts:
            cycle_len = self.t_max
            cycle_epoch = epoch
            while cycle_epoch >= cycle_len:
                cycle_epoch -= cycle_len
                cycle_len *= self.t_mult
            progress = cycle_epoch / cycle_len
        else:
            progress = min(epoch / self.t_max, 1.0)

        return self.eta_min + 0.5 * (eta_max - self.eta_min) * (1.0 + math.cos(math.pi * progress))

    def on_train_begin(self, logs: dict[str, Any] | None = None) -> None:
        if self.eta_max is None:
            self._resolved_eta_max = _read_learning_rate(self.model.optimizer)
        else:
            self._resolved_eta_max = self.eta_max
        if self.eta_min > self._resolved_eta_max:
            raise ValueError(
                f"eta_min ({self.eta_min}) cannot exceed resolved eta_max "
                f"({self._resolved_eta_max})."
            )

    def on_epoch_begin(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        lr = self.compute_lr(epoch)
        _assign_learning_rate(self.model.optimizer, lr)
        if self.verbose > 0:
            logger.info("Epoch %05d: CosineAnnealingScheduler set lr=%.6g", epoch + 1, lr)

    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        if logs is not None:
            logs["lr"] = _read_learning_rate(self.model.optimizer)
