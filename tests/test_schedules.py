"""Tests for Keras-3-compatible CosineAnnealingScheduler."""

from __future__ import annotations

import numpy as np
import pytest
from tensorflow import keras

from ffr_estimation.schedules import CosineAnnealingScheduler


def test_cosine_annealing_single_cycle_math() -> None:
    sched = CosineAnnealingScheduler(t_max=10, eta_max=1e-3, eta_min=1e-5, restarts=False)
    assert pytest.approx(sched.compute_lr(0)) == 1e-3
    assert pytest.approx(sched.compute_lr(5)) == (1e-3 + 1e-5) / 2.0
    assert pytest.approx(sched.compute_lr(10)) == 1e-5
    # Clamped past t_max when restarts=False
    assert pytest.approx(sched.compute_lr(15)) == 1e-5


def test_cosine_annealing_warm_restarts_with_t_mult() -> None:
    sched = CosineAnnealingScheduler(t_max=4, eta_max=1e-2, eta_min=0.0, restarts=True, t_mult=2)
    assert pytest.approx(sched.compute_lr(0)) == 1e-2
    assert pytest.approx(sched.compute_lr(4)) == 1e-2  # First restart (new cycle len=8)
    assert pytest.approx(sched.compute_lr(8)) == 5e-3  # Halfway through cycle of length 8
    assert pytest.approx(sched.compute_lr(12)) == 1e-2  # Second restart


def test_cosine_annealing_updates_keras3_optimizer_during_fit() -> None:
    x = np.random.default_rng(0).normal(size=(8, 4)).astype(np.float32)
    y = np.eye(2, dtype=np.float32)[np.array([0, 1, 0, 1, 0, 1, 0, 1])]
    model = keras.Sequential([keras.Input(shape=(4,)), keras.layers.Dense(2, activation="softmax")])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-2), loss="categorical_crossentropy"
    )

    sched = CosineAnnealingScheduler(t_max=2, eta_max=1e-3, eta_min=1e-4)
    hist = model.fit(x, y, epochs=3, batch_size=4, callbacks=[sched], verbose=0)

    lrs = hist.history["lr"]
    assert pytest.approx(lrs[0], rel=1e-4) == 1e-3
    assert pytest.approx(lrs[1], rel=1e-4) == 5.5e-4
    assert pytest.approx(lrs[2], rel=1e-4) == 1e-4


def test_invalid_scheduler_args_raise() -> None:
    with pytest.raises(ValueError, match="t_max"):
        CosineAnnealingScheduler(t_max=0)
    with pytest.raises(ValueError, match="eta_min"):
        CosineAnnealingScheduler(t_max=5, eta_max=1e-4, eta_min=1e-3)
