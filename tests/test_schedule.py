"""Tests for gdviz.schedule — cosine-annealing and step-decay LR schedules."""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np
import pytest

from gdviz.schedule import (
    cosine_lr,
    cosine_lr_vec,
    cosine_schedule,
    step_decay_lr,
    step_decay_schedule,
)


# --- cosine_schedule: the curve itself ---------------------------------------


def test_cosine_schedule_no_warmup_starts_at_lr_max():
    """The pure Loshchilov & Hutter shape: step 0 is lr_max, no ramp."""
    sched = cosine_schedule(lr_max=0.3)
    assert sched(0) == pytest.approx(0.3)


def test_cosine_schedule_warmup_ramps_linearly_to_lr_max():
    """Steps 0..warmup-1 ramp linearly from lr_max/warmup up to lr_max —
    step 0 is never zero (the first update would be a no-op) and the last
    warmup step lands exactly on lr_max."""
    sched = cosine_schedule(lr_max=1.0, warmup_steps=5)
    assert sched(0) == pytest.approx(0.2)          # lr_max/warmup_steps
    assert sched(2) == pytest.approx(0.6)
    assert sched(4) == pytest.approx(1.0)          # end of warmup = lr_max
    # monotone increasing through the ramp
    rates = [sched(i) for i in range(5)]
    assert rates == sorted(rates)


def test_cosine_schedule_decays_to_lr_min_at_end_of_span():
    """After warmup the rate follows a half-cosine and reaches lr_min exactly
    at step warmup_steps + total_steps, then stays there (one anneal, no
    cyclical restarts)."""
    sched = cosine_schedule(lr_max=1.0, lr_min=0.1, warmup_steps=5, total_steps=20)
    assert sched(5) == pytest.approx(1.0)          # decay starts at lr_max
    assert sched(25) == pytest.approx(0.1)         # end of span = lr_min
    assert sched(100) == pytest.approx(0.1)        # clamped past the end


def test_cosine_schedule_midpoint_is_half_way():
    """At frac=0.5 the half-cosine interpolates exactly halfway between
    lr_max and lr_min — pins the curve's shape, not just its endpoints."""
    sched = cosine_schedule(lr_max=1.0, lr_min=0.1, warmup_steps=0, total_steps=100)
    assert sched(50) == pytest.approx(0.1 + 0.45 * (1.0 + math.cos(math.pi * 0.5)))


def test_cosine_schedule_decay_is_monotone_after_warmup():
    """The annealed rate never increases once the decay starts."""
    sched = cosine_schedule(lr_max=0.5, lr_min=0.01, warmup_steps=3, total_steps=50)
    rates = [sched(i) for i in range(3, 60)]
    assert all(a >= b for a, b in zip(rates, rates[1:]))


def test_cosine_schedule_guards():
    with pytest.raises(ValueError):
        cosine_schedule(lr_max=0.0)                # no rate at all
    with pytest.raises(ValueError):
        cosine_schedule(lr_max=0.1, lr_min=-0.01)  # lr_min below zero
    with pytest.raises(ValueError):
        cosine_schedule(lr_max=0.1, lr_min=0.2)    # lr_min above lr_max
    with pytest.raises(ValueError):
        cosine_schedule(warmup_steps=-1)
    with pytest.raises(ValueError):
        cosine_schedule(total_steps=0)


# --- step_decay_schedule: the contrast shape ----------------------------------


def test_step_decay_schedule_holds_then_drops():
    """Flat until step `every`, then multiplied by decay_factor — the drop
    happens exactly on the boundary, not a step early or late."""
    sched = step_decay_schedule(lr_init=0.2, decay_factor=0.5, every=4)
    assert sched(0) == 0.2 and sched(3) == 0.2     # still in the first epoch
    assert sched(4) == pytest.approx(0.1)          # first drop
    assert sched(7) == pytest.approx(0.1)
    assert sched(8) == pytest.approx(0.05)         # second drop


def test_step_decay_schedule_factor_one_is_constant():
    """decay_factor=1.0 is legal: a constant schedule (the degenerate end of
    the (0, 1] range)."""
    sched = step_decay_schedule(lr_init=0.3, decay_factor=1.0, every=5)
    assert all(sched(i) == 0.3 for i in range(20))


def test_step_decay_schedule_guards():
    with pytest.raises(ValueError):
        step_decay_schedule(lr_init=0.0)
    with pytest.raises(ValueError):
        step_decay_schedule(decay_factor=0.0)      # would zero the rate forever
    with pytest.raises(ValueError):
        step_decay_schedule(decay_factor=1.5)      # growing, not decaying
    with pytest.raises(ValueError):
        step_decay_schedule(every=0)               # division by zero epoch


# --- cosine_lr: the scalar runner ---------------------------------------------


def test_cosine_lr_converges_on_plain_bowl():
    """The scheduled runner reaches the minimum like fixed-lr GD would —
    the schedule changes the path, not the destination."""
    x_final, hist = cosine_lr(None, lambda a: 2.0 * a, 5.0, lr_max=0.1, steps=200)
    assert abs(x_final) < 1e-3
    # history contract: list of floats starting at x0
    assert isinstance(hist, list) and hist and all(isinstance(p, float) for p in hist)
    assert hist[0] == pytest.approx(5.0)


def test_cosine_lr_warmup_makes_first_step_small():
    """With warmup_steps the first update uses lr_max/warmup_steps — a tiny
    step — so the trajectory's first move is much smaller than the no-warmup
    run's."""
    df = lambda a: 2.0 * a
    x_warm, hist_warm = cosine_lr(None, df, 5.0, lr_max=0.5, steps=10, warmup_steps=10)
    x_cold, hist_cold = cosine_lr(None, df, 5.0, lr_max=0.5, steps=10)
    first_step_warm = abs(hist_warm[1] - hist_warm[0])
    first_step_cold = abs(hist_cold[1] - hist_cold[0])
    assert first_step_warm < first_step_cold


def test_cosine_lr_stops_early_at_gradient_tol():
    """Starting at the optimum: ||grad|| = 0 < tol on step 1, so the loop
    stops immediately — history is just [x0]."""
    x_final, hist = cosine_lr(None, lambda a: 2.0 * a, 0.0, lr_max=0.1, steps=100)
    assert len(hist) == 1
    assert x_final == pytest.approx(0.0)


# --- cosine_lr_vec: the vector runner -----------------------------------------


def test_cosine_lr_vec_converges_on_stretched_bowl():
    """The vector form handles anisotropic problems from a single lr_max —
    same contract as gradient_descent_vec (arrays in history). The stretched
    bowl's steep axis (curvature 200) needs lr < 0.01 to stay stable; the
    schedule's early high rate would overshoot, so this pins that a modest
    lr_max converges from both axes' scales."""
    def f(p):
        return 100.0 * p[0] ** 2 + p[1] ** 2

    def df(p):
        return [200.0 * p[0], 2.0 * p[1]]

    x_final, hist = cosine_lr_vec(None, df, [-0.5, 8.0], lr_max=0.005, steps=3000)
    assert np.allclose(x_final, [0.0, 0.0], atol=1e-2)
    assert all(isinstance(p, np.ndarray) for p in hist)
    assert np.allclose(hist[0], [-0.5, 8.0])


def test_cosine_lr_vec_warmup_then_anneal():
    """warmup_steps + a real horizon: the run converges AND the recorded
    trajectory's early steps are smaller than the no-warmup run's (the warmup
    is actually applied)."""
    def df(p):
        return [2.0 * p[0], 4.0 * p[1]]

    x_warm, hist_warm = cosine_lr_vec(None, df, [-3.0, 4.0], lr_max=0.1,
                                      steps=500, warmup_steps=10)
    x_cold, hist_cold = cosine_lr_vec(None, df, [-3.0, 4.0], lr_max=0.1, steps=500)
    assert np.allclose(x_warm, [0.0, 0.0], atol=1e-2)
    # first step with warmup is smaller than without (rate starts at
    # lr_max/warmup_steps instead of lr_max)
    assert np.linalg.norm(hist_warm[1] - hist_warm[0]) < \
        np.linalg.norm(hist_cold[1] - hist_cold[0])


def test_cosine_lr_vec_stops_early_at_gradient_tol():
    x_final, hist = cosine_lr_vec(None, lambda p: [2.0 * p[0]], [0.0],
                                  lr_max=0.1, steps=100)
    assert len(hist) == 1


# --- step_decay_lr: the contrast runner ---------------------------------------


def test_step_decay_lr_makes_progress():
    """The constant-then-drop runner still descends (the rate only shrinks at
    epoch boundaries, so early progress is at the full lr_init)."""
    x_final, hist = step_decay_lr(None, lambda a: 2.0 * a, 5.0, lr_init=0.1, steps=30)
    assert x_final < 5.0
    assert isinstance(hist, list) and hist and all(isinstance(p, float) for p in hist)


def test_step_decay_lr_fast_decay_converges_quickly():
    """every=1 + decay_factor=0.5: the rate halves every step, so the run
    converges to the bowl's floor within a couple of steps."""
    x_final, hist = step_decay_lr(None, lambda a: 2.0 * a, 5.0, lr_init=0.5,
                                  steps=50, every=1, decay_factor=0.5)
    assert abs(x_final) < 1e-2


def test_step_decay_lr_stops_early_at_gradient_tol():
    x_final, hist = step_decay_lr(None, lambda a: 2.0 * a, 0.0, lr_init=0.1, steps=50)
    assert len(hist) == 1
