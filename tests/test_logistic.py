"""Logistic regression: binary logistic loss by full-batch GD."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np
import pytest
from gdviz.logistic import logistic_gd, sigmoid


def _separable_2class():
    """Two Gaussian blobs on opposite sides of the origin."""
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal([-2.0, 0.0], 0.5, (50, 2)),
                   rng.normal([2.0, 0.0], 0.5, (50, 2))])
    y = np.array([0] * 50 + [1] * 50)
    return X, y


def test_sigmoid_bounds_and_stability():
    """Sigmoid stays in (0, 1] and never NaNs on extreme logits.

    Note: sigmoid(1000) rounds to exactly 1.0 in float64 (the exp(-z) term is
    ~5e-434, below the subnormal floor), so the upper bound is inclusive —
    that IS the stability contract: finite output, no NaN, correct ordering.
    """
    z = np.array([1000.0, -1000.0, 0.0, 50.0, -50.0])
    s = sigmoid(z)
    assert np.all(np.isfinite(s))
    # sigmoid(-1000) underflows to exactly 0.0 in float64 (exp(-1000) ~ 5e-435,
    # below the subnormal floor) — so BOTH bounds are inclusive at the extremes;
    # that IS the stability contract: finite output, no NaN, correct ordering.
    assert np.all((s >= 0.0) & (s <= 1.0))
    assert abs(s[2] - 0.5) < 1e-12  # sigmoid(0) == 0.5
    assert s[0] > s[4]  # ordering preserved at the extremes


def test_logistic_gd_converges_on_separable_blobs():
    """On separable blobs the loss decreases and train accuracy reaches 1."""
    X, y = _separable_2class()
    w, b, hist = logistic_gd(X, y, lr=0.5, steps=500)
    assert hist[-1][0] < hist[0][0]
    preds = (X @ w + b >= 0).astype(int)
    assert (preds == y).mean() == 1.0


def test_logistic_gd_history_contract():
    """history is one (loss, grad_norm) tuple per iteration; length == steps
    when the budget binds (the check runs BEFORE the step)."""
    X, y = _separable_2class()
    w, b, hist = logistic_gd(X, y, lr=0.5, steps=5, tol=1e-30)
    assert len(hist) == 5
    for loss, grad_norm in hist:
        assert np.isfinite(loss) and np.isfinite(grad_norm)


def test_logistic_gd_stops_on_gradient_norm():
    """A tight tolerance stops the run early (grad norm below tol)."""
    X, y = _separable_2class()
    w, b, hist = logistic_gd(X, y, lr=0.5, steps=500, tol=1e-2)
    assert len(hist) < 500
    assert hist[-1][1] < 1e-2


def test_logistic_gd_custom_init():
    """w0/b0 override the zeros start."""
    X, y = _separable_2class()
    w, b, hist = logistic_gd(X, y, lr=0.5, steps=50, w0=np.array([0.1, -0.1]), b0=0.3)
    assert hist[0][0] > 0.0
    preds = (X @ w + b >= 0).astype(int)
    assert (preds == y).mean() >= 0.9


def test_logistic_gd_nonfinite_stops():
    """An absurd lr that blows up stops the run without crashing."""
    X, y = _separable_2class()
    w, b, hist = logistic_gd(X, y, lr=1e6, steps=50)
    assert len(hist) < 50


def test_logistic_gd_decision_boundary_sanity():
    """The learned boundary separates the blobs: a point near each blob's
    centre is classified correctly by the sign of w.x + b."""
    X, y = _separable_2class()
    w, b, hist = logistic_gd(X, y, lr=0.5, steps=500)
    c0 = X[y == 0].mean(axis=0)
    c1 = X[y == 1].mean(axis=0)
    assert (c0 @ w + b) < 0 < (c1 @ w + b)
