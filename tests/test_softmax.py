"""Softmax regression: multinomial logistic loss by full-batch GD."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np
import pytest
from gdviz.softmax import softmax, softmax_gd


def _separable_3class():
    """Three Gaussian blobs — the standard separable multi-class setup."""
    rng = np.random.default_rng(0)
    X = np.vstack([
        rng.normal([-3.0, 0.0], 0.5, (40, 2)),
        rng.normal([0.0, 3.0], 0.5, (40, 2)),
        rng.normal([3.0, 0.0], 0.5, (40, 2)),
    ])
    y = np.array([0] * 40 + [1] * 40 + [2] * 40)
    return X, y


def test_softmax_rows_sum_to_one():
    """Every softmax row is a probability distribution."""
    z = np.random.default_rng(1).normal(size=(5, 3))
    P = softmax(z)
    assert np.allclose(P.sum(axis=1), 1.0)
    assert np.all(P >= 0.0)


def test_softmax_numerically_stable():
    """Huge logits don't overflow: max-subtraction keeps it finite."""
    z = np.array([[1000.0, 1001.0], [-1000.0, -999.0]])
    P = softmax(z)
    assert np.all(np.isfinite(P))
    assert np.allclose(P.sum(axis=1), 1.0)


def test_softmax_gd_converges_on_separable_problem():
    """On separable blobs the loss decreases and train accuracy reaches 1."""
    X, y = _separable_3class()
    W, b, hist = softmax_gd(X, y, n_classes=3, lr=0.5, steps=500)
    assert hist[-1][0] < hist[0][0]  # loss decreased
    preds = (X @ W.T + b).argmax(axis=1)
    assert (preds == y).mean() == 1.0


def test_softmax_gd_history_contract():
    """history is one (loss, grad_norm) tuple per iteration, starting at the
    zero-weight start — length == steps when the budget binds (the check runs
    BEFORE the step, so the final iteration's record is the last entry)."""
    X, y = _separable_3class()
    W, b, hist = softmax_gd(X, y, n_classes=3, lr=0.5, steps=5, tol=1e-30)
    assert len(hist) == 5  # budget binds: exactly `steps` records
    for loss, grad_norm in hist:
        assert np.isfinite(loss) and np.isfinite(grad_norm)


def test_softmax_gd_stops_on_gradient_norm():
    """A tight tolerance stops the run early (grad norm below tol)."""
    X, y = _separable_3class()
    W, b, hist = softmax_gd(X, y, n_classes=3, lr=0.5, steps=500, tol=1e-2)
    assert len(hist) < 500
    assert hist[-1][1] < 1e-2


def test_softmax_gd_custom_init():
    """W0/b0 override the zeros start."""
    X, y = _separable_3class()
    W0 = np.zeros((3, 2)) + 0.1
    b0 = np.zeros(3) + 0.2
    W, b, hist = softmax_gd(X, y, n_classes=3, lr=0.5, steps=50, W0=W0, b0=b0)
    assert hist[0][0] > 0.0  # non-zero start has non-zero loss
    preds = (X @ W.T + b).argmax(axis=1)
    assert (preds == y).mean() >= 0.9


def test_softmax_gd_nonfinite_stops():
    """An absurd lr that blows up stops the run without crashing."""
    X, y = _separable_3class()
    W, b, hist = softmax_gd(X, y, n_classes=3, lr=1e6, steps=50)
    assert len(hist) < 50  # diverged and stopped early
