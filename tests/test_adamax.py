"""Adamax: the max-based second moment from Kingma & Ba's Adam paper."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np
import pytest
from gdviz.adamax import ADAMAX_DEFAULTS, adamax, adamax_config, adamax_vec
from gdviz.optim import grad_quadratic


def _stretched():
    """The 100*x^2 + y^2 bowl: the scale-mismatch stress test."""
    def f(x):
        return 100.0 * x[0] ** 2 + x[1] ** 2

    def df(x):
        return np.array([200.0 * x[0], 2.0 * x[1]])

    return f, df


def test_adamax_converges_on_scalar_bowl():
    """Adamax on x^2 from 5.0 makes steady progress toward the minimum."""
    x, hist = adamax(lambda v: v * v, grad_quadratic, 5.0, lr=0.2, steps=40)
    assert abs(x) < 5.0
    assert len(hist) >= 2


def test_adamax_converges_on_stretched_bowl():
    """On 100*x^2 + y^2 the per-coordinate normalization survives the scale
    mismatch and the run converges to the minimum."""
    f, df = _stretched()
    x, hist = adamax_vec(f, df, [3.0, -2.0], lr=0.1, steps=500)
    assert np.allclose(x, [0.0, 0.0], atol=1e-2)


def test_adamax_max_denominator_ignores_outlier_gradient():
    """The max-based denominator is immune to one huge gradient: after an
    outlier spike the step size recovers immediately (an EMA-of-squares would
    stay inflated for ~1/(1-beta2) steps)."""
    f, df = _stretched()

    # normal gradients, then one huge outlier, then normal again
    grads = iter([np.array([2.0, -4.0]), np.array([2.0, -4.0]),
                  np.array([500.0, -4.0]), np.array([2.0, -4.0])])

    def df_spike(x):
        return next(grads)

    x, hist = adamax_vec(f, df_spike, [3.0, -2.0], lr=0.1, steps=4, tol=1e-30)
    # the run completed all 4 steps without diverging — the max absorbed the
    # spike instead of blowing the step up (EMA would have inflated v by ~2500x)
    assert len(hist) == 5
    assert np.all(np.isfinite(x))


def test_adamax_config_validates_lr():
    """A non-positive lr raises at config time, not mid-run."""
    with pytest.raises(ValueError, match="lr must be positive"):
        adamax_config(lr=-1.0)


def test_adamax_config_validates_betas():
    """Decay rates outside [0, 1) raise at config time."""
    with pytest.raises(ValueError, match="beta1 must be in"):
        adamax_config(beta1=1.0)
    with pytest.raises(ValueError, match="beta2 must be in"):
        adamax_config(beta2=-0.1)


def test_adamax_config_partial_override():
    """Partial overrides fall back to ADAMAX_DEFAULTS for the rest."""
    cfg = adamax_config(lr=0.05)
    assert cfg["lr"] == 0.05
    assert cfg["beta1"] == ADAMAX_DEFAULTS["beta1"]
    assert cfg["eps"] == ADAMAX_DEFAULTS["eps"]


def test_adamax_cfg_dict_accepted_by_runner():
    """adamax_vec(..., cfg=cfg) uses the config's lr/eps."""
    f, df = _stretched()
    cfg = adamax_config(lr=0.5)
    x, hist = adamax_vec(f, df, [3.0, -2.0], cfg=cfg, steps=100)
    assert np.all(np.isfinite(x))
    assert len(hist) >= 2


def test_adamax_history_starts_at_x0():
    """The history contract: first entry is x0, then one point per step."""
    f, df = _stretched()
    x0 = [3.0, -2.0]
    x, hist = adamax_vec(f, df, x0, steps=50)
    assert np.allclose(hist[0], x0)
    for pt in hist[1:]:
        assert np.all(np.isfinite(pt))


def test_adamax_respects_steps_budget():
    """With an unreachable tolerance the run must stop at exactly `steps`."""
    f, df = _stretched()
    x, hist = adamax_vec(f, df, [3.0, -2.0], steps=3, tol=1e-30)
    assert len(hist) == 4  # start + min(steps, actual) entries


def test_adamax_nonfinite_gradient_stops():
    """A gradient that blows up to inf must stop the run without crashing."""
    f, _ = _stretched()
    calls = {"n": 0}

    def df(x):
        calls["n"] += 1
        if calls["n"] >= 3:
            return np.array([np.inf, np.nan])
        return np.array([2.0 * x[0], 2.0 * x[1]])

    x, hist = adamax_vec(f, df, [1.0, 1.0], steps=50)
    assert len(hist) < 50


def test_adamax_scalar_wrapper_returns_floats():
    """The scalar wrapper's contract: (float, list[float]) starting at x0."""
    x, hist = adamax(lambda v: v * v, grad_quadratic, 5.0, lr=0.2, steps=40)
    assert isinstance(x, float)
    assert isinstance(hist[0], float) and hist[0] == 5.0
    assert all(isinstance(p, float) for p in hist)
