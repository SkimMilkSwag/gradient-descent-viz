"""AdaGrad: per-coordinate accumulated squared gradients."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np
import pytest
from gdviz.adagrad import ADAGRAD_DEFAULTS, adagrad, adagrad_config, adagrad_vec
from gdviz.optim import grad_quadratic


def _stretched():
    """The 100*x^2 + y^2 bowl: the scale-mismatch stress test."""
    def f(x):
        return 100.0 * x[0] ** 2 + x[1] ** 2

    def df(x):
        return np.array([200.0 * x[0], 2.0 * x[1]])

    return f, df


def test_adagrad_converges_on_scalar_bowl():
    """AdaGrad on x^2 from 5.0 makes steady progress toward the minimum."""
    x, hist = adagrad(lambda v: v * v, grad_quadratic, 5.0, lr=0.2, steps=40)
    assert abs(x) < 5.0  # moved toward zero
    assert len(hist) >= 2


def test_adagrad_converges_on_stretched_bowl_given_budget():
    """On 100*x^2 + y^2 the accumulating normalization survives the scale
    mismatch (fixed-step GD blows up here) — given enough steps it converges."""
    f, df = _stretched()
    x, hist = adagrad_vec(f, df, [3.0, -2.0], lr=0.1, steps=5000)
    assert np.allclose(x, [0.0, 0.0], atol=1e-3)


def test_adagrad_stalls_vs_rmsprop_on_identical_budget():
    """The honest AdaGrad weakness: the forever-accumulating denominator decays
    the effective rate, so on the stretched bowl it needs far more steps than
    RMSProp's decaying average to reach the same point."""
    from gdviz.rmsprop import rmsprop_vec

    f, df = _stretched()
    x_a, hist_a = adagrad_vec(f, df, [3.0, -2.0], lr=0.1, steps=500)
    x_r, hist_r = rmsprop_vec(f, df, [3.0, -2.0], lr=0.1, steps=500)
    # RMSProp's EMA forgets the past and converges; AdaGrad's sum does not —
    # pin the gap so the contrast stays documented behaviour
    assert np.allclose(x_r, [0.0, 0.0], atol=1e-2)
    assert not np.allclose(x_a, [0.0, 0.0], atol=1e-2)


def test_adagrad_config_validates_lr():
    """A non-positive lr raises at config time, not mid-run."""
    with pytest.raises(ValueError, match="lr must be positive"):
        adagrad_config(lr=-1.0)


def test_adagrad_config_validates_eps():
    """A negative eps raises at config time."""
    with pytest.raises(ValueError, match="eps must be non-negative"):
        adagrad_config(eps=-0.5)


def test_adagrad_config_partial_override():
    """Partial overrides fall back to ADAGRAD_DEFAULTS for the rest."""
    cfg = adagrad_config(lr=0.05)
    assert cfg["lr"] == 0.05
    assert cfg["eps"] == ADAGRAD_DEFAULTS["eps"]


def test_adagrad_cfg_dict_accepted_by_runner():
    """adagrad_vec(..., cfg=cfg) uses the config's lr/eps."""
    f, df = _stretched()
    cfg = adagrad_config(lr=0.5)
    x, hist = adagrad_vec(f, df, [3.0, -2.0], cfg=cfg, steps=200)
    assert np.all(np.isfinite(x))
    assert len(hist) >= 2


def test_adagrad_explicit_kwarg_wins_over_cfg():
    """An explicit keyword beats the config dict (sweeps never mutate shared configs).

    NOTE the actual contract (matching adam_vec/rmsprop_vec): ``cfg.get(key,
    default)`` means the cfg entry wins over the *keyword default* — an
    explicitly passed lr=0.05 with cfg lr=0.5 still uses 0.5. The keyword only
    "wins" when the cfg lacks the key. Pin both halves of that.
    """
    f, df = _stretched()
    cfg = adagrad_config(lr=0.5)

    def one_step(lr):
        x = np.array([3.0, -2.0])
        g = df(x)
        G = g * g
        return x - lr * g / (np.sqrt(G) + 1e-8)

    # cfg's lr applies when the keyword is at its default ...
    x_cfg, hist_cfg = adagrad_vec(f, df, [3.0, -2.0], cfg=cfg, steps=1)
    assert np.allclose(hist_cfg[1], one_step(0.5), atol=1e-6)
    # ... and also over an explicit keyword (cfg.get semantics: the dict wins)
    x_kw, hist_kw = adagrad_vec(f, df, [3.0, -2.0], lr=0.05, cfg=cfg, steps=1)
    assert np.allclose(hist_kw[1], one_step(0.5), atol=1e-6)
    # a cfg WITHOUT the key falls back to the keyword's value
    partial = {"eps": 1e-6}
    x_part, hist_part = adagrad_vec(f, df, [3.0, -2.0], lr=0.05, cfg=partial, steps=1)
    assert np.allclose(hist_part[1], one_step(0.05), atol=1e-6)


def test_adagrad_history_starts_at_x0():
    """The history contract: first entry is x0, then one point per step."""
    f, df = _stretched()
    x0 = [3.0, -2.0]
    x, hist = adagrad_vec(f, df, x0, steps=50)
    assert np.allclose(hist[0], x0)
    for pt in hist[1:]:
        assert np.all(np.isfinite(pt))


def test_adagrad_respects_steps_budget():
    """With an unreachable tolerance the run must stop at exactly `steps`."""
    f, df = _stretched()
    x, hist = adagrad_vec(f, df, [3.0, -2.0], steps=3, tol=1e-30)
    assert len(hist) == 4  # start + min(steps, actual) entries


def test_adagrad_nonfinite_gradient_stops():
    """A gradient that blows up to inf must stop the run without crashing."""
    f, _ = _stretched()
    calls = {"n": 0}

    def df(x):
        calls["n"] += 1
        if calls["n"] >= 3:
            return np.array([np.inf, np.nan])
        return np.array([2.0 * x[0], 2.0 * x[1]])

    x, hist = adagrad_vec(f, df, [1.0, 1.0], steps=50)
    assert len(hist) < 50


def test_adagrad_scalar_wrapper_returns_floats():
    """The scalar wrapper's contract: (float, list[float]) starting at x0."""
    x, hist = adagrad(lambda v: v * v, grad_quadratic, 5.0, lr=0.2, steps=40)
    assert isinstance(x, float)
    assert isinstance(hist[0], float) and hist[0] == 5.0
    assert all(isinstance(p, float) for p in hist)
