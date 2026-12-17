"""AdaGrad: per-coordinate accumulated squared gradients (Duchi et al. 2011).

The first adaptive method in this package — the predecessor of RMSProp and
Adam. Where RMSProp keeps an *exponential moving average* of squared
gradients (forgetting the past), AdaGrad accumulates them *forever*: every
coordinate's step is divided by the root of its total squared-gradient sum so
far. The accumulation makes the effective learning rate decay over time, which
is exactly what you want on sparse or ill-conditioned problems and exactly
what stalls a long run (the rate keeps shrinking toward zero).
"""
import numpy as np

ADAGRAD_DEFAULTS = {"lr": 0.1, "eps": 1e-8}


def adagrad_config(lr=None, eps=None):
    """Build a validated AdaGrad hyperparameter config dict.

    Same contract as :func:`gdviz.adam.adam_config` /
    :func:`gdviz.rmsprop.rmsprop_config`: partial overrides (``None`` entries
    fall back to :data:`ADAGRAD_DEFAULTS`), ``lr`` must be positive, ``eps``
    non-negative. Unknown keys are ignored by the runners; the two that matter
    are exactly :data:`ADAGRAD_DEFAULTS`.
    """
    cfg = dict(ADAGRAD_DEFAULTS)
    if lr is not None:
        cfg["lr"] = float(lr)
    if eps is not None:
        cfg["eps"] = float(eps)
    if cfg["lr"] <= 0.0:
        raise ValueError(f"adagrad lr must be positive (got {cfg['lr']})")
    if cfg["eps"] < 0.0:
        raise ValueError(f"adagrad eps must be non-negative (got {cfg['eps']})")
    return cfg


def adagrad_vec(f, df, x0, lr=0.1, steps=100, tol=1e-8, eps=1e-8, cfg=None):
    """Run AdaGrad on a differentiable vector objective.

    ``f`` is evaluated only for the caller's convenience (AdaGrad itself needs
    no function values); pass the real objective so the returned final state
    can be checked against it. Returns ``(x_final, history)`` — ``history``
    records x0 plus one point per accepted step.

    Each coordinate accumulates ``G_t += g^2`` and steps ``x -= lr * g /
    (sqrt(G_t) + eps)``: the per-coordinate normalization rescales steep axes
    down and flat axes up, so one global ``lr`` survives scale mismatches that
    blow fixed-step GD up. The difference from RMSProp is the accumulation —
    no decay factor, so the effective rate decays toward zero over a long run
    (the honest stall AdaGrad is known for; the tests pin it against
    ``rmsprop_vec`` on identical budgets).

    ``cfg`` is an optional hyperparameter config dict (see :func:`adagrad_config`):
    when given, its ``lr``/``eps`` entries override the keyword defaults — but
    explicit keywords still win over the dict, so a one-off sweep never has to
    mutate a shared config. Unknown keys are ignored.
    """
    if cfg is not None:
        lr = cfg.get("lr", lr)
        eps = cfg.get("eps", eps)
    x = np.atleast_1d(np.asarray(x0, dtype=float)).copy()
    G = np.zeros_like(x)  # accumulated squared gradients (never decays)
    history = [x.copy()]
    for _ in range(steps):
        g = np.asarray(df(x), dtype=float).ravel()
        if not np.all(np.isfinite(g)) or np.linalg.norm(g) < tol:
            break
        G = G + g * g
        x = x - lr * g / (np.sqrt(G) + eps)
        history.append(x.copy())
    return x, history


def adagrad(f, df, x0, lr=0.1, steps=50, tol=1e-8, eps=1e-8, cfg=None):
    """Scalar convenience wrapper around :func:`adagrad_vec` (x is a list of 1).

    Same contract as the other scalar optimizers in this package: returns
    ``(x_final, history)`` with history a list of floats. ``cfg`` behaves
    exactly as in :func:`adagrad_vec`.
    """
    x_final, hist = adagrad_vec(f, df, [x0], lr=lr, steps=steps, tol=tol,
                                eps=eps, cfg=cfg)
    return float(x_final[0]), [float(p[0]) for p in hist]
