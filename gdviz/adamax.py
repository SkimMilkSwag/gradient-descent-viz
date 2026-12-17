"""Adamax: the max-based second moment from Kingma & Ba's Adam paper.

The alternative head of the Adam algorithm: instead of an EMA of squared
gradients (``v = beta2*v + (1-beta2)*g^2``, square-rooted for the step),
Adamax tracks ``u = max(beta2*u, |g|)`` — the exponentially weighted *maximum*
absolute gradient. The max is more stable than the EMA under sparse or huge
gradients (a single outlier cannot inflate an average the way it inflates a
sum of squares), which is why Kingma & Ba offered it as the fallback for
noisy objectives. Same first-moment momentum and bias correction as Adam; only
the denominator differs.
"""
import numpy as np

ADAMAX_DEFAULTS = {"lr": 0.1, "beta1": 0.9, "beta2": 0.999, "eps": 1e-8}


def adamax_config(lr=None, beta1=None, beta2=None, eps=None):
    """Build a validated Adamax hyperparameter config dict.

    Same contract as :func:`gdviz.adam.adam_config` /
    :func:`gdviz.rmsprop.rmsprop_config`: partial overrides (``None`` entries
    fall back to :data:`ADAMAX_DEFAULTS`), ``lr`` positive, decay rates in
    [0, 1), ``eps`` non-negative. Unknown keys are ignored by the runners; the
    four that matter are exactly :data:`ADAMAX_DEFAULTS`.
    """
    cfg = dict(ADAMAX_DEFAULTS)
    if lr is not None:
        cfg["lr"] = float(lr)
    if beta1 is not None:
        cfg["beta1"] = float(beta1)
    if beta2 is not None:
        cfg["beta2"] = float(beta2)
    if eps is not None:
        cfg["eps"] = float(eps)
    if cfg["lr"] <= 0.0:
        raise ValueError(f"adamax lr must be positive (got {cfg['lr']})")
    for name in ("beta1", "beta2"):
        if not 0.0 <= cfg[name] < 1.0:
            raise ValueError(f"adamax {name} must be in [0, 1) (got {cfg[name]})")
    if cfg["eps"] < 0.0:
        raise ValueError(f"adamax eps must be non-negative (got {cfg['eps']})")
    return cfg


def adamax_vec(f, df, x0, lr=0.1, steps=100, tol=1e-8, beta1=0.9, beta2=0.999,
               eps=1e-8, cfg=None):
    """Run Adamax on a differentiable vector objective.

    ``f`` is evaluated only for the caller's convenience (Adamax itself needs
    no function values); pass the real objective so the returned final state
    can be checked against it. Returns ``(x_final, history)`` — ``history``
    records x0 plus one point per accepted step.

    Each iteration: momentum EMA ``m = beta1*m + (1-beta1)*g`` (bias-corrected
    like Adam), then the max-based denominator ``u = max(beta2*u, |g|)`` and
    the step ``x -= lr * m_hat / (u + eps)``. The max makes the denominator
    immune to a single huge gradient inflating the average — the stability
    argument from Kingma & Ba's paper for sparse/noisy objectives.

    ``cfg`` is an optional hyperparameter config dict (see :func:`adamax_config`):
    when given, its entries override the keyword defaults — but explicit
    keywords still win over the dict, so a one-off sweep never has to mutate a
    shared config. Unknown keys are ignored.
    """
    if cfg is not None:
        lr = cfg.get("lr", lr)
        beta1 = cfg.get("beta1", beta1)
        beta2 = cfg.get("beta2", beta2)
        eps = cfg.get("eps", eps)
    x = np.atleast_1d(np.asarray(x0, dtype=float)).copy()
    m = np.zeros_like(x)   # first moment estimate (running mean of gradients)
    u = np.zeros_like(x)   # max-based second moment (weighted max of |g|)
    history = [x.copy()]
    for t in range(1, steps + 1):
        g = np.asarray(df(x), dtype=float).ravel()
        if not np.all(np.isfinite(g)) or np.linalg.norm(g) < tol:
            break
        m = beta1 * m + (1 - beta1) * g
        u = np.maximum(beta2 * u, np.abs(g))
        m_hat = m / (1 - beta1 ** t)  # bias correction, same as Adam
        x = x - lr * m_hat / (u + eps)
        history.append(x.copy())
    return x, history


def adamax(f, df, x0, lr=0.1, steps=50, tol=1e-8, beta1=0.9, beta2=0.999,
           eps=1e-8, cfg=None):
    """Scalar convenience wrapper around :func:`adamax_vec` (x is a list of 1).

    Same contract as the other scalar optimizers in this package: returns
    ``(x_final, history)`` with history a list of floats. ``cfg`` behaves
    exactly as in :func:`adamax_vec`.
    """
    x_final, hist = adamax_vec(f, df, [x0], lr=lr, steps=steps, tol=tol,
                               beta1=beta1, beta2=beta2, eps=eps, cfg=cfg)
    return float(x_final[0]), [float(p[0]) for p in hist]
