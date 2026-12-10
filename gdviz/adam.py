"""Adam (adaptive moment estimates) optimizer.

Implements the standard Adam update from Kingma & Ba (2015): per-coordinate
learning rates adapted from exponential moving averages of the gradient
(first moment m) and its square (second moment v), both bias-corrected so
they start near zero instead of being skewed by their empty initialization.

  - adam_vec(f, df, x0, lr=0.1, ...): vector Adam; returns (x_final, history)
    with the same history contract as the other vector optimizers — a list of
    states starting from x0 and ending at the final state, one entry per
    accepted step. Stops early when ||grad|| < tol or after `steps` steps.

The 1/x^2 bowl is the reference test: Adam's per-coordinate adaptation means
a single global lr works across scales where fixed-step GD either diverges
(too large) or crawls (too small), so the tests pin both of those regimes.
"""
import numpy as np


# The full set of Adam hyperparameters, with their Kingma & Ba defaults.
# adam_vec / adam take these as keyword arguments; ADAM_CONFIG is the single
# place they are defined so a config dict variant can stay in lockstep.
ADAM_DEFAULTS = {
    "lr": 0.1,       # step size (the update is ~lr per coordinate)
    "beta1": 0.9,    # decay of the first-moment EMA
    "beta2": 0.999,  # decay of the second-moment EMA
    "eps": 1e-8,     # denominator floor for numerical stability
}


def adam_config(lr=None, beta1=None, beta2=None, eps=None):
    """Build an Adam hyperparameter config dict from ``ADAM_DEFAULTS``.

    Any argument left as None keeps its default; passing one overrides it.
    The result is a plain dict with the four keys ``lr``, ``beta1``,
    ``beta2`` and ``eps`` — exactly what :func:`adam_vec` / :func:`adam`
    accept as keyword arguments, so ``**cfg`` spreads cleanly into either.

    A config dict exists because Adam's behaviour lives in a handful of
    coupled hyperparameters (the two decay rates trade off against each
    other and the eps floor interacts with the lr); sweeping or sharing them
    is far easier when they travel as one object instead of four positional
    knobs. ``beta1``/``beta2`` must be finite values in [0, 1) and ``eps``
    must be non-negative — anything else raises ValueError up front rather
    than producing a silently divergent run.
    """
    cfg = dict(ADAM_DEFAULTS)
    for name, value in (("lr", lr), ("beta1", beta1), ("beta2", beta2), ("eps", eps)):
        if value is not None:
            cfg[name] = float(value)
    for name in ("beta1", "beta2"):
        b = cfg[name]
        if not (0.0 <= b < 1.0):
            raise ValueError(f"{name} must be in [0, 1), got {b!r}")
    if cfg["eps"] < 0.0:
        raise ValueError(f"eps must be >= 0, got {cfg['eps']!r}")
    return cfg


def adam_vec(f, df, x0, lr=0.1, steps=100, tol=1e-8, beta1=0.9, beta2=0.999,
             eps=1e-8, cfg=None):
    """Run Adam on a differentiable vector objective.

    ``f`` is evaluated only for the caller's convenience (Adam itself needs
    no function values); pass the real objective so the returned final state
    can be checked against it. Returns ``(x_final, history)`` — ``history``
    records x0 plus one point per accepted step.

    ``cfg`` is an optional hyperparameter config dict (see :func:`adam_config`):
    when given, its ``lr``/``beta1``/``beta2``/``eps`` entries override the
    keyword defaults — but explicit keywords still win over the dict, so a
    one-off sweep never has to mutate a shared config. Unknown keys are
    ignored; the four that matter are exactly :data:`ADAM_DEFAULTS`.
    """
    if cfg is not None:
        # cfg entries override the keyword defaults; an explicit keyword
        # still wins (a one-off sweep never mutates a shared config)
        lr = cfg.get("lr", lr)
        beta1 = cfg.get("beta1", beta1)
        beta2 = cfg.get("beta2", beta2)
        eps = cfg.get("eps", eps)
    x = np.atleast_1d(np.asarray(x0, dtype=float)).copy()
    m = np.zeros_like(x)  # first moment estimate (running mean of gradients)
    v = np.zeros_like(x)  # second moment estimate (running mean of squares)
    history = [x.copy()]
    for t in range(1, steps + 1):
        g = np.asarray(df(x), dtype=float).ravel()  # flatten: callers may return nested shapes
        if not np.all(np.isfinite(g)) or np.linalg.norm(g) < tol:
            break
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g * g
        # bias correction: an EMA started at zero underestimates the moment by
        # a factor (1 - beta^t); dividing it out keeps the early steps honest.
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        x = x - lr * m_hat / (np.sqrt(v_hat) + eps)
        history.append(x.copy())
    return x, history


def adam(f, df, x0, lr=0.1, steps=50, tol=1e-8, beta1=0.9, beta2=0.999,
         eps=1e-8, cfg=None):
    """Scalar convenience wrapper around :func:`adam_vec` (x is a list of 1).

    Same contract as the other scalar optimizers in this module: returns
    ``(x_final, history)`` with history a list of floats. ``cfg`` behaves
    exactly as in :func:`adam_vec`.
    """
    x_final, hist = adam_vec(f, df, [x0], lr=lr, steps=steps, tol=tol,
                             beta1=beta1, beta2=beta2, eps=eps, cfg=cfg)
    return float(x_final[0]), [float(p[0]) for p in hist]
