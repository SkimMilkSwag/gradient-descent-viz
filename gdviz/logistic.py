"""Logistic regression: full-batch gradient descent on sigmoid cross-entropy.

The binary twin of :mod:`gdviz.softmax`: a weight vector ``w`` plus bias ``b``
trained on the logistic loss ``L = -mean_i [y_i log p_i + (1-y_i) log(1-p_i)]``
with ``p_i = sigmoid(w . x_i + b)``. Same philosophy as the rest of the repo —
no library, no line search, just the gradient and a step size — but for the
2-class case that every classification metric in ``tiny-ml-pipeline`` scores
against. The gradient is the classic logistic-residual form
``mean((p - y) x^T)`` for ``w`` and ``mean(p - y)`` for ``b``.

Unlike the scalar bowls in ``optim.py`` this operates on a *vector* of weights,
which makes it the natural bridge between the 1-D optimizers and the
matrix-weight softmax runner: same GD skeleton, one more dimension.
"""
import numpy as np


def sigmoid(z):
    """Element-wise logistic sigmoid, numerically stabilized.

    Uses the ``z >= 0`` branch directly and the ``exp(-z)`` form for negative
    ``z`` so neither overflow nor underflow can produce a NaN.
    """
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def logistic_gd(X, y, lr=0.1, steps=500, tol=1e-8, w0=None, b0=0.0):
    """Full-batch gradient descent on binary logistic loss.

    ``X`` is ``(n_samples, n_features)``, ``y`` 0/1 labels, ``w0``/``b0``
    optional initial weights/bias (default: zeros — the symmetric start that
    makes the convergence test meaningful).

    Each iteration computes ``p = sigmoid(X w + b)``, the residual
    ``r = p - y``, and steps ``w -= lr * mean(r x^T)``,
    ``b -= lr * mean(r)``. Stops when the gradient norm drops below ``tol``, a
    value goes non-finite, or the step budget runs out.

    Returns ``(w, b, history)`` where ``history`` is a list of
    ``(loss, grad_norm)`` tuples — one per iteration *including* the start —
    so a test can pin both the convergence (loss decreasing on separable data)
    and the contract (history length == steps when the budget binds).
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n, d = X.shape
    w = np.zeros(d) if w0 is None else np.array(w0, dtype=float).copy()
    b = float(b0)

    history: list[tuple[float, float]] = []
    for _ in range(steps):
        p = sigmoid(X @ w + b)
        pc = np.clip(p, 1e-15, 1.0 - 1e-15)
        loss = -float((y * np.log(pc) + (1 - y) * np.log(1 - pc)).mean())
        r = p - y
        gw = X.T @ r / n
        gb = float(r.mean())
        grad_norm = float(np.linalg.norm(gw) + abs(gb))
        history.append((loss, grad_norm))
        if grad_norm < tol or not (np.all(np.isfinite(gw)) and np.isfinite(gb)):
            break
        w = w - lr * gw
        b = b - lr * gb
    return w, b, history
