"""Softmax regression: full-batch gradient descent on multinomial logistic loss.

The repo's optimizers all minimize a scalar objective over a vector of real
numbers. Softmax regression is the natural next step: a *matrix* of weights
``W`` (one row per class) plus a bias ``b``, trained on the cross-entropy of
the softmax output. It is the simplest multi-class model that shares the repo's
philosophy — no library, no line search, just the gradient and a step size —
and it makes the scalar-vs-matrix contrast concrete: everything here is one
``np.dot`` and one softmax away from the 1-D bowls in ``optim.py``.

The loss is the mean cross-entropy over samples:
``L = -mean_i log softmax(W x_i + b)[y_i]``, and its gradient with respect to
``W`` is ``mean_i (p_i - onehot(y_i)) x_i^T`` (the classic softmax-regression
gradient — the residual ``p - y`` outer-producted with the inputs).
"""
import numpy as np


def softmax(z):
    """Row-wise softmax of a 2-D array (numerically stabilized).

    Subtracts each row's max before exponentiating so large logits don't
    overflow; rows sum to 1.0 up to float error.
    """
    z = np.asarray(z, dtype=float)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def softmax_gd(X, y, n_classes, lr=0.1, steps=500, tol=1e-8, W0=None, b0=None):
    """Full-batch gradient descent on multinomial logistic loss.

    ``X`` is ``(n_samples, n_features)``, ``y`` integer labels in
    ``[0, n_classes)``, ``W0``/``b0`` optional initial weights/bias (default:
    zeros — the symmetric start that makes the convergence test meaningful).

    Each iteration computes ``P = softmax(X W^T + b)``, the residual
    ``R = P - onehot(y)``, and steps ``W -= lr * mean(R^T X)``,
    ``b -= lr * mean(R.sum(axis=0))``. Stops when the gradient norm drops
    below ``tol``, a value goes non-finite, or the step budget runs out.

    Returns ``(W, b, history)`` where ``history`` is a list of
    ``(loss, grad_norm)`` tuples — one per iteration *including* the start —
    so a test can pin both the convergence (loss decreasing toward the
    separable-problem optimum) and the contract (history length == steps+1
    when the budget is the binding constraint).
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    n, d = X.shape
    W = np.zeros((n_classes, d)) if W0 is None else np.array(W0, dtype=float).copy()
    b = np.zeros(n_classes) if b0 is None else np.array(b0, dtype=float).copy()

    onehot = np.zeros((n, n_classes))
    onehot[np.arange(n), y] = 1.0

    history: list[tuple[float, float]] = []
    for _ in range(steps):
        logits = X @ W.T + b
        P = softmax(logits)
        loss = -float(np.log(np.clip(P[np.arange(n), y], 1e-15, 1.0)).mean())
        R = P - onehot
        gW = R.T @ X / n
        gb = R.sum(axis=0) / n
        grad_norm = float(np.linalg.norm(gW) + np.linalg.norm(gb))
        history.append((loss, grad_norm))
        if grad_norm < tol or not (np.all(np.isfinite(gW)) and np.all(np.isfinite(gb))):
            break
        W = W - lr * gW
        b = b - lr * gb
    return W, b, history
