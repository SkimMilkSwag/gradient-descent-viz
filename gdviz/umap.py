"""UMAP-style neighbor embedding: fuzzy simplicial sets + negative sampling.

The seventh unsupervised runner (after k-means, agglomerative, dbscan,
mean-shift, spectral, t-SNE) and the one that trades t-SNE's exact KL
objective for *fuzzy topology*: instead of matching probability distributions,
UMAP builds a fuzzy simplicial set in the input space (each point's
neighborhood becomes a membership function), matches it with a similar
structure in the embedding, and minimizes the cross-entropy between them by
gradient descent with negative sampling (repulsion from random negatives
instead of all-pairs — the O(n log n) trick that makes UMAP scale).

This implementation keeps the fuzzy-set idea but uses the full all-pairs
negative term (the portfolio sizes don't need negative sampling yet) and a
simple attractive/repulsive force pair instead of UMAP's exact loss:

- **attractive**: membership-weighted t-kernel pull — each point is drawn
  toward its fuzzy members with strength P_ij * num_ij (row-normalized
  membership times the heavy-tailed embedding kernel);
- **repulsive**: Q-weighted push — every pair repels with strength
  Q_ij * num_ij, the globally-normalized kernel (the negative-sampling
  stand-in: a bounded-mass push that keeps blobs from collapsing).

The result recovers cluster structure on well-separated blobs like t-SNE, with
a simpler gradient that's easier to test. The honest cost: no exact KL
objective, so the "loss" isn't comparable across runs — the contract is the
SEPARATION, not a number.
"""
import numpy as np


def umap(X, n_components=2, n_neighbors=10, lr=200.0, steps=600, seed=0):
    """UMAP-style fuzzy neighbor embedding.

    ``X`` is ``(n_samples, n_features)``, ``n_components`` the embedding
    dimension (default 2), ``n_neighbors`` the neighborhood size for the
    membership function (must be < n_samples), ``lr`` the descent step,
    ``steps`` the iteration budget, ``seed`` the init RNG.

    Returns ``(embedding, loss_history)`` where ``embedding`` is
    ``(n_samples, n_components)`` and ``loss_history`` is the per-iteration
    attractive-minus-repulsive force magnitude (the objective's trajectory —
    convergence and the contract are both testable from it).

    Raises ValueError on empty input or n_neighbors >= n_samples.
    """
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    if n == 0:
        raise ValueError("umap needs at least one sample")
    if n_neighbors >= n:
        raise ValueError(
            f"n_neighbors ({n_neighbors}) must be < n_samples ({n})"
        )

    # pairwise squared distances in the input space
    d2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2)
    np.fill_diagonal(d2, np.inf)

    # fuzzy membership matrix W: for each row i, its k = min(n_neighbors, n-1)
    # nearest neighbours get membership max(0, 1 - rank / (k + 1)) — a linear
    # decay from 1.0 (nearest) toward 0 by rank. This is the fuzzy simplicial
    # set's edge-weight stand-in: nearby points share strong membership, far
    # ones none. Symmetrized below (the standard UMAP recipe).
    W = np.zeros((n, n))
    for i in range(n):
        k = min(n_neighbors, n - 1)
        idx = np.argsort(d2[i])[:k]
        for rank, j in enumerate(idx):
            W[i, j] = max(0.0, 1.0 - rank / (k + 1.0))
    W = np.maximum(W, W.T)

    # Row-normalize the membership (the t-SNE P analogue): each point's pull
    # is a convex combination toward its members' positions, so a point with
    # many members is not yanked harder than one with few.
    P = W / W.sum(axis=1, keepdims=True)

    rng = np.random.default_rng(seed)
    Y = rng.normal(0, 1.0, (n, n_components)) * 1e-2

    loss_history: list[float] = []
    for _ in range(steps):
        # pairwise squared distances in the embedding space; the t-kernel
        # num = 1/(1 + d2) is heavy-tailed (far pairs barely interact — the
        # property that makes neighbor embeddings work at all).
        d2_emb = ((Y[:, None, :] - Y[None, :, :]) ** 2).sum(axis=2)
        num = 1.0 / (1.0 + d2_emb)
        np.fill_diagonal(num, 0.0)
        # Q: the globally-normalized kernel (the repulsive mass budget — total
        # repulsion is bounded at 1 no matter how the embedding spreads).
        Q = num / num.sum()

        # attractive force: membership-weighted pull toward fuzzy members;
        # repulsive force: Q-weighted push from every pair (the all-pairs
        # negative-sampling stand-in). Both carry the t-kernel num_ij, so the
        # force pair is (P_ij - Q_ij) * num_ij * (y_i - y_j) — the same shape
        # as the t-SNE gradient with a fuzzy membership in place of the
        # perplexity-matched Gaussian.
        att = P * num
        rep = Q * num
        grad = np.zeros_like(Y)
        for i in range(n):
            diff = (Y[i] - Y)  # (n, n_components)
            grad[i] = ((att[i] - rep[i])[:, None] * diff).sum(axis=0)

        Y -= lr * grad / max(n, 1)
        loss_history.append(float((att - rep).sum()))

    return Y, loss_history