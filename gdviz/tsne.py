"""t-SNE-style neighbor embedding: probabilistic neighborhoods + KL descent.

The sixth unsupervised runner (after k-means, agglomerative, dbscan,
mean-shift, spectral) and the one that answers a different question: not
"which groups exist" but "how do the groups LOOK in 2D". t-SNE converts each
point's neighborhood into a probability distribution (Gaussian kernel over
distances, bandwidth set by perplexity), builds the same distribution over the
LOW-DIMENSIONAL embedding, and minimizes the KL divergence between them by
gradient descent. Neighbors stay neighbors; non-neighbors get pushed apart —
which is why it recovers cluster structure that linear methods (PCA) and
distance methods (k-means) both miss on curved manifolds.

The honest cost: it's O(n^2) per iteration with a big constant (the KL
gradient), so this implementation targets the portfolio sizes (n <= a few
hundred) — documented as such. The gradient is the standard t-SNE form:
``4 * sum_j (p_ij - q_ij) * q_ij * (y_i - y_j)`` scaled by the embedding's
inverse-variance factor; momentum + annealing are omitted (the classic 2008
paper's tricks) in favour of plain gradient descent with a learning rate —
simpler to test, and the cluster-separation contract still holds on blobs.
"""
import numpy as np


def tsne(X, n_components=2, perplexity=30.0, lr=200.0, steps=1000, seed=0):
    """t-SNE-style probabilistic neighbor embedding.

    ``X`` is ``(n_samples, n_features)``, ``n_components`` the embedding
    dimension (default 2), ``perplexity`` the effective neighborhood size
    (the Gaussian bandwidth knob — must be < n_samples / 3), ``lr`` the
    gradient-descent step, ``steps`` the iteration budget, ``seed`` the init
    RNG for reproducibility.

    Returns ``(embedding, kl_history)`` where ``embedding`` is
    ``(n_samples, n_components)`` and ``kl_history`` is the per-iteration KL
    divergence (the objective's trajectory — convergence and the contract are
    both testable from it).

    Raises ValueError on empty input or perplexity >= n_samples / 3 (the
    neighborhood would contain everything — the standard guard).
    """
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    if n == 0:
        raise ValueError("tsne needs at least one sample")
    if perplexity >= n / 3.0:
        raise ValueError(
            f"perplexity ({perplexity}) must be < n_samples / 3 ({n / 3.0:.1f})"
        )

    # pairwise squared distances in the input space
    d2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2)

    # conditional probabilities p_{j|i} via binary search on the Gaussian
    # bandwidth sigma_i so that the perplexity of each row matches the target
    P = _affinities(d2, perplexity)
    # symmetrize (the standard t-SNE recipe): P_ij = (p_{j|i} + p_{i|j}) / 2.
    # NOTE: no /n here — the row sums stay ~1 so the gradient's (p - q) term
    # carries P's neighborhood structure at full strength. Dividing by 2n as
    # well would shrink every entry to ~1/n and kill the gradient signal
    # against the uniformly-spread Q.
    P = (P + P.T) / 2.0
    np.fill_diagonal(P, 0.0)

    rng = np.random.default_rng(seed)
    Y = rng.normal(0, 1.0, (n, n_components)) * 1e-2  # small random init at a scale where the t-kernel gradient is alive

    kl_history: list[float] = []
    for _ in range(steps):
        # q_ij: t-kernel (heavy tails — the point of t-SNE over vanilla SNE)
        d2_emb = ((Y[:, None, :] - Y[None, :, :]) ** 2).sum(axis=2)
        num = 1.0 / (1.0 + d2_emb)
        np.fill_diagonal(num, 0.0)
        Q = num / num.sum()

        # KL(P || Q) gradient: 4 * sum_j (p_ij - q_ij) * num_ij * (y_i - y_j)
        # — the derivative of the t-kernel uses the RAW kernel num_ij, not the
        # globally-normalized Q (the difference is the factor of n that makes
        # the gradient alive at all; van der Maaten's reference code does the
        # same).
        pq = P - Q
        grad = np.zeros_like(Y)
        for i in range(n):
            diff = (Y[i] - Y)  # (n, n_components)
            w = (pq[i] * num[i])[:, None] * diff
            grad[i] = 4.0 * w.sum(axis=0)

        Y -= lr * grad / max(n, 1)
        kl_history.append(float((P * np.log(np.maximum(P, 1e-12) / np.maximum(Q, 1e-12))).sum()))

    return Y, kl_history


def _affinities(d2, perplexity):
    """Row-conditional Gaussian affinities with per-row bandwidth search.

    Binary-searches each row's sigma so the Shannon entropy of the row's
    normalized affinities equals log(perplexity) — the standard t-SNE
    perplexity-matching step.
    """
    n = d2.shape[0]
    P = np.zeros((n, n))
    target = np.log(perplexity)
    for i in range(n):
        lo, hi = 1e-10, 1e4
        for _ in range(64):  # bisection on sigma
            mid = (lo + hi) / 2.0
            affinities = np.exp(-d2[i] / (2.0 * mid * mid))
            affinities[i] = 0.0  # no self-affinity in the row
            s = affinities.sum()
            if s <= 0:
                lo = mid
                continue
            probs = affinities / s
            entropy = -float((probs * np.log(np.maximum(probs, 1e-12))).sum())
            if entropy > target:
                hi = mid  # too spread -> sharpen (smaller sigma)
            else:
                lo = mid  # too peaked -> spread (larger sigma)
        sigma = (lo + hi) / 2.0
        affinities = np.exp(-d2[i] / (2.0 * sigma * sigma))
        affinities[i] = 0.0
        P[i] = affinities / affinities.sum()
    return P
