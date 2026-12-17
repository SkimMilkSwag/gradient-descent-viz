"""Spectral clustering: affinity-graph Laplacian embedding + k-means.

The fifth unsupervised runner (after k-means, agglomerative, dbscan,
mean-shift) and the one that handles what none of them can: clusters joined by
a *thin bridge* — the two-moons shape, a ring around a center point, any
non-convex geometry k-means' straight-line distances cut through. Spectral
clustering reads the graph structure instead:

1. build an affinity graph (RBF kernel on pairwise distances, gamma-knife
   threshold for sparsity);
2. compute the normalized Laplacian's smallest eigenvectors (the embedding —
   each point becomes a vector of its eigenvector coordinates);
3. run k-means on the embedding.

The eigenvectors encode *connectivity*: points in the same connected region
get similar embeddings even when their raw coordinates are far apart, which is
exactly what k-means-on-raw-coordinates gets wrong on two moons. The cost is
the eigendecomposition (O(n^3) dense) — fine for the portfolio sizes this repo
targets, and the reason ``n_samples`` is documented as the constraint.
"""
import numpy as np


def spectral(X, n_clusters=2, gamma=None, k_gamma=7.0, max_iter=100):
    """Spectral clustering: Laplacian eigenvector embedding + k-means.

    ``X`` is ``(n_samples, n_features)``, ``n_clusters`` the target cluster
    count, ``gamma`` the RBF kernel width (default: the median pairwise
    distance — the standard heuristic), ``k_gamma`` the gamma multiplier for
    the sparsifying threshold (edges with affinity below ``exp(-k_gamma)`` are
    dropped — the Ng-Jordan-Weiss recipe), ``max_iter`` the k-means budget on
    the embedding.

    Returns ``(labels, embedding)`` where ``labels[i]`` is the cluster id of
    point i (0..n_clusters-1, ordered by first appearance) and ``embedding``
    is the ``(n_samples, n_clusters)`` eigenvector-coordinate matrix the
    k-means ran on — returned so a test can pin the embedding contract
    (shape, finiteness) directly.

    Raises ValueError on empty input or fewer samples than clusters.
    """
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    if n == 0:
        raise ValueError("spectral needs at least one sample")
    if n_clusters > n:
        raise ValueError(f"n_clusters ({n_clusters}) exceeds n_samples ({n})")

    # pairwise squared distances -> RBF affinity W = exp(-d^2 / (2*gamma^2))
    d2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2)
    if gamma is None:
        # median heuristic: the standard bandwidth choice for RBF kernels
        offdiag = d2[np.triu_indices(n, k=1)]
        gamma = float(np.median(offdiag)) if len(offdiag) else 1.0
        if gamma <= 0.0:
            gamma = 1.0
    W = np.exp(-d2 / (2.0 * gamma * gamma))

    # sparsify: drop edges below the gamma-knife threshold (Ng-Jordan-Weiss)
    threshold = np.exp(-k_gamma)
    W[W < threshold] = 0.0
    np.fill_diagonal(W, 0.0)  # no self-loops in the affinity graph

    # normalized Laplacian L = I - D^{-1/2} W D^{-1/2}; its smallest
    # eigenvectors are the embedding coordinates
    deg = W.sum(axis=1)
    deg_safe = np.where(deg > 0, deg, 1.0)
    d_inv_sqrt = 1.0 / np.sqrt(deg_safe)
    L = np.eye(n) - (d_inv_sqrt[:, None] * W * d_inv_sqrt[None, :])

    # smallest n_clusters eigenvectors (eigh returns ascending eigenvalues)
    eigvals, eigvecs = np.linalg.eigh(L)
    embedding = eigvecs[:, :n_clusters].copy()

    # k-means on the embedding (rows normalized to unit norm first — the
    # standard spectral recipe that makes the clusters scale-invariant)
    norms = np.linalg.norm(embedding, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    embedding_normed = embedding / norms

    from .kmeans import kmeans as _kmeans

    rng = np.random.default_rng(0)
    centroids = _kmeans(embedding_normed, n_clusters, max_iter=max_iter, seed=0)[0]
    # assign each point to its nearest centroid (the k-means labels are
    # re-derived here so the ordering contract is ours, not sklearn's)
    d2_emb = ((embedding_normed[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    labels = d2_emb.argmin(axis=1).astype(int)

    # reorder by first appearance (stable numbering contract)
    seen: dict[int, int] = {}
    for i in range(n):
        cid = labels[i]
        if cid not in seen:
            seen[cid] = len(seen)
        labels[i] = seen[cid]
    return labels, embedding
