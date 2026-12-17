"""K-means clustering: Lloyd's algorithm from scratch with k-means++ seeding.

The repo's first *unsupervised* runner — no labels, no loss to descend, just
assignments and centroids. It completes the tour the optimizers started: GD
descends a scalar bowl, Newton/L-BFGS/CB exploit curvature, Adam/AdaGrad/RMSProp
adapt step sizes per coordinate, softmax/logistic regression learn matrix
weights from labels — and k-means learns structure from *no* labels at all,
which is the simplest thing clustering can teach a portfolio reader.

Lloyd's algorithm: assign every point to its nearest centroid, recompute each
centroid as the mean of its assigned points, repeat until assignments stop
changing (or the budget runs out). k-means++ seeding picks the first centroid
uniformly, then each subsequent one with probability proportional to squared
distance from the nearest chosen centroid — the standard init that avoids the
bad local minima random seeding falls into.
"""
import numpy as np


def kmeans_plus_plus_init(X, k, rng):
    """k-means++ seeding: pick k centroids with distance-weighted probability.

    ``rng`` is a ``numpy.random.Generator`` so callers control reproducibility
    (the same seed gives the same init — the contract every other runner in
    this package honours via its ``seed`` parameter).
    """
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    first = rng.integers(n)
    centroids = [X[first].copy()]
    for _ in range(k - 1):
        # squared distance from each point to its nearest chosen centroid
        d2 = np.min(((X[:, None, :] - np.array(centroids)[None, :, :]) ** 2).sum(axis=2), axis=1)
        total = d2.sum()
        if total <= 0.0:
            # all points coincide with a centroid: pick any remaining point
            candidates = [i for i in range(n) if not any(np.array_equal(X[i], c) for c in centroids)]
            idx = candidates[rng.integers(len(candidates))] if candidates else rng.integers(n)
        else:
            probs = d2 / total
            idx = rng.choice(n, p=probs)
        centroids.append(X[idx].copy())
    return np.array(centroids)


def kmeans(X, k, max_iter=100, tol=1e-8, seed=None):
    """Lloyd's algorithm: assign -> recompute -> repeat until stable.

    ``X`` is ``(n_samples, n_features)``, ``k`` the number of clusters.
    ``seed`` controls the k-means++ init RNG (same seed -> same clustering).

    Stops when no point changes cluster (the fixed point), a centroid's
    assignment set becomes empty (re-seeded to the farthest point — the
    standard empty-cluster repair), or ``max_iter`` runs out.

    Returns ``(centroids, labels, history)`` where ``labels`` is the final
    assignment per sample and ``history`` is a list of ``(inertia, n_changed)``
    tuples — one per iteration *including* the start — so a test can pin both
    convergence (inertia decreasing to a fixed point) and the contract.
    """
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    rng = np.random.default_rng(seed)
    centroids = kmeans_plus_plus_init(X, k, rng)
    labels = np.zeros(n, dtype=int)
    history: list[tuple[float, int]] = []

    for _ in range(max_iter):
        # assign: nearest centroid per point (squared Euclidean)
        d2 = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
        new_labels = d2.argmin(axis=1)
        inertia = float(d2[np.arange(n), new_labels].sum())
        n_changed = int((new_labels != labels).sum()) if history else n
        history.append((inertia, n_changed))
        labels = new_labels
        if n_changed == 0 and len(history) > 1:
            break  # fixed point: assignments stable
        # recompute: centroid = mean of assigned points; empty clusters are
        # re-seeded to the farthest-assigned point (standard repair)
        for j in range(k):
            members = X[labels == j]
            if len(members) == 0:
                far = X[d2.max(axis=1).argmax()]
                centroids[j] = far.copy()
            else:
                centroids[j] = members.mean(axis=0)
    return centroids, labels, history
