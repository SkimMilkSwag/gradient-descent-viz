"""DBSCAN-style density clustering: core/border/noise from scratch.

The third unsupervised runner (after k-means and agglomerative) and the one
that handles what the other two can't: clusters of *arbitrary shape* and
outliers that belong to no cluster. Density-based logic:

* a point is **core** if at least ``min_samples`` points lie within ``eps``
  of it (itself included);
* clusters grow by density-reachability from core points — a border point is
  one reachable from a core but not core itself;
* points reachable from no core are **noise** (label -1).

Unlike k-means it needs no k and no centroid init; unlike agglomerative it
needs no merge order. The only knobs are ``eps`` (neighbourhood radius) and
``min_samples`` (density threshold) — which is exactly why the tests pin the
core/border/noise classification rather than a distance metric.
"""
import numpy as np


def dbscan(X, eps=0.5, min_samples=5):
    """Density clustering: core points seed clusters, borders join, rest is noise.

    ``X`` is ``(n_samples, n_features)``, ``eps`` the neighbourhood radius,
    ``min_samples`` the core-point density threshold (a point with
    ``min_samples`` neighbours within ``eps``, itself included, is core).

    Returns ``(labels, roles)`` where ``labels[i]`` is the cluster id of point
    i (-1 for noise) and ``roles[i]`` is ``"core"``, ``"border"``, or
    ``"noise"`` — the classification a textbook DBSCAN diagram shows. Cluster
    ids are ordered by first appearance (stable, testable numbering).

    Raises ValueError on empty input or ``min_samples < 1``.
    """
    X = np.asarray(X, dtype=float)
    if X.shape[0] == 0:
        raise ValueError("dbscan needs at least one sample")
    if min_samples < 1:
        raise ValueError(f"min_samples must be >= 1 (got {min_samples})")

    n = X.shape[0]
    # neighbourhood counts (squared Euclidean <= eps^2)
    d2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2)
    neighbours = (d2 <= eps * eps).sum(axis=1)  # includes self
    is_core = neighbours >= min_samples

    labels = np.full(n, -2, dtype=int)  # -2 = unvisited
    roles = np.array(["noise"] * n, dtype=object)
    cluster_id = -1

    for i in range(n):
        if labels[i] != -2:
            continue  # already assigned
        if not is_core[i]:
            roles[i] = "border" if _has_core_neighbour(d2, eps, i, is_core) else "noise"
            labels[i] = -1 if roles[i] == "noise" else labels[i]
            continue
        # core point: seed a new cluster and grow it by density reachability
        cluster_id += 1
        labels[i] = cluster_id
        roles[i] = "core"
        queue = [j for j in range(n) if d2[i, j] <= eps * eps]
        while queue:
            j = queue.pop()
            if labels[j] == -1:
                labels[j] = cluster_id  # border point joins the cluster
                roles[j] = "border"
            elif labels[j] == -2:
                labels[j] = cluster_id
                if is_core[j]:
                    roles[j] = "core"
                    queue.extend(k for k in range(n) if d2[j, k] <= eps * eps)
                else:
                    roles[j] = "border"
    return labels, roles


def _has_core_neighbour(d2, eps, i, is_core):
    """True when point i has at least one core point within eps (border test)."""
    near = np.where(d2[i] <= eps * eps)[0]
    return bool(np.any(is_core[near]))
