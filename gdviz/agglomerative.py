"""Hierarchical agglomerative clustering: bottom-up merges from scratch.

The unsupervised sibling of :mod:`gdviz.kmeans` — same "find structure without
labels" job, different algorithm family. Instead of iterating assignments
against centroids, agglomerative clustering starts with every point as its own
cluster and repeatedly merges the two closest clusters until ``k`` remain (or
``n_clusters`` is None and it stops at one cluster). The linkage rule decides
what "closest" means:

* ``single``   — min distance between any two points across clusters (chains
                 through dense bridges; sensitive to outliers);
* ``complete`` — max distance (compact, round clusters; breaks chains);
* ``average``  — mean distance (the compromise; the default).

The merge sequence is the dendrogram: each merge records ``(cluster_a,
cluster_b, distance)`` so a test can pin the merge order and a plot can draw
the tree. Distance is squared Euclidean throughout (monotone in Euclidean, so
the merge ORDER is identical — only the reported distances differ).
"""
import numpy as np


def agglomerative(X, n_clusters=2, linkage="average"):
    """Bottom-up agglomerative clustering with single/complete/average linkage.

    ``X`` is ``(n_samples, n_features)``, ``n_clusters`` the target cluster
    count (None -> merge down to one cluster), ``linkage`` one of
    ``"single"``, ``"complete"``, ``"average"``.

    Returns ``(labels, merges)`` where ``labels`` is the final cluster id per
    sample (0..n_clusters-1, ordered by first appearance) and ``merges`` is
    the list of ``(i, j, distance)`` tuples in merge order — i and j are the
    *original* point indices merged at each step (the dendrogram's edges).

    Raises ValueError on an unknown linkage mode or empty input.
    """
    X = np.asarray(X, dtype=float)
    if X.shape[0] == 0:
        raise ValueError("agglomerative needs at least one sample")
    if linkage not in ("single", "complete", "average"):
        raise ValueError(f"unknown linkage: {linkage!r} (single/complete/average)")

    n = X.shape[0]
    # pairwise squared distances between all points (the merge order is what
    # matters; squared Euclidean is monotone in Euclidean)
    d2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2)

    clusters: list[list[int]] = [[i] for i in range(n)]  # point-index groups
    merges: list[tuple[int, int, float]] = []
    # None means "merge all the way down to one cluster"; a k larger than n
    # clamps to n (every point stays its own cluster — no merges possible)
    target = 1 if n_clusters is None else max(1, min(n_clusters, n))

    while len(clusters) > target:
        best = None  # (distance, ci, cj)
        for ci in range(len(clusters)):
            for cj in range(ci + 1, len(clusters)):
                members_i, members_j = clusters[ci], clusters[cj]
                if linkage == "single":
                    dist = min(d2[a, b] for a in members_i for b in members_j)
                elif linkage == "complete":
                    dist = max(d2[a, b] for a in members_i for b in members_j)
                else:  # average
                    dist = float(np.mean([d2[a, b] for a in members_i for b in members_j]))
                if best is None or dist < best[0]:
                    best = (dist, ci, cj)
        dist, ci, cj = best
        merged = clusters[ci] + clusters[cj]
        # record the dendrogram edge: the two closest ORIGINAL points across
        # the merged clusters (the edge a dendrogram would draw at this height)
        bi = min(clusters[ci], key=lambda a: min(d2[a, b] for b in clusters[cj]))
        bj = min(clusters[cj], key=lambda b: min(d2[a, b] for a in clusters[ci]))
        merges.append((bi, bj, float(np.sqrt(dist))))
        clusters = [c for k, c in enumerate(clusters) if k not in (ci, cj)] + [merged]

    # label by first appearance order (stable, testable numbering)
    labels = np.zeros(n, dtype=int)
    seen: dict[int, int] = {}
    for i in range(n):
        cid = next(k for k, c in enumerate(clusters) if i in c)
        if cid not in seen:
            seen[cid] = len(seen)
        labels[i] = seen[cid]
    return labels, merges
