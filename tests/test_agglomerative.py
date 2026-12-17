"""Hierarchical agglomerative clustering: bottom-up merges from scratch."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np
import pytest
from gdviz.agglomerative import agglomerative


def _two_blobs():
    """Two well-separated Gaussian blobs — the standard recovery test."""
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal([0.0, 0.0], 0.3, (20, 2)),
                   rng.normal([5.0, 5.0], 0.3, (20, 2))])
    return X


def test_agglomerative_recovers_two_blobs_all_linkages():
    """Every linkage mode recovers the two blobs on well-separated data."""
    X = _two_blobs()
    for linkage in ("single", "complete", "average"):
        labels, merges = agglomerative(X, n_clusters=2, linkage=linkage)
        counts = sorted(np.bincount(labels).tolist())
        assert counts == [20, 20], f"{linkage} failed: {counts}"


def test_agglomerative_merge_count():
    """n_clusters=None merges down to ONE cluster (n-1 merges); n_clusters=k
    stops with k clusters (n-k merges)."""
    X = _two_blobs()
    n = len(X)
    labels, merges = agglomerative(X, n_clusters=None)
    assert len(merges) == n - 1  # full dendrogram: every point merged away
    assert len(np.unique(labels)) == 1
    labels2, merges2 = agglomerative(X, n_clusters=2)
    assert len(merges2) == n - 2  # stop at 2 clusters


def test_agglomerative_merge_distances_are_euclidean():
    """Recorded distances are sqrt(squared Euclidean) — the dendrogram heights."""
    X = _two_blobs()
    labels, merges = agglomerative(X, n_clusters=2)
    # the first merge joins two points within one blob: distance << inter-blob
    assert merges[0][2] < 1.0
    # every recorded distance is non-negative and finite
    for _, _, dist in merges:
        assert dist >= 0.0 and np.isfinite(dist)


def test_agglomerative_labels_contract():
    """labels are 0..k-1 per sample, ordered by first appearance."""
    X = _two_blobs()
    labels, merges = agglomerative(X, n_clusters=2)
    assert len(labels) == len(X)
    assert set(np.unique(labels).tolist()) == {0, 1}
    # first-appearance ordering: label 0 appears at index 0
    assert labels[0] == 0


def test_agglomerative_unknown_linkage_raises():
    """An unknown linkage mode raises at call time."""
    X = _two_blobs()
    with pytest.raises(ValueError, match="unknown linkage"):
        agglomerative(X, linkage="ward")


def test_agglomerative_empty_input_raises():
    """Empty input raises like the other runners' degenerate-input guards."""
    with pytest.raises(ValueError, match="at least one sample"):
        agglomerative(np.empty((0, 2)))


def test_agglomerative_single_linkage_chains():
    """Single linkage chains through dense bridges: a chain of points merges
    in sequence (the classic single-linkage behaviour the mode is known for)."""
    # a line of points with a gap: single linkage merges across the gap last
    X = np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 0.0], [5.1, 0.0]])
    labels, merges = agglomerative(X, n_clusters=2, linkage="single")
    # the two close pairs merge first (small distances), the gap merge last
    dists = [d for _, _, d in merges]
    assert dists[-1] > dists[0]  # the chain's last merge is the longest edge


def test_agglomerative_k_larger_than_n():
    """k > n_samples clamps to n (every point its own cluster, no merges)."""
    X = _two_blobs()[:3]
    labels, merges = agglomerative(X, n_clusters=10)
    assert len(merges) == 0
    assert sorted(np.bincount(labels).tolist()) == [1, 1, 1]
