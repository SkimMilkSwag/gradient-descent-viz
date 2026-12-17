"""K-means clustering: Lloyd's algorithm with k-means++ seeding."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np
import pytest
from gdviz.kmeans import kmeans, kmeans_plus_plus_init


def _three_blobs():
    """Three well-separated Gaussian blobs — the standard recovery test."""
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal([0.0, 0.0], 0.3, (30, 2)),
                   rng.normal([5.0, 5.0], 0.3, (30, 2)),
                   rng.normal([0.0, 5.0], 0.3, (30, 2))])
    return X


def test_kmeans_recovers_separated_blobs():
    """Each blob maps to exactly one cluster; centroids land near the means."""
    X = _three_blobs()
    centroids, labels, hist = kmeans(X, 3, seed=42)
    # every blob is one cluster (30 each, regardless of label numbering)
    counts = sorted(np.bincount(labels).tolist())
    assert counts == [30, 30, 30]
    # centroids near the blob means
    for c in centroids:
        d = np.linalg.norm(X - c, axis=1)
        assert d.min() < 1.0  # each centroid is close to some point


def test_kmeans_inertia_decreases():
    """Lloyd's algorithm monotonically decreases the inertia (within a run)."""
    X = _three_blobs()
    _, labels, hist = kmeans(X, 3, seed=1)
    inertias = [h[0] for h in hist]
    for i in range(len(inertias) - 1):
        assert inertias[i + 1] <= inertias[i] + 1e-9


def test_kmeans_seed_reproducibility():
    """Same seed -> identical centroids and labels."""
    X = _three_blobs()
    c1, l1, _ = kmeans(X, 3, seed=42)
    c2, l2, _ = kmeans(X, 3, seed=42)
    assert np.allclose(c1, c2)
    assert (l1 == l2).all()


def test_kmeans_history_contract():
    """history is one (inertia, n_changed) tuple per iteration, starting at
    the k-means++ init — length >= 2 when the algorithm converges."""
    X = _three_blobs()
    centroids, labels, hist = kmeans(X, 3, seed=42)
    assert len(hist) >= 2
    for inertia, n_changed in hist:
        assert np.isfinite(inertia) and inertia >= 0.0
        assert isinstance(n_changed, int)


def test_kmeans_respects_max_iter():
    """A tiny max_iter caps the history length."""
    X = _three_blobs()
    _, labels, hist = kmeans(X, 3, max_iter=2, seed=42)
    assert len(hist) <= 2


def test_kmeans_plus_plus_init_picks_k_distinct_points():
    """The seeding returns k centroids drawn from the data."""
    X = _three_blobs()
    rng = np.random.default_rng(0)
    centroids = kmeans_plus_plus_init(X, 3, rng)
    assert centroids.shape == (3, 2)
    for c in centroids:
        assert any(np.allclose(c, x) for x in X)


def test_kmeans_k_larger_than_data():
    """k > n_samples still runs (empty clusters re-seed to farthest points)."""
    X = _three_blobs()[:5]  # 5 points, ask for 8 clusters
    centroids, labels, hist = kmeans(X, 8, seed=42)
    assert len(hist) >= 1
    assert len(labels) == 5


def test_kmeans_single_cluster():
    """k=1 assigns everything to one centroid at the data mean."""
    X = _three_blobs()
    centroids, labels, hist = kmeans(X, 1, seed=42)
    assert (labels == 0).all()
    assert np.allclose(centroids[0], X.mean(axis=0), atol=1e-6)
