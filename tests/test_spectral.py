"""Spectral clustering: Laplacian eigenvector embedding + k-means."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np
import pytest
from gdviz.spectral import spectral


def _bridge_blobs():
    """Two blobs joined by a thin bridge — the shape k-means cuts through but
    spectral clustering reads as connected."""
    rng = np.random.default_rng(2)
    blob_a = rng.normal([0.0, 0.0], 0.3, (25, 2))
    blob_b = rng.normal([4.0, 0.0], 0.3, (25, 2))
    xs = np.linspace(0.8, 3.2, 6)
    bridge = np.c_[xs, np.zeros(6)] + rng.normal(0, 0.05, (6, 2))
    return np.vstack([blob_a, blob_b, bridge])


def _two_disjoint_blobs():
    """Two well-separated blobs — the baseline spectral should also recover."""
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal([0.0, 0.0], 0.4, (25, 2)),
                   rng.normal([5.0, 5.0], 0.4, (25, 2))])
    return X


def test_spectral_recovers_disjoint_blobs():
    """On well-separated blobs spectral recovers both clusters exactly."""
    X = _two_disjoint_blobs()
    labels, emb = spectral(X, n_clusters=2)
    counts = sorted(np.bincount(labels).tolist())
    assert counts == [25, 25]


def test_spectral_bridge_blobs_pure():
    """Each blob is one cluster; the bridge points split between them (they
    lie between the two density basins — spectral assigns them by embedding
    proximity, which is the honest answer for a bridge)."""
    X = _bridge_blobs()
    labels, emb = spectral(X, n_clusters=2)
    assert set(labels[:25].tolist()) == {0} or set(labels[:25].tolist()) == {1}
    assert set(labels[25:50].tolist()) == {0} or set(labels[25:50].tolist()) == {1}
    # the two blobs get DIFFERENT ids
    assert labels[0] != labels[25]


def test_spectral_embedding_contract():
    """embedding is (n_samples, n_clusters), all finite."""
    X = _two_disjoint_blobs()
    labels, emb = spectral(X, n_clusters=2)
    assert emb.shape == (len(X), 2)
    assert np.all(np.isfinite(emb))


def test_spectral_labels_ordered_by_first_appearance():
    """Cluster ids are stable: the first point's cluster is id 0."""
    X = _two_disjoint_blobs()
    labels, emb = spectral(X, n_clusters=2)
    assert labels[0] == 0


def test_spectral_empty_input_raises():
    """Empty input raises like the other runners' degenerate-input guards."""
    with pytest.raises(ValueError, match="at least one sample"):
        spectral(np.empty((0, 2)))


def test_spectral_n_clusters_exceeds_n_samples_raises():
    """More clusters than points raises at call time."""
    X = _two_disjoint_blobs()[:3]
    with pytest.raises(ValueError, match="exceeds n_samples"):
        spectral(X, n_clusters=5)


def test_spectral_single_cluster():
    """n_clusters=1 assigns everything to one cluster."""
    X = _two_disjoint_blobs()
    labels, emb = spectral(X, n_clusters=1)
    assert (labels == 0).all()
    assert emb.shape == (len(X), 1)


def test_spectral_gamma_override():
    """An explicit gamma overrides the median heuristic."""
    X = _two_disjoint_blobs()
    labels, emb = spectral(X, n_clusters=2, gamma=2.0)
    counts = sorted(np.bincount(labels).tolist())
    assert counts == [25, 25]


def test_spectral_three_clusters():
    """Three well-separated blobs -> three clusters."""
    rng = np.random.default_rng(3)
    X = np.vstack([rng.normal([0.0, 0.0], 0.3, (20, 2)),
                   rng.normal([6.0, 0.0], 0.3, (20, 2)),
                   rng.normal([3.0, 5.0], 0.3, (20, 2))])
    labels, emb = spectral(X, n_clusters=3)
    counts = sorted(np.bincount(labels).tolist())
    assert counts == [20, 20, 20]
