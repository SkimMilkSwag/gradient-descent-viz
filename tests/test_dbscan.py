"""DBSCAN-style density clustering: core/border/noise from scratch."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np
import pytest
from gdviz.dbscan import dbscan


def _blobs_with_outlier():
    """Two dense blobs plus one far outlier and one borderline point."""
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal([0.0, 0.0], 0.4, (30, 2)),
                   rng.normal([5.0, 5.0], 0.4, (30, 2)),
                   [[20.0, 20.0]],   # outlier -> noise
                   [[0.9, 0.9]]])    # borderline
    return X


def test_dbscan_recovers_clusters_and_noise():
    """Dense blobs become clusters; the far outlier is noise (-1)."""
    X = _blobs_with_outlier()
    labels, roles = dbscan(X, eps=1.0, min_samples=5)
    # the outlier is noise
    assert labels[-2] == -1
    assert roles[-2] == "noise"
    # both blobs are clusters with ~30 members each
    counts = sorted(c for c in np.bincount(labels[labels >= 0]).tolist())
    assert len(counts) == 2
    assert all(c >= 25 for c in counts)


def test_dbscan_core_vs_border_roles():
    """Dense interior points are core; the outlier is noise."""
    X = _blobs_with_outlier()
    labels, roles = dbscan(X, eps=1.0, min_samples=5)
    assert roles[-2] == "noise"          # far outlier
    # blob interiors are core (majority of blob points)
    core_count = sum(1 for r in roles if r == "core")
    assert core_count >= 50


def test_dbscan_labels_ordered_by_first_appearance():
    """Cluster ids are stable: the first cluster encountered gets id 0."""
    X = _blobs_with_outlier()
    labels, roles = dbscan(X, eps=1.0, min_samples=5)
    # point 0 is in the first blob -> its cluster is id 0
    assert labels[0] == 0


def test_dbscan_min_samples_guard():
    """min_samples < 1 raises at call time."""
    X = _blobs_with_outlier()
    with pytest.raises(ValueError, match="min_samples must be >= 1"):
        dbscan(X, min_samples=0)


def test_dbscan_empty_input_raises():
    """Empty input raises like the other runners' degenerate-input guards."""
    with pytest.raises(ValueError, match="at least one sample"):
        dbscan(np.empty((0, 2)))


def test_dbscan_eps_too_small_makes_everything_noise():
    """An eps smaller than any inter-point distance: no core points, all noise."""
    X = _blobs_with_outlier()
    labels, roles = dbscan(X, eps=0.01, min_samples=5)
    assert (labels == -1).all()
    assert (roles == "noise").all()


def test_dbscan_single_point():
    """One point with min_samples=1 is its own core cluster."""
    X = np.array([[1.0, 2.0]])
    labels, roles = dbscan(X, eps=0.5, min_samples=1)
    assert labels[0] == 0
    assert roles[0] == "core"


def test_dbscan_chain_of_borders():
    """A sparse chain: points reachable from a core join as border points."""
    # dense blob + a tail of points leading away from it
    rng = np.random.default_rng(1)
    blob = rng.normal([0.0, 0.0], 0.3, (20, 2))
    tail = np.array([[1.5, 0.0], [3.0, 0.0], [4.5, 0.0]])  # sparse chain
    X = np.vstack([blob, tail])
    labels, roles = dbscan(X, eps=0.8, min_samples=5)
    # the tail points are either border (reachable) or noise — never core
    tail_roles = roles[20:]
    assert all(r in ("border", "noise") for r in tail_roles)
