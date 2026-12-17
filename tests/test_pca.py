"""PCA: eigendecomposition of the covariance matrix."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np
import pytest
from gdviz.pca import pca


def _two_blobs_line():
    """Two blobs joined along the (1,1) direction — PC1 must align with it."""
    rng = np.random.default_rng(0)
    return np.vstack([rng.normal([0.0, 0.0], 0.3, (25, 2)),
                      rng.normal([4.0, 4.0], 0.3, (25, 2))])


def test_pca_pc1_aligns_with_blob_axis():
    """On blobs joined along (1,1), the first principal component aligns with
    that direction (|cos| ~ 1) — the standard PCA sanity check."""
    X = _two_blobs_line()
    res = pca(X, n_components=2)
    c1 = res["components"][:, 0]
    alignment = abs(c1 @ np.array([1.0, 1.0]) / (np.linalg.norm(c1) * np.sqrt(2)))
    assert alignment > 0.99


def test_pca_variance_ordering():
    """Explained variances are descending — the eigenvalue contract."""
    X = _two_blobs_line()
    res = pca(X, n_components=2)
    ev = res["explained_variance"]
    assert ev == sorted(ev, reverse=True)
    assert ev[0] > ev[1]  # the blob-joining axis dominates


def test_pca_explained_variance_ratio_sums_to_at_most_one():
    """Ratios are each eigenvalue over TOTAL variance; kept components' ratios
    sum to <= 1 (== 1 only when all components are kept)."""
    X = _two_blobs_line()
    res = pca(X, n_components=2)
    total = sum(res["explained_variance_ratio"])
    assert total <= 1.0 + 1e-9
    # with 2 of 2 components kept, they account for ALL the variance
    assert abs(total - 1.0) < 1e-9


def test_pca_projection_round_trip():
    """projection @ components.T + mean reconstructs the original data."""
    X = _two_blobs_line()
    res = pca(X, n_components=2)
    recon = res["projection"] @ res["components"].T + np.array(res["mean"])
    assert np.allclose(recon, X, atol=1e-10)


def test_pca_projection_shape():
    """projection is (n_samples, n_components)."""
    X = _two_blobs_line()
    res = pca(X, n_components=2)
    assert res["projection"].shape == (len(X), 2)


def test_pca_mean_is_column_means():
    """mean is the column means subtracted before decomposition."""
    X = _two_blobs_line()
    res = pca(X, n_components=2)
    assert np.allclose(res["mean"], X.mean(axis=0))


def test_pca_empty_input_raises():
    """Empty input raises like the other runners' guards."""
    with pytest.raises(ValueError, match="at least one sample"):
        pca(np.empty((0, 2)))


def test_pca_n_components_exceeds_features_raises():
    """More components than features raises at call time."""
    X = _two_blobs_line()
    with pytest.raises(ValueError, match="exceeds n_features"):
        pca(X, n_components=5)


def test_pca_single_component():
    """n_components=1 returns one axis and a 1-D projection."""
    X = _two_blobs_line()
    res = pca(X, n_components=1)
    assert res["components"].shape == (2, 1)
    assert res["projection"].shape == (len(X), 1)
    assert len(res["explained_variance"]) == 1


def test_pca_constant_feature_has_zero_variance():
    """A constant column contributes zero variance — its eigenvalue is ~0."""
    rng = np.random.default_rng(1)
    X = np.column_stack([rng.normal(0, 1, 50), np.zeros(50)])
    res = pca(X, n_components=2)
    assert abs(res["explained_variance"][1]) < 1e-10
