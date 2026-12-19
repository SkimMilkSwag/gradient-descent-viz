"""UMAP-style neighbor embedding: fuzzy simplicial sets + negative sampling."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np
import pytest
from gdviz.umap import umap


def _two_blobs():
    """Two well-separated blobs — the standard neighbor-embedding fixture."""
    rng = np.random.default_rng(0)
    return np.vstack([rng.normal([0.0, 0.0], 0.4, (30, 2)),
                      rng.normal([5.0, 5.0], 0.4, (30, 2))])


def test_umap_separates_blobs():
    """On well-separated blobs the embedding separates them: the between-blob
    centroid distance exceeds the within-blob spread (the cluster-separation
    contract — the same one t-SNE's test pins)."""
    X = _two_blobs()
    Y, loss = umap(X, n_components=2, n_neighbors=10, lr=200.0, steps=600, seed=0)
    c0 = Y[:30].mean(axis=0)
    c1 = Y[30:].mean(axis=0)
    between = float(np.linalg.norm(c0 - c1))
    within = max(float(np.linalg.norm(Y[:30] - c0, axis=1).mean()),
                 float(np.linalg.norm(Y[30:] - c1, axis=1).mean()))
    assert between > within  # blobs are separated in the embedding


def test_umap_loss_history_contract():
    """loss_history has one value per iteration and is all finite."""
    X = _two_blobs()
    Y, loss = umap(X, n_components=2, n_neighbors=10, lr=200.0, steps=50, seed=0)
    assert len(loss) == 50
    assert np.all(np.isfinite(loss))


def test_umap_embedding_shape():
    """embedding is (n_samples, n_components)."""
    X = _two_blobs()
    Y, loss = umap(X, n_components=2, n_neighbors=10, steps=50, seed=0)
    assert Y.shape == (len(X), 2)


def test_umap_embedding_finite():
    """No NaNs/Infs in the embedding after descent."""
    X = _two_blobs()
    Y, loss = umap(X, n_components=2, n_neighbors=10, steps=100, seed=0)
    assert np.all(np.isfinite(Y))


def test_umap_n_neighbors_guard():
    """n_neighbors >= n_samples raises (the neighborhood would contain everything)."""
    X = _two_blobs()
    with pytest.raises(ValueError, match="must be < n_samples"):
        umap(X, n_neighbors=60)


def test_umap_empty_input_raises():
    """Empty input raises like the other runners' guards."""
    with pytest.raises(ValueError, match="at least one sample"):
        umap(np.empty((0, 2)))


def test_umap_same_seed_reproduces():
    """Two runs with the same seed produce identical embeddings."""
    X = _two_blobs()
    Y1, loss1 = umap(X, n_components=2, n_neighbors=10, steps=50, seed=7)
    Y2, loss2 = umap(X, n_components=2, n_neighbors=10, steps=50, seed=7)
    assert np.allclose(Y1, Y2)
    assert loss1 == loss2


def test_umap_different_seeds_differ():
    """Different seeds give different inits -> different embeddings."""
    X = _two_blobs()
    Y1, _ = umap(X, n_components=2, n_neighbors=10, steps=50, seed=1)
    Y2, _ = umap(X, n_components=2, n_neighbors=10, steps=50, seed=2)
    assert not np.allclose(Y1, Y2)


def test_umap_three_components():
    """n_components=3 returns a 3-D embedding."""
    X = _two_blobs()
    Y, loss = umap(X, n_components=3, n_neighbors=10, steps=50, seed=0)
    assert Y.shape == (len(X), 3)


def test_umap_separation_holds_across_seeds():
    """The separation contract is not seed luck: several inits all separate."""
    X = _two_blobs()
    for seed in (0, 1, 7):
        Y, loss = umap(X, n_components=2, n_neighbors=10, steps=400, seed=seed)
        c0 = Y[:30].mean(axis=0)
        c1 = Y[30:].mean(axis=0)
        between = float(np.linalg.norm(c0 - c1))
        within = max(float(np.linalg.norm(Y[:30] - c0, axis=1).mean()),
                     float(np.linalg.norm(Y[30:] - c1, axis=1).mean()))
        assert between > within, f"seed {seed} failed to separate blobs"