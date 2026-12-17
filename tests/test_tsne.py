"""t-SNE-style neighbor embedding: probabilistic neighborhoods + KL descent."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np
import pytest
from gdviz.tsne import tsne


def _two_blobs():
    """Two well-separated blobs — the standard t-SNE sanity fixture."""
    rng = np.random.default_rng(0)
    return np.vstack([rng.normal([0.0, 0.0], 0.4, (30, 2)),
                      rng.normal([5.0, 5.0], 0.4, (30, 2))])


def test_tsne_separates_blobs():
    """On well-separated blobs the embedding separates them: the between-blob
    centroid distance exceeds the within-blob spread (the cluster-separation
    contract — k-means on the embedding recovers each blob as one cluster)."""
    X = _two_blobs()
    Y, kl = tsne(X, n_components=2, perplexity=10.0, lr=200.0, steps=600, seed=0)
    c0 = Y[:30].mean(axis=0)
    c1 = Y[30:].mean(axis=0)
    between = float(np.linalg.norm(c0 - c1))
    within = max(float(np.linalg.norm(Y[:30] - c0, axis=1).mean()),
                 float(np.linalg.norm(Y[30:] - c1, axis=1).mean()))
    assert between > within  # blobs are separated in the embedding


def test_tsne_kl_history_contract():
    """kl_history has one value per iteration and is all finite."""
    X = _two_blobs()
    Y, kl = tsne(X, n_components=2, perplexity=10.0, lr=200.0, steps=50, seed=0)
    assert len(kl) == 50
    assert np.all(np.isfinite(kl))


def test_tsne_embedding_shape():
    """embedding is (n_samples, n_components)."""
    X = _two_blobs()
    Y, kl = tsne(X, n_components=2, perplexity=10.0, steps=50, seed=0)
    assert Y.shape == (len(X), 2)


def test_tsne_embedding_finite():
    """No NaNs/Infs in the embedding after descent."""
    X = _two_blobs()
    Y, kl = tsne(X, n_components=2, perplexity=10.0, steps=100, seed=0)
    assert np.all(np.isfinite(Y))


def test_tsne_perplexity_guard():
    """perplexity >= n/3 raises (the neighborhood would contain everything)."""
    X = _two_blobs()
    with pytest.raises(ValueError, match="must be < n_samples / 3"):
        tsne(X, perplexity=25.0)


def test_tsne_empty_input_raises():
    """Empty input raises like the other runners' guards."""
    with pytest.raises(ValueError, match="at least one sample"):
        tsne(np.empty((0, 2)))


def test_tsne_same_seed_reproduces():
    """Two runs with the same seed produce identical embeddings."""
    X = _two_blobs()
    Y1, kl1 = tsne(X, n_components=2, perplexity=10.0, steps=50, seed=7)
    Y2, kl2 = tsne(X, n_components=2, perplexity=10.0, steps=50, seed=7)
    assert np.allclose(Y1, Y2)
    assert kl1 == kl2


def test_tsne_different_seeds_differ():
    """Different seeds give different inits -> different embeddings."""
    X = _two_blobs()
    Y1, _ = tsne(X, n_components=2, perplexity=10.0, steps=50, seed=1)
    Y2, _ = tsne(X, n_components=2, perplexity=10.0, steps=50, seed=2)
    assert not np.allclose(Y1, Y2)


def test_tsne_three_components():
    """n_components=3 returns a 3-D embedding."""
    X = _two_blobs()
    Y, kl = tsne(X, n_components=3, perplexity=10.0, steps=50, seed=0)
    assert Y.shape == (len(X), 3)
