"""Mean-shift clustering: flat-kernel density ascent to modes."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np
import pytest
from gdviz.meanshift import meanshift


def _two_blobs():
    """Two well-separated Gaussian blobs — the standard mode-recovery test."""
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal([0.0, 0.0], 0.4, (25, 2)),
                   rng.normal([5.0, 5.0], 0.4, (25, 2))])
    return X


def test_meanshift_recovers_two_modes():
    """A sensible bandwidth recovers both blobs as two modes."""
    X = _two_blobs()
    modes, labels, hist = meanshift(X, bandwidth=1.0, max_iter=50)
    assert len(modes) == 2
    counts = sorted(np.bincount(labels).tolist())
    assert counts == [25, 25]


def test_meanshift_tiny_bandwidth_mostly_own_modes():
    """Bandwidth below the point spacing: neighbourhoods barely merge, so most
    points end up as their own modes — the degenerate end of the bandwidth
    trade-off. (A few close pairs still share a mode: 47 of 50 here.)"""
    X = _two_blobs()
    modes, labels, hist = meanshift(X, bandwidth=0.05)
    assert len(modes) >= len(X) - 5  # nearly every point is its own mode
    assert len(modes) < len(X)  # but not ALL — close pairs do merge


def test_meanshift_huge_bandwidth_collapses_to_one_mode():
    """Bandwidth larger than the whole dataset: everything slides to one mode."""
    X = _two_blobs()
    modes, labels, hist = meanshift(X, bandwidth=50.0)
    assert len(modes) == 1
    assert (labels == 0).all()


def test_meanshift_converges_shifts_shrink():
    """The max shift decreases across iterations and ends at ~0."""
    X = _two_blobs()
    modes, labels, hist = meanshift(X, bandwidth=1.0, max_iter=50)
    shifts = [h[0] for h in hist]
    assert shifts[-1] < 1e-6  # converged
    # the first iteration moves points the most (they start off-mode)
    assert shifts[0] >= shifts[-1]


def test_meanshift_history_contract():
    """history is one (max_shift, n_moved) tuple per iteration."""
    X = _two_blobs()
    modes, labels, hist = meanshift(X, bandwidth=1.0, max_iter=50)
    assert len(hist) >= 1
    for max_shift, n_moved in hist:
        assert max_shift >= 0.0 and np.isfinite(max_shift)
        assert isinstance(n_moved, int) and n_moved >= 0


def test_meanshift_modes_ordered_by_first_appearance():
    """Mode ids are stable: the first point's mode is id 0."""
    X = _two_blobs()
    modes, labels, hist = meanshift(X, bandwidth=1.0)
    assert labels[0] == 0


def test_meanshift_empty_input_raises():
    """Empty input raises like the other runners' degenerate-input guards."""
    with pytest.raises(ValueError, match="at least one sample"):
        meanshift(np.empty((0, 2)))


def test_meanshift_bandwidth_guard():
    """A non-positive bandwidth raises at call time."""
    X = _two_blobs()
    with pytest.raises(ValueError, match="bandwidth must be positive"):
        meanshift(X, bandwidth=0.0)


def test_meanshift_respects_max_iter():
    """A tiny max_iter caps the history length."""
    X = _two_blobs()
    modes, labels, hist = meanshift(X, bandwidth=1.0, max_iter=2)
    assert len(hist) <= 2
