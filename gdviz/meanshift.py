"""Mean-shift clustering: flat-kernel density ascent to modes.

The fourth unsupervised runner (after k-means, agglomerative, dbscan) and the
one with no k at all: mean-shift slides every point uphill on a kernel density
estimate until it reaches a local mode (the density peak), then groups points
by the mode they converged to. The number of clusters *emerges* from the data
and the bandwidth — which is both the appeal and the trap: too small a
bandwidth and every point is its own mode; too large and everything collapses
into one.

The iteration is one line of math: ``x <- mean(points within bandwidth of x)``
repeated until shifts drop below ``tol`` (or the budget runs out). With a flat
(uniform) kernel that mean is just the centroid of the neighbourhood, which is
why this runner shares its distance machinery with :mod:`gdviz.dbscan`.
"""
import numpy as np


def meanshift(X, bandwidth=1.0, max_iter=50, tol=1e-6):
    """Flat-kernel mean-shift: slide points to density modes, group by mode.

    ``X`` is ``(n_samples, n_features)``, ``bandwidth`` the kernel radius (the
    only shape parameter — it decides how many modes exist), ``max_iter`` the
    shift budget, ``tol`` the convergence threshold on the shift norm.

    Returns ``(modes, labels, history)`` where ``modes`` is the ``(n_modes,
    n_features)`` array of converged mode positions (ordered by first
    appearance — stable, testable numbering), ``labels[i]`` the mode id point
    i converged to, and ``history`` a list of ``(max_shift, n_moved)`` tuples
    — one per iteration *including* the start — so a test can pin both
    convergence (shifts shrinking to zero) and the contract.

    Raises ValueError on empty input or a non-positive bandwidth.
    """
    X = np.asarray(X, dtype=float)
    if X.shape[0] == 0:
        raise ValueError("meanshift needs at least one sample")
    if bandwidth <= 0.0:
        raise ValueError(f"bandwidth must be positive (got {bandwidth})")

    n = X.shape[0]
    positions = X.copy()
    history: list[tuple[float, int]] = []
    mode_ids: dict[int, int] = {}  # frozen position -> mode id

    for _ in range(max_iter):
        # one mean-shift step: each point moves to its neighbourhood centroid
        new_positions = np.empty_like(positions)
        max_shift = 0.0
        n_moved = 0
        for i in range(n):
            d2 = ((positions - positions[i]) ** 2).sum(axis=1)
            mask = d2 <= bandwidth * bandwidth
            centroid = positions[mask].mean(axis=0)
            shift = float(np.linalg.norm(centroid - positions[i]))
            max_shift = max(max_shift, shift)
            if shift > tol:
                n_moved += 1
            new_positions[i] = centroid
        history.append((max_shift, n_moved))
        moved = np.linalg.norm(new_positions - positions, axis=1) > tol
        positions = new_positions
        if not moved.any():
            break  # every point sits at a mode: converged

    # group by converged position (exact float equality is fine: the shifts
    # converge to identical coordinates for points in the same basin)
    labels = np.zeros(n, dtype=int)
    modes_list: list[np.ndarray] = []
    for i in range(n):
        key = tuple(positions[i])
        if key not in mode_ids:
            mode_ids[key] = len(modes_list)
            modes_list.append(positions[i].copy())
        labels[i] = mode_ids[key]
    return np.array(modes_list), labels, history
