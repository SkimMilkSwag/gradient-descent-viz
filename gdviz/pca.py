"""PCA: eigendecomposition of the covariance matrix for dimensionality reduction.

The repo's first *linear-algebra* runner — no loss to descend, no labels, just
the spectral decomposition that says which directions in feature space carry
the variance. It complements the clustering runners (k-means, spectral, ...):
PCA finds the axes along which the data varies most; the clusterers find the
groups within it.

The math, from scratch with numpy:

1. center the data (subtract column means);
2. compute the covariance matrix ``C = X^T X / (n - 1)``;
3. eigendecompose C — eigenvalues are the variance along each principal axis
   (descending order), eigenvectors are the axes themselves;
4. project: ``Z = X_centered @ V[:, :k]`` gives the k-dimensional embedding.

Why hand-rolled: the explained-variance RATIO (eigenvalue / total variance)
is the number that tells you how many components to keep — the elbow of the
scree plot — and returning it alongside the projection makes the runner's
output directly plottable without a second pass. The 2-component case on
well-separated blobs is also the standard sanity check: the first component
should align with the line joining the blob centroids.
"""
import numpy as np


def pca(X, n_components=2):
    """PCA via covariance eigendecomposition.

    ``X`` is ``(n_samples, n_features)``; ``n_components`` the number of
    principal axes to keep (default 2).

    Returns a dict with:

    - ``components`` — the ``(n_features, n_components)`` matrix of principal
      axes (eigenvectors), ordered by descending eigenvalue. Row j is axis j.
    - ``explained_variance`` — the eigenvalues (variance per axis), descending.
    - ``explained_variance_ratio`` — each eigenvalue over the total variance:
      the fraction of the data's spread each axis carries. The scree-plot
      numbers; sum to 1.0 over ALL components (here, over the kept ones they
      sum to <= 1).
    - ``projection`` — ``(n_samples, n_components)`` coordinates of the
      centered data in the principal-axis basis: ``X_centered @ components``.
    - ``mean`` — the column means subtracted before decomposition (the
      projection is of CENTERED data; add ``mean`` back to reconstruct).

    Raises ValueError on empty input or more components than features.
    """
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    if n == 0:
        raise ValueError("pca needs at least one sample")
    if n_components > d:
        raise ValueError(
            f"n_components ({n_components}) exceeds n_features ({d})"
        )

    mean = X.mean(axis=0)
    Xc = X - mean
    cov = (Xc.T @ Xc) / (n - 1) if n > 1 else np.zeros((d, d))

    # symmetric eigendecomposition: eigenvalues ascending, flip to descending
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order][:n_components]
    components = eigvecs[:, order][:, :n_components]

    total_var = float(eigvals.sum()) if n_components < d else float(
        np.linalg.eigvalsh(cov).sum()
    )
    # ratio uses the FULL spectrum's total variance (the honest denominator:
    # the kept components' share of ALL the variance, not just each other's)
    full_eigvals = np.linalg.eigvalsh(cov)
    total_var = float(full_eigvals.sum()) if full_eigvals.sum() > 0 else 1.0

    projection = Xc @ components

    return {
        "components": components,
        "explained_variance": eigvals.tolist(),
        "explained_variance_ratio": (eigvals / total_var).tolist(),
        "projection": projection,
        "mean": mean.tolist(),
    }
