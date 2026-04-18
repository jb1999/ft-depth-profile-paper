"""Representational similarity metrics: CKA, Procrustes distance, RSA.

All metrics operate on activation matrices of shape [n_samples, n_features].
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr


def compute_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Linear Centered Kernel Alignment (Kornblith et al., 2019).

    Args:
        X: Activations from model/layer A, shape [n, d1].
        Y: Activations from model/layer B, shape [n, d2].

    Returns:
        CKA similarity in [0, 1].
    """
    X = X - X.mean(axis=0)
    Y = Y - Y.mean(axis=0)

    # Linear kernels
    XtX = X @ X.T
    YtY = Y @ Y.T

    # HSIC with centering
    hsic_xy = _hsic(XtX, YtY)
    hsic_xx = _hsic(XtX, XtX)
    hsic_yy = _hsic(YtY, YtY)

    denom = np.sqrt(hsic_xx * hsic_yy)
    if denom < 1e-10:
        return 0.0
    return float(hsic_xy / denom)


def _hsic(K: np.ndarray, L: np.ndarray) -> float:
    """Hilbert-Schmidt Independence Criterion with centering."""
    n = K.shape[0]
    H = np.eye(n) - np.ones((n, n)) / n
    return np.trace(H @ K @ H @ L) / ((n - 1) ** 2)


def compute_procrustes(X: np.ndarray, Y: np.ndarray) -> float:
    """Procrustes distance: optimal orthogonal alignment then Frobenius norm.

    Lower = more similar. Returns a distance, not a similarity.
    """
    X = X.astype(np.float64)
    Y = Y.astype(np.float64)

    X = X - X.mean(axis=0)
    Y = Y - Y.mean(axis=0)

    # Normalize
    X = X / np.linalg.norm(X, "fro")
    Y = Y / np.linalg.norm(Y, "fro")

    M = X.T @ Y
    try:
        U, _, Vt = np.linalg.svd(M, full_matrices=False)
    except np.linalg.LinAlgError:
        # Fallback: scipy's SVD uses a different algorithm (divide-and-conquer)
        from scipy.linalg import svd as scipy_svd
        U, _, Vt = scipy_svd(M, full_matrices=False, lapack_driver="gesdd")
    R = Vt.T @ U.T

    return float(np.linalg.norm(X - Y @ R, "fro"))


def compute_rsa(X: np.ndarray, Y: np.ndarray) -> float:
    """Representational Similarity Analysis: Spearman correlation of RDMs.

    Returns correlation in [-1, 1]. Higher = more similar.
    """
    rdm_x = pdist(X, metric="correlation")
    rdm_y = pdist(Y, metric="correlation")

    corr, _ = spearmanr(rdm_x, rdm_y)
    return float(corr)


def compute_delta(
    pre: np.ndarray,
    post: np.ndarray,
    method: str = "cka",
) -> float:
    """Compute representational change between pre and post fine-tuning.

    Args:
        pre: Activations before fine-tuning [n, d].
        post: Activations after fine-tuning [n, d].
        method: "cka", "procrustes", or "rsa".

    Returns:
        Delta value. For CKA/RSA: 1 - similarity (so higher = more change).
        For Procrustes: the distance directly (higher = more change).
    """
    if method == "cka":
        return 1.0 - compute_cka(pre, post)
    elif method == "procrustes":
        return compute_procrustes(pre, post)
    elif method == "rsa":
        return 1.0 - compute_rsa(pre, post)
    else:
        raise ValueError(f"Unknown method: {method}")
