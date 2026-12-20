"""Linear algebra and numerical helper functions used throughout FRNDA."""
from __future__ import annotations

import numpy as np
from scipy import linalg as sla


def pairwise_sq_dists(X: np.ndarray, Y: np.ndarray | None = None) -> np.ndarray:
    """Squared Euclidean distances between rows of X and rows of Y.

    Parameters
    ----------
    X : (n, d) array
    Y : (m, d) array, optional. Defaults to X.

    Returns
    -------
    D2 : (n, m) array with D2[i, j] = ||X[i] - Y[j]||^2.
    """
    X = np.asarray(X, dtype=float)
    Y = X if Y is None else np.asarray(Y, dtype=float)
    sq_x = np.einsum("ij,ij->i", X, X)
    sq_y = np.einsum("ij,ij->i", Y, Y)
    D2 = sq_x[:, None] + sq_y[None, :] - 2.0 * (X @ Y.T)
    np.maximum(D2, 0.0, out=D2)  # clip tiny negative round-off
    return D2


def row_l2_norms(W: np.ndarray) -> np.ndarray:
    """Calculate the Euclidean norm of each row of a matrix."""
    return np.sqrt(np.einsum("ij,ij->i", W, W))


def l21_norm(W: np.ndarray) -> float:
    """Calculate the sum of row-wise Euclidean norms."""
    return float(np.sum(row_l2_norms(W)))


def l21_norm_smoothed(W: np.ndarray, eps: float) -> float:
    """Calculate a differentiable smoothed row-sparsity penalty."""
    row_sq = np.einsum("ij,ij->i", W, W)
    return float(np.sum(np.sqrt(row_sq + eps)))


def irls_weights(W: np.ndarray, eps: float) -> np.ndarray:
    """Calculate diagonal weights for the iteratively reweighted row-sparsity update."""
    row_sq = np.einsum("ij,ij->i", W, W)
    return 1.0 / (2.0 * np.sqrt(row_sq + eps))


def orthonormalize(W: np.ndarray) -> np.ndarray:
    """An orthonormal basis (thin QR) spanning the column space of W, with a
    deterministic sign convention (non-negative diagonal of R)."""
    W = np.asarray(W, dtype=float)
    Q, R = np.linalg.qr(W)
    signs = np.sign(np.diag(R))
    signs[signs == 0] = 1.0
    return Q * signs


def top_eigh(M: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the largest eigenpairs of a symmetric matrix in descending order."""
    M = 0.5 * (M + M.T)  # enforce exact symmetry against round-off
    vals, vecs = np.linalg.eigh(M)
    idx = np.argsort(vals)[::-1][:p]
    return vals[idx], vecs[:, idx]


def generalized_top_eigh(A: np.ndarray, B: np.ndarray, p: int,
                          ridge: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Return the largest generalized eigenpairs and orthonormalize their eigenvectors."""
    if ridge > 0:
        B = B + ridge * np.eye(B.shape[0])
    vals, vecs = sla.eigh(A, B)  # ascending eigenvalues
    idx = np.argsort(vals)[::-1][:p]
    W = vecs[:, idx]
    return vals[idx], orthonormalize(W)
