import numpy as np
from scipy.linalg import cho_factor, cho_solve, qr, solve_triangular, svd


def solve_normal(A, b):
    """Normal equations A^T A x = A^T b, solved with Cholesky."""
    c = cho_factor(A.T @ A)  
    return cho_solve(c, A.T @ b)


def solve_qr(A, b):
    """QR factorization A = QR, then solve R x = Q^T b."""
    Q, R = qr(A, mode="economic")
    return solve_triangular(R, Q.T @ b)  


def solve_svd(A, b, rcond=None):
    """SVD pseudoinverse: x = V diag(1/s) U^T b, dropping s <= rcond * s_max."""
    if rcond is None:
        rcond = np.finfo(A.dtype).eps * max(A.shape)
    U, s, Vt = svd(A, full_matrices=False)
    keep = s > rcond * s[0]
    return Vt[keep].T @ ((U[:, keep].T @ b) / s[keep])


def solve_ridge(A, b, lam=1e-3):
    """Ridge regression via SVD: x = V diag(s / (s^2 + lam)) U^T b."""
    U, s, Vt = svd(A, full_matrices=False)
    return Vt.T @ ((s / (s**2 + lam)) * (U.T @ b))


def solve_reference(A, b):
    """Library solution, used for validation."""
    return np.linalg.lstsq(A, b, rcond=None)[0]


SOLVERS = {
    "normal": solve_normal,
    "qr": solve_qr,
    "svd": solve_svd,
    "ridge": solve_ridge,
    "reference": solve_reference,
}