import numpy as np
from solvers import SOLVERS


def make_matrix(m, n, kappa, rng):
    U, _ = np.linalg.qr(rng.normal(size=(m, n)))
    V, _ = np.linalg.qr(rng.normal(size=(n, n)))
    s = np.logspace(0, -np.log10(kappa), n)
    return U @ np.diag(s) @ V.T


rng = np.random.default_rng(0)
for kappa in [1e2, 1e6, 1e10, 1e14]:
    A = make_matrix(200, 20, kappa, rng)
    x_true = rng.normal(size=20)
    b = A @ x_true
    print(f"kappa = {kappa:.0e}")
    for name in ["normal", "qr", "svd"]:
        try:
            x = SOLVERS[name](A, b)
            err = np.linalg.norm(x - x_true) / np.linalg.norm(x_true)
            print(f"  {name:7s} coef error = {err:.2e}")
        except np.linalg.LinAlgError:
            print(f"  {name:7s} FAILED")