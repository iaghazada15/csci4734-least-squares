from types import SimpleNamespace

import numpy as np
import mpmath as mp

def random_orthonormal(rows, cols, rng):
    """Random matrix with orthonormal columns."""
    Q, R = np.linalg.qr(rng.standard_normal((rows, cols)))
    return Q * np.sign(np.diag(R))  # sign fix makes it uniformly random


def singular_values(n, kappa, rank=None):
    """Log-spaced values from 1 down to 1/kappa. If rank < n, the rest are 0."""
    if rank is None:
        rank = n
    s = np.zeros(n)
    s[:rank] = np.logspace(0, -np.log10(kappa), rank)
    return s


def make_dataset(m=1000, n=20, kappa=1e4, rank=None, noise=0.0,
                 mode="exact", m_test=1000, dtype="float64", seed=0):
    rng = np.random.default_rng(seed)
    s = singular_values(n, kappa, rank)
    V = random_orthonormal(n, n, rng)

    x_true = rng.standard_normal(n)
    x_true /= np.linalg.norm(x_true)
    V_kept = V[:, s > 0]
    x_ident = V_kept @ (V_kept.T @ x_true)

    if mode == "exact":
        A = np.sqrt(m) * random_orthonormal(m, n, rng) * s @ V.T
    else:
        A = rng.standard_normal((m, n)) * s @ V.T
    A_test = rng.standard_normal((m_test, n)) * s @ V.T

    b = A @ x_true + noise * rng.standard_normal(m)
    y_test = A_test @ x_true
    b_test = y_test + noise * rng.standard_normal(m_test)

    sv = np.linalg.svd(A, compute_uv=False)
    cond = np.inf if sv[-1] < 1e-14 * sv[0] else sv[0] / sv[-1]

    return SimpleNamespace(
        A=A.astype(dtype), b=b.astype(dtype),
        A_test=A_test, b_test=b_test, y_test=y_test,
        x_true=x_true, x_ident=x_ident, cond=cond,
    )


def reference_lstsq(A, b, digits=60):
    A = np.asarray(A, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n = A.shape[1]
    with mp.workdps(digits):
        cols = [[mp.mpf(float(v)) for v in A[:, j]] for j in range(n)]
        bm = [mp.mpf(float(v)) for v in b]
        G = mp.matrix(n, n)
        c = mp.matrix(n, 1)
        for i in range(n):
            c[i] = mp.fdot(cols[i], bm)
            for j in range(i, n):
                G[i, j] = G[j, i] = mp.fdot(cols[i], cols[j])
        x = mp.lu_solve(G, c)
        return np.array([float(v) for v in x])


if __name__ == "__main__":
    for kappa in [1e0, 1e4, 1e8, 1e12]:
        data = make_dataset(m=500, n=20, kappa=kappa)
        print(f"requested kappa = {kappa:.0e}   actual cond(A) = {data.cond:.3e}")

    data = make_dataset(m=500, n=20, kappa=1e3, rank=15)
    print("rank-deficient: smallest singular values =",
          np.linalg.svd(data.A, compute_uv=False)[-6:])
