import numpy as np


def rel_err(x, y):
    return np.linalg.norm(x - y) / np.linalg.norm(y)


def evaluate(data, x, x_ref=None):
    x = np.asarray(x, dtype=np.float64)
    A, b = data.A.astype(np.float64), data.b.astype(np.float64)
    pred = data.A_test @ x
    return {
        "ok": bool(np.all(np.isfinite(x))),
        "coef_err_true": rel_err(x, data.x_true),
        "coef_err_ident": rel_err(x, data.x_ident),
        "coef_err_ref": rel_err(x, x_ref) if x_ref is not None else np.nan,
        "coef_norm": np.linalg.norm(x),
        "pred_err_clean": rel_err(pred, data.y_test),
        "test_mse": np.mean((pred - data.b_test) ** 2),
        "test_mse_clean": np.mean((pred - data.y_test) ** 2),
        "residual_norm": np.linalg.norm(A @ x - b),
    }


def theory(data):
    eps = np.finfo(data.A.dtype).eps
    A, b = data.A.astype(np.float64), data.b.astype(np.float64)
    x = np.linalg.lstsq(A, b, rcond=None)[0]
    sin_theta = min(np.linalg.norm(A @ x - b) / np.linalg.norm(b), 0.999999)
    tan_theta = sin_theta / np.sqrt(1 - sin_theta**2)
    k = data.cond
    return {
        "cond": k,
        "sin_theta": sin_theta,
        "theory_err_normal": eps * k**2,
        "theory_err_qr": eps * (k + k**2 * tan_theta),
    }

