# csci4734-least-squares

Numerical reliability of least-squares solvers: normal equations, QR and SVD
on matrices with controlled singular values.

## Files

| File | What it does |
|---|---|
| `solvers.py` | The solvers: normal equations (Cholesky and LU), QR, pivoted QR, SVD pseudoinverse, ridge (SVD and normal equations) |
| `data.py` | Synthetic data with a chosen condition number, rank and noise level |
| `metrics.py` | Coefficient error, prediction error, residual, textbook error bounds |
| `check_solvers.py` | Quick check: error vs condition number, and agreement with `np.linalg.lstsq` |
| `benchmark.py` | Runtime and memory as m and n grow |
| `experiments.py` | All accuracy studies (condition number, noise, size, SVD cutoff, ridge, rank) |
| `analysis.ipynb` | Derivation, figures and tables for the report |

## How to run

```bash
pip install -r requirements.txt
python check_solvers.py
python benchmark.py
python experiments.py
python plot_spectrum.py
jupyter notebook analysis.ipynb
mlflow ui
```

Settings are constants at the top of `experiments.py` and `benchmark.py`.
