import os

# One BLAS thread gives stable, comparable timings. Must be set before numpy
# (and matplotlib, which imports numpy) is imported.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import csv
import statistics
import time
import tracemalloc

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from solvers import SOLVERS

NAMES = ["normal", "qr", "svd"]
REPEATS = 5
USE_MLFLOW = True
MLFLOW_EXPERIMENT = "ls-solvers"


def measure(solver, A, b):
    solver(A, b)
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        solver(A, b)
        times.append(time.perf_counter() - t0)
    tracemalloc.start()
    solver(A, b)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return statistics.median(times), peak / 1e6  # seconds, MB


def run(configs, label):
    rng = np.random.default_rng(0)
    rows = []
    for m, n in configs:
        A = rng.normal(size=(m, n))
        b = rng.normal(size=m)
        for name in NAMES:
            t, mem = measure(SOLVERS[name], A, b)
            rows.append({"sweep": label, "m": m, "n": n, "solver": name,
                         "time_s": t, "peak_mb": mem})
            print(f"{label} m={m} n={n} {name:6s} {t:.4f}s {mem:.1f}MB")
    return rows


rows = []
rows += run([(m, 100) for m in [500, 1000, 2000, 4000, 8000]], "vary_m")
rows += run([(4000, n) for n in [50, 100, 200, 400, 800]], "vary_n")

os.makedirs("results", exist_ok=True)
with open("results/benchmark.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
fig, axes = plt.subplots(2, 2, figsize=(10, 7))
for j, (sweep, xkey) in enumerate([("vary_m", "m"), ("vary_n", "n")]):
    for i, (ykey, ylabel) in enumerate([("time_s", "Median runtime (s)"),
                                        ("peak_mb", "Peak memory (MB)")]):
        ax = axes[i, j]
        for name in NAMES:
            pts = [r for r in rows if r["sweep"] == sweep and r["solver"] == name]
            ax.plot([r[xkey] for r in pts], [r[ykey] for r in pts], "o-", label=name)
        ax.set_xscale("log")
        ax.set_yscale("log")
        vals = sorted({r[xkey] for r in rows if r["sweep"] == sweep})
        ax.set_xticks(vals)
        ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel(xkey + (" (n=100)" if xkey == "m" else " (m=4000)"))
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend()
plt.tight_layout()
plt.savefig("results/benchmark.png", dpi=150)
print("saved results/benchmark.csv and results/benchmark.png")

if USE_MLFLOW:
    import mlflow
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    with mlflow.start_run(run_name="size"):
        mlflow.set_tags({"study": "size", "level": "study", "blas_threads": "1"})
        mlflow.log_params({"repeats": REPEATS})
        mlflow.log_artifact("results/benchmark.csv")
        mlflow.log_artifact("results/benchmark.png")
        for r in rows:
            with mlflow.start_run(run_name=f"size|{r['solver']}|m={r['m']}|n={r['n']}", nested=True):
                mlflow.set_tag("study", "size")
                mlflow.log_params({"sweep": r["sweep"], "m": r["m"], "n": r["n"], "solver": r["solver"]})
                mlflow.log_metrics({"time_s": r["time_s"], "peak_mb": r["peak_mb"]})
    print("logged to MLflow")