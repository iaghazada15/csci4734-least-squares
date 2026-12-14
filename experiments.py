
QUICK = False
STUDIES = ["kappa", "noise", "stability", "truncation", "ridge", "rank"]
SEED = 0
RESULTS_DIR = "results"
USE_MLFLOW = True
MLFLOW_EXPERIMENT = "ls-solvers"
# -----------------------------------------------------------------------------

import itertools
import os
import time

import numpy as np
import pandas as pd

from data import make_dataset, reference_lstsq
from metrics import evaluate, theory
from solvers import SOLVERS

import mlflow

DEFAULT_CONFIG = dict(m=1000, n=20, kappa=1e4, rank=None, noise=0.0,
                      mode="exact", m_test=1000, dtype="float64")


def grid(**axes):
    """All combinations: grid(a=[1, 2], b=[3]) -> [{a:1, b:3}, {a:2, b:3}]"""
    return [dict(zip(axes, values)) for values in itertools.product(*axes.values())]


def run_solver(name, A, b, options):
    if "lam" in options:
        options = {**options, "lam": options["lam"] * np.linalg.norm(A, 2) ** 2}
    try:
        return SOLVERS[name](A, b, **options)
    except np.linalg.LinAlgError:
        return np.full(A.shape[1], np.nan)


def define_studies():
    trials = 3 if QUICK else 20
    kappas = [10.0**e for e in (range(0, 17, 4) if QUICK else range(0, 17))]

    # (label, solver name in SOLVERS, options)
    normal_qr_svd = [("normal", "normal", {}), ("qr", "qr", {}), ("svd", "svd", {})]
    all_basic = [("normal", "normal", {}), ("normal_lu", "normal_lu", {}),
                 ("qr", "qr", {}), ("svd", "svd", {})]

    # Noisy, realistic data for the regularization studies:
    # one ill-conditioned full-rank case and one rank-deficient case.
    regularization_data = [
        dict(m=1000, n=50, kappa=1e10, noise=1e-2, mode="distributional"),
        dict(m=1000, n=50, kappa=1e2, rank=40, noise=1e-2, mode="distributional"),
    ]
    rconds = [10.0**e for e in (range(-15, 0, 3) if QUICK else range(-15, 0))]
    lams = [10.0**e for e in (range(-16, 1, 4) if QUICK else range(-16, 1))]

    if QUICK:
        stability_data = grid(m=[200, 2000], n=[20]) + grid(m=[2000], n=[10, 100])
    else:
        stability_data = grid(m=[200, 1000, 5000, 20000], n=[50]) + grid(m=[5000], n=[10, 25, 50, 100, 200, 400])

    noise_levels = [0.0, 1e-8, 1e-6, 1e-4, 1e-2, 1e-1, 1.0]

    return {
        "kappa": dict(
            data=grid(m=[500], n=[20], kappa=kappas, noise=[0.0, 1e-6],
                      dtype=["float64", "float32"]),
            solvers=all_basic, trials=trials, reference=True),

        "noise": dict(
            data=grid(m=[500], n=[20], kappa=[1e4, 1e7],
                      noise=noise_levels[::2] if QUICK else noise_levels),
            solvers=normal_qr_svd, trials=trials, reference=True),

        # Noiseless exact data, so x_true is the exact LS solution and
        # coef_err_true is pure rounding error.
        "stability": dict(
            data=[dict(d, kappa=k, m_test=500) for k in [1e4, 1e8] for d in stability_data],
            solvers=normal_qr_svd, trials=2 if QUICK else 10, reference=False),

        "truncation": dict(
            data=regularization_data,
            solvers=[(f"svd_rcond={r:.0e}", "svd", {"rcond": r}) for r in rconds],
            trials=trials, reference=False),

        "ridge": dict(
            data=regularization_data,
            solvers=[(f"ridge_lam={l:.0e}", "ridge", {"lam": l}) for l in lams]
                  + [(f"ridge_normal_lam={l:.0e}", "ridge_normal", {"lam": l}) for l in lams],
            trials=trials, reference=False),

        "rank": dict(
            data=grid(m=[800], n=[40], kappa=[1e3], noise=[1e-3], mode=["distributional"],
                      rank=[40, 39, 30, 20] if QUICK else [40, 39, 38, 35, 30, 20, 10]),
            solvers=[("normal", "normal", {}), ("normal_lu", "normal_lu", {}),
                     ("qr", "qr", {}), ("qr_pivoted", "qr_pivoted", {}), ("svd", "svd", {}),
                     ("ridge", "ridge", {"lam": 1e-8})],
            trials=trials, reference=False),
    }


def run_study(name, study):
    rows = []
    for config_id, data_settings in enumerate(study["data"]):
        config = {**DEFAULT_CONFIG, **data_settings}
        print(f"  [{name}] config {config_id + 1}/{len(study['data'])}: {data_settings}")
        for trial in range(study["trials"]):
            data = make_dataset(**config, seed=SEED + trial)
            x_ref = reference_lstsq(data.A, data.b) if study["reference"] else None
            theory_values = theory(data)

            for label, solver_name, options in study["solvers"]:
                start = time.perf_counter()
                x = run_solver(solver_name, data.A, data.b, options)
                runtime = time.perf_counter() - start

                rows.append({"study": name, "config_id": config_id, "trial": trial, **config,
                             "rank": config["rank"] or config["n"],
                             "solver": label, **options, "runtime": runtime,
                             **evaluate(data, x, x_ref), **theory_values})
    return pd.DataFrame(rows)


def log_to_mlflow(name, results, csv_path):
    numeric = results.select_dtypes("number").columns.drop(["config_id", "trial"])
    with mlflow.start_run(run_name=name):
        mlflow.set_tags({"study": name, "level": "study"})
        mlflow.log_params({"trials": results["trial"].nunique(), "seed": SEED, "quick": QUICK})
        mlflow.log_artifact(csv_path)

        for (config_id, solver), group in results.groupby(["config_id", "solver"], sort=False):
            first = group.iloc[0]
            params = {k: first[k] for k in [*DEFAULT_CONFIG, "solver", "rcond", "lam"]
                      if k in group and pd.notna(first[k])}
            metrics = group[numeric].median().dropna().to_dict()
            metrics["fail_rate"] = 1 - group["ok"].mean()
            with mlflow.start_run(run_name=f"{name}|{solver}|config{config_id}", nested=True):
                mlflow.set_tag("study", name)
                mlflow.log_params(params)
                mlflow.log_metrics(metrics)


if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)
    if USE_MLFLOW:
        mlflow.set_experiment(MLFLOW_EXPERIMENT)

    studies = define_studies()
    for name in STUDIES:
        start = time.perf_counter()
        print(f"\n== {name}")
        results = run_study(name, studies[name])
        csv_path = os.path.join(RESULTS_DIR, f"{name}.csv")
        results.to_csv(csv_path, index=False)
        if USE_MLFLOW:
            log_to_mlflow(name, results, csv_path)
        print(f"  saved {csv_path} ({len(results)} rows, {time.perf_counter() - start:.0f} s)")
