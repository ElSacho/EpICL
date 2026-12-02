"""Large training sets: the exact kernel against random Fourier features (rff), on a synthetic table (Friedman #1, 8
features, noise 1) with n training rows and T test rows. For each model, n and rff: the time of fit + predict + the
split + the 90 % interval, the peak GPU memory, RMSE, the coverage of the 90 % interval, the mean sigma_t and sigma_e,
and, where the exact kernel ran on the same n, the gap to it: mean |mu - mu_exact| / sigma_t_exact, and the ratios of
the mean sigma_t and sigma_e. An out-of-memory run is recorded as such. One CSV row per run, appended as it finishes
(a rerun skips the rows already there).

    EPICL_WEIGHTS=release_weights python scripts/bench_large.py --n 2000 10000 20000 50000 --rff 0 1024 4096 --out bench_large.csv
"""
from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import make_friedman1

from epicl import EpICLRegressor

MODELS = {"large": ("large", False), "lat-large": ("large", True), "small": ("small", False), "lat-small": ("small", True)}
FIELDS = ["model", "n", "rff", "status", "time_s", "peak_gb", "rmse", "cov90", "sd", "sigma_e", "gap_mean", "ratio_sd",
          "ratio_sigma_e", "device"]


def oom(e: BaseException) -> bool:
    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="*", default=["large", "lat-large"], choices=list(MODELS))
    p.add_argument("--n", nargs="*", type=int, default=[2000, 10000, 20000, 50000])
    p.add_argument("--rff", nargs="*", type=int, default=[0, 1024, 4096], help="0: the exact kernel (run first)")
    p.add_argument("--t", type=int, default=1000)
    p.add_argument("--estimators", type=int, default=1, help="n_estimators (1: one pass, the cost of the kernel alone)")
    p.add_argument("--out", default="bench_large.csv")
    a = p.parse_args()
    weights, dev = os.environ.get("EPICL_WEIGHTS"), "cuda" if torch.cuda.is_available() else "cpu"
    done = set()
    if Path(a.out).exists():
        with open(a.out) as f:
            done = {(r["model"], int(r["n"]), int(r["rff"])) for r in csv.DictReader(f)}
    else:
        with open(a.out, "w", newline="") as f:
            csv.DictWriter(f, FIELDS).writeheader()
    if dev == "cuda":
        print(torch.cuda.get_device_name(), f"{torch.cuda.get_device_properties(0).total_memory / 2 ** 30:.0f} GiB", flush=True)
    X, y = make_friedman1(max(a.n) + a.t, n_features=8, noise=1.0, random_state=0)
    xq, yq = X[-a.t:], y[-a.t:]
    for name in a.models:
        size, latent = MODELS[name]
        for n in a.n:
            exact = None
            for D in sorted(a.rff):
                if (name, n, D) in done:
                    continue
                row = dict(model=name, n=n, rff=D, device=dev)
                if dev == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                t0 = time.time()
                try:
                    m = EpICLRegressor(size=size, latent=latent, n_estimators=a.estimators, rff=D or None, weights=weights,
                                       device=dev).fit(X[:n], y[:n])
                    mu, sd, e = m.predict(xq), m.predict_std(xq), m.predict_epistemic(xq)
                    lo, hi = m.predict_interval(xq, 0.9)
                    row |= dict(status="ok", rmse=np.sqrt(np.mean((mu - yq) ** 2)), cov90=np.mean((yq >= lo) & (yq <= hi)),
                                sd=sd.mean(), sigma_e=e.mean())
                    if D == 0:
                        exact = mu, sd, e
                    elif exact is not None:
                        row |= dict(gap_mean=np.mean(np.abs(mu - exact[0]) / exact[1]), ratio_sd=sd.mean() / exact[1].mean(),
                                    ratio_sigma_e=e.mean() / exact[2].mean())
                except Exception as err:                                  # noqa: BLE001 -- recorded, the grid goes on
                    if not oom(err):
                        raise
                    row["status"] = "oom"
                    m = None
                row["time_s"] = time.time() - t0
                if dev == "cuda":
                    row["peak_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
                del m
                print({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
                with open(a.out, "a", newline="") as f:
                    csv.DictWriter(f, FIELDS).writerow(row)


if __name__ == "__main__":
    main()
