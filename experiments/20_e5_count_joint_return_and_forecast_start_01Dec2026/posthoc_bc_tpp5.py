"""POST HOC (12-01-2026; written after seeing that the joint law misfits the BC clouds, in-sample RMSE about 0.2 nats;
not preregistered, enters no verdict): refit the BC clouds keeping only runs with D / N_tied >= 5, and score the
largest-third holdout and the reverse residual for the five main variants with the same code as real_fits.py.
    python3 -P posthoc_bc_tpp5.py --workers 4  -> results/posthoc_bc_tpp5_{full,largest_third,reverse}.csv
"""
import argparse
import resource
import time
from datetime import datetime, timezone
from multiprocessing import Pool

import pandas as pd

import e20lib as L
import real_fits as RF

CLOUDS = ("porian_rw_bc_tpp5", "porian_owt2_bc_tpp5")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    t0, start = time.time(), datetime.now(timezone.utc).isoformat()
    T = [(c, kind, v, -1) for c in CLOUDS for kind in ("full", "largest_third", "reverse") for v in L.MAIN_VARIANTS]
    with Pool(a.workers) as pool:
        out = pool.map(RF.task_rows, T, chunksize=1)
    rows = [r for o in out for r in o]
    R = L.HERE / "results"
    full = pd.DataFrame([r for r in rows if r["kind"] == "full"]).drop(columns="kind")
    full.to_csv(R / "posthoc_bc_tpp5_full.csv", index=False)
    pts = pd.DataFrame([r for r in rows if r["kind"] != "full"])
    lt = pts[pts.kind == "largest_third"].drop(columns=["kind", "k"])
    RF.boot_largest_third(lt).to_csv(R / "posthoc_bc_tpp5_largest_third.csv", index=False)
    rv = pts[pts.kind == "reverse"].drop(columns=["kind", "k"])
    RF.reverse_summary(rv).to_csv(R / "posthoc_bc_tpp5_reverse.csv", index=False)
    ru_s, ru_c = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    L.record_env("posthoc_bc_tpp5", dict(utc_start=start, utc_end=datetime.now(timezone.utc).isoformat(),
                                         wall_seconds=time.time() - t0, workers=a.workers, fits=len(T),
                                         cpu_seconds=ru_s.ru_utime + ru_s.ru_stime + ru_c.ru_utime + ru_c.ru_stime,
                                         points={c: int(len(L.load_cloud(c))) for c in CLOUDS}))
    print(full[["cloud", "variant", "rmse_in", "alpha", "beta"]].round(4).to_string())


if __name__ == "__main__":
    main()
