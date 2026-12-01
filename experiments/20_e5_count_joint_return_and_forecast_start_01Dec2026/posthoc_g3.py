"""POST HOC (12-01-2026; written after the gate failed, not preregistered, enters no verdict): rerun the G3 control
(planted `tied` truth) with 200 replicates per Porian grid to see how far 6/20 on rw_ts is from the true false-win rate.
Replicates 20-219 use the same generator scheme as controls.py, so they are fresh draws.
    python3 -P posthoc_g3.py --workers 4   -> results/posthoc_g3.csv, results/posthoc_g3.json
"""
import argparse
import json
import resource
import time
from datetime import datetime, timezone
from multiprocessing import Pool

import pandas as pd

import controls as C
import e20lib as L

REPS = range(20, 220)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    t0, start = time.time(), datetime.now(timezone.utc).isoformat()
    tr = pd.read_csv(L.HERE / "results" / "control_truths.csv")
    tasks = []
    for g in C.GRIDS:
        p = tr[(tr.grid == g) & (tr.truth == "tied")].iloc[0]
        tasks += [(g, 1, r, [p.E, p.A, p.alpha, p.B, p.beta]) for r in REPS]
    with Pool(a.workers) as pool:
        d = pd.DataFrame(pool.map(C.one, tasks, chunksize=2))
    d["false_win"] = (d.rmse_tied - d.rmse_e5_c) >= 0.005
    d.to_csv(L.HERE / "results" / "posthoc_g3.csv", index=False)
    out = {g: dict(replicates=len(x), false_wins=int(x.false_win.sum()), rate=float(x.false_win.mean()))
           for g, x in d.groupby("grid")}
    (L.HERE / "results" / "posthoc_g3.json").write_text(json.dumps(out, indent=1) + "\n")
    ru_s, ru_c = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    L.record_env("posthoc_g3", dict(utc_start=start, utc_end=datetime.now(timezone.utc).isoformat(),
                                    wall_seconds=time.time() - t0, workers=a.workers, fits=3 * len(tasks),
                                    cpu_seconds=ru_s.ru_utime + ru_s.ru_stime + ru_c.ru_utime + ru_c.ru_stime))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
