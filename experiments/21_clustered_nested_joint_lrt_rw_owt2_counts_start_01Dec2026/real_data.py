"""Folder 21 real-data stage, gated (12-01-2026).

For every (dataset, schedule, count) grid whose G1, G2 and G3 all passed (results/controls_summary.json), runs the
width-RE bootstrap nested test on the real losses with B = 1000 and, beside it (descriptive, same grid), folder 19's
independent-noise bootstrap with B = 1000. A grid that failed any gate is refused: no real fit is run for it and the
failed gate is recorded in results/real_not_run.json. Also reproduces folder 19's owt2 TS tied p-value with folder 19's
own seed (a reproduction check, not a new test). Then applies the pre-registered decision rule (README.md).
Writes results/real_results.json. Usage: OPENBLAS_NUM_THREADS=1 python3 -P real_data.py --workers 12
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from common import (COUNTS, DATASETS, RESULTS, SCHEDULES, W96, ClusteredDesign, Design, count_values, fast_term_at,
                    load_design)

SEED, B_REAL, FAST_MIN = 20261201, 1000, 0.05


def task(args):
    ds, sched, count, kind = args
    df = load_design(ds, sched)
    N = count_values(count, df.N_nonemb, df.width)
    t0, c0 = time.time(), time.process_time()
    if kind == "e19_repro":
        r = Design(N, df.D.values, df.sd.values).bootstrap_lrt(df.y.values, B=1000,
                                                              rng=np.random.default_rng([20261127, 101]))
        return dict(key=(ds, sched, count, kind), p=r["p"], T=r["T"], B=1000, sigma_hat=r["sigma_hat"],
                    seconds=time.time() - t0, cpu_seconds=time.process_time() - c0)
    cd = ClusteredDesign(N, df.D.values, df.sd.values, df.width.values)
    key = [SEED, 900, DATASETS.index(ds), SCHEDULES.index(sched), COUNTS.index(count), 0 if kind == "re" else 1]
    r = cd.bootstrap(df.y.values, B=B_REAL, rng=np.random.default_rng(np.random.SeedSequence(key)),
                     independent=(kind == "indep"))
    f1, f2 = r["fit1"], r["fit2"]
    use2 = bool(f2.rss < f1.rss)
    widths = np.unique(df.width.values)
    fast_by_width = {str(int(w)): fast_term_at(f1, f2, float(N[df.width.values == w][0])) for w in widths[:5]}
    sd96 = float(df.sd.values[df.width.values == W96][0])
    return dict(key=(ds, sched, count, kind), T=r["T"], p=r["p"], B=B_REAL, detect=r["detect"], tau2_hat=r["tau2_hat"],
                sigma_eps2_hat=r["sigma_eps2_hat"], icc_hat=r["icc_hat"], sigma_hat=r["sigma_hat"],
                m1_coef=[float(x) for x in f1.coef], m1_exps=list(f1.exps),
                m2_coef=[float(x) for x in f2.coef] if use2 else None, m2_exps=list(f2.exps) if use2 else None,
                fast_at_w96=fast_term_at(f1, f2, float(N.min())), fast_by_width=fast_by_width, sd_at_w96=sd96,
                N_c_w96=float(N.min()), npts=int(len(N)), widths=int(len(widths)),
                seconds=time.time() - t0, cpu_seconds=time.process_time() - c0)


def decide(res, summ):
    def gated(ds, s, c):
        return summ[ds][s][c]["gated_in"]

    survive_hits, survive_alt = [], []
    for ds in DATASETS:
        for s in SCHEDULES:
            if not (gated(ds, s, "tied") and gated(ds, s, "e5_c")):
                continue
            a, b = res[f"{ds}/{s}/tied"]["re"], res[f"{ds}/{s}/e5_c"]["re"]
            if a["p"] <= 0.05 and b["p"] <= 0.05:
                if a["fast_at_w96"] >= FAST_MIN and b["fast_at_w96"] >= FAST_MIN:
                    survive_hits.append(f"{ds}/{s}")
                if a["fast_at_w96"] >= FAST_MIN or b["fast_at_w96"] >= FAST_MIN:
                    survive_alt.append(f"{ds}/{s}")
    gated_e5 = [f"{ds}/{s}" for ds in DATASETS for s in SCHEDULES if gated(ds, s, "e5_c")]
    ts_e5_both = gated("rw", "TS", "e5_c") and gated("owt2", "TS", "e5_c")
    all_e5_clear = all(res[f"{k}/e5_c"]["re"]["p"] > 0.05 for k in gated_e5)
    if survive_hits:
        verdict = "REAL FAST N TERM SURVIVES"
    elif ts_e5_both and all_e5_clear:
        verdict = "CLEARED BY CORRELATION + E5 COUNT"
    elif not gated_e5:
        verdict = "NO VERDICT"
    else:
        verdict = "CONVENTION- OR SCHEDULE-SPECIFIC"
    return dict(verdict=verdict, survive_settings=survive_hits,
                survive_settings_if_fast_term_read_at_either_count=survive_alt, gated_e5_c=gated_e5,
                ts_e5_c_gated_on_both_datasets=ts_e5_both, every_gated_e5_c_p_above_005=all_e5_clear)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    if os.environ.get("OPENBLAS_NUM_THREADS") != "1":
        raise SystemExit("set OPENBLAS_NUM_THREADS=1")
    summ = json.load(open(RESULTS / "controls_summary.json"))
    jobs, refused = [("owt2", "TS", "tied", "e19_repro")], {}
    for ds in DATASETS:
        for s in SCHEDULES:
            for c in COUNTS:
                g = summ[ds][s][c]
                if not g["gated_in"]:
                    refused[f"{ds}/{s}/{c}"] = {k: v for k, v in g["gates"].items() if not v["passed"]}
                    continue
                jobs += [(ds, s, c, "re"), (ds, s, c, "indep")]
    t0 = time.time()
    with Pool(a.workers) as pool:
        out = pool.map(task, jobs, chunksize=1)
    res = {}
    for r in out:
        ds, s, c, kind = r.pop("key")
        res.setdefault(f"{ds}/{s}/{c}", {})[kind] = r
    repro = res["owt2/TS/tied"].pop("e19_repro")
    for k in list(res):
        if not res[k]:
            res.pop(k)
    full = dict(tests=res, refused=refused, folder19_reproduction_owt2_TS_tied_independent=repro,
                decision=decide(res, summ), B=B_REAL, workers=a.workers, wall_seconds=time.time() - t0)
    json.dump(full, open(RESULTS / "real_results.json", "w"), indent=1)
    json.dump(refused, open(RESULTS / "real_not_run.json", "w"), indent=1)
    for k, v in res.items():
        print(k, "RE p=%.6f" % v["re"]["p"], "indep p=%.6f" % v["indep"]["p"], "T=%.3f" % v["re"]["T"],
              "icc=%.3f" % v["re"]["icc_hat"], "fast96=%.4f" % v["re"]["fast_at_w96"])
    print("refused:", list(refused))
    print("folder 19 reproduction:", repro and repro["p"])
    print("DECISION:", full["decision"])


if __name__ == "__main__":
    main()
