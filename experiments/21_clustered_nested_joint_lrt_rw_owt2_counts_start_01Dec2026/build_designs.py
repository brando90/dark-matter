"""Folder 21 design grids (12-01-2026): rw and owt2, schedules TS and BC, with the three parameter counts per point.

TS: tuned-short-const, one run per width, read at D / N_tied in {5, 10, 20, 40, 80} exactly as folder 19 (and folder 14's
    e2lib.ladder) does; checked for exact parity with folder 19's results/design_{rw,owt2}.csv.
BC: base-short-chinchilla (cosine decay), every run's own final validation loss at its own final token count, kept iff
    5 <= D / N_tied <= 80. Every point is a separate training run.
Weights: folder 19's seed sd (DM-2 seed_sigma.csv, log-interpolated in width). Nothing is fitted here.
Writes results/design_<ds>_<sched>.csv and results/design_parity.json. Usage: python3 -P build_designs.py
"""
import json

import numpy as np
import pandas as pd

from common import (BC_TPP, DATASETS, E19, RESULTS, TS_SLICES, count_values, interp_log, load_porian,
                    seed_sd_interp)


def ts_rows(P, ds):
    sub = P[(P.dataset == ds) & (P.hparams == "tuned") & (P.warmup == "short") & (P.decay == "const")]
    rows = []
    for k in TS_SLICES:
        for w, g in sub.groupby("width"):
            assert len(g) == 1
            r = g.iloc[0]
            target_step = k * r.N_tied / r.tok_per_step
            y = interp_log(target_step, r.steps, r.losses)
            if np.isfinite(y):
                rows.append(dict(k=k, run=int(r.run), width=float(w), depth=float(r.depth), N_nonemb=float(r.N_nonemb),
                                 N_tied=float(r.N_tied), D=float(k * r.N_tied), y=float(y)))
    return pd.DataFrame(rows).sort_values(["k", "N_tied"]).reset_index(drop=True)


def bc_rows(P, ds):
    sub = P[(P.dataset == ds) & (P.hparams == "base") & (P.warmup == "short") & (P.decay == "chinchilla")]
    rows = []
    for r in sub.itertuples():
        tpp = r.final_tokens / r.N_tied
        if BC_TPP[0] <= tpp <= BC_TPP[1]:
            rows.append(dict(k=float(tpp), run=int(r.run), width=float(r.width), depth=float(r.depth),
                             N_nonemb=float(r.N_nonemb), N_tied=float(r.N_tied), D=float(r.final_tokens),
                             y=float(r.final_loss)))
    return pd.DataFrame(rows).sort_values(["N_tied", "D"]).reset_index(drop=True)


def main():
    RESULTS.mkdir(exist_ok=True)
    P = load_porian()
    parity = {}
    for ds in DATASETS:
        sd = seed_sd_interp(ds)
        for sched, fn in (("TS", ts_rows), ("BC", bc_rows)):
            df = fn(P, ds)
            df.insert(0, "schedule", sched)
            df.insert(0, "dataset", ds)
            df["N_e5_c"] = count_values("e5_c", df.N_nonemb, df.width)
            assert np.allclose(count_values("tied", df.N_nonemb, df.width), df.N_tied, rtol=0, atol=0)
            df["sd"] = [sd(w) for w in df.width]
            df.to_csv(RESULTS / f"design_{ds}_{sched}.csv", index=False)
            print(ds, sched, len(df), "points,", df.width.nunique(), "widths, N_tied", df.N_tied.min(), "to",
                  df.N_tied.max(), ", D/N_tied", round((df.D / df.N_tied).min(), 3), "to",
                  round((df.D / df.N_tied).max(), 3), ", runs", df.run.nunique())
            if sched == "TS":
                # compare the two CSV files as written, both parsed round-trip (pandas' default parser can be 1 ulp off)
                old = pd.read_csv(E19 / "results" / f"design_{ds}.csv", float_precision="round_trip")
                new = pd.read_csv(RESULTS / f"design_{ds}_{sched}.csv", float_precision="round_trip")
                exact_cols = ["k", "width", "N_tied", "D", "y"]
                same_shape = len(old) == len(new)
                exact = bool(same_shape and all((old[c].values == new[c].values).all() for c in exact_cols))
                sd_rel = float(np.max(np.abs(old.sd.values / new.sd.values - 1))) if same_shape else float("nan")
                parity[ds] = dict(points_folder19=len(old), points_here=len(new), exact_columns=exact_cols,
                                  exact_equal=exact, sd_rows_not_bit_identical=int((old.sd.values != new.sd.values).sum()),
                                  sd_max_rel_diff=sd_rel, sd_ok=bool(sd_rel <= 1e-14))
                print(ds, "TS parity with folder 19:", "EXACT" if exact else "MISMATCH", "on", exact_cols,
                      "; sd max rel diff", sd_rel, flush=True)
    json.dump(parity, open(RESULTS / "design_parity.json", "w"), indent=1)
    if not all(v["exact_equal"] and v["sd_ok"] for v in parity.values()):
        raise SystemExit("TS parity with folder 19 failed")


if __name__ == "__main__":
    main()
