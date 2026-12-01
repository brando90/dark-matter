"""Experiment 20 real-data fits (12-01-2026). Run after controls.py; the verdict reads results/gate.json.

Scores (README.md, "Scores"): (a) largest-third size holdout with 1,000-draw paired bootstrap over held-out sizes,
(b) rolling-origin size backtests binned by N_tied ratio, (c) small-end reverse joint residual; plus in-sample
full-cloud fits for the record.
    python3 -P real_fits.py --workers 4
"""
import argparse
import json
import resource
import time
from datetime import datetime, timezone
from multiprocessing import Pool

import numpy as np
import pandas as pd

import e20lib as L

CHECK_CLOUDS = ("porian_rw_bc99", "porian_owt2_bc99")
ALL_CLOUDS = L.CLOUDS + CHECK_CLOUDS
SENS = ("e5_c_m2", "e5_c_lo", "e5_c_hi")
B_BOOT = 1000
BINS = (("1-3x", 1.0, 3.0), ("3-10x", 3.0, 10.0), (">=10x", 10.0, np.inf))
_CACHE = {}


def cloud(name):
    if name not in _CACHE:
        _CACHE[name] = L.load_cloud(name)
    return _CACHE[name]


def is_chin(name):
    return name.startswith("chinchilla")


def variants_for(name, kind):
    v = list(L.MAIN_VARIANTS)
    if kind in ("largest_third", "full"):
        v += list(SENS) + (["e5_c_emb2x"] if is_chin(name) else [])
    return v


def task_rows(t):
    name, kind, variant, k = t
    df, chin = cloud(name), is_chin(name)
    sz = L.sizes(df)
    ntied = df.groupby("size_id").N_tied.first()
    out = []
    if kind == "full":
        f, N = L.fit_variant(df, variant, sz, chin)
        return [dict(cloud=name, kind=kind, variant=variant, n_points=int(len(df) if variant != "tied_drop2"
                     else (~df.size_id.isin(sz[:2])).sum()), **f)]
    if kind == "largest_third":
        train = sz[:L.n_train_largest_third(len(sz))]
    elif kind == "rolling":
        train = sz[:k]
    elif kind == "reverse":
        if chin:
            train = [s for s in sz if df[df.size_id == s].N_reported.iloc[0] >= 200e6]
        else:
            train = [s for s in sz if s >= 288]
    hm = ~df.size_id.isin(train).values
    if kind == "rolling":
        hm &= (df.N_tied.values > ntied[train].max())
    f, N = L.fit_variant(df, variant, train, chin)
    pred = L.predict(L.params(f), N[hm], df.D.values[hm])
    sub = df[hm]
    maxtr = float(ntied[train].max())
    for j, r in enumerate(sub.itertuples()):
        out.append(dict(cloud=name, kind=kind, variant=variant, k=k, size_id=r.size_id, N_tied=r.N_tied, D=r.D,
                        y=r.y, pred=pred[j], err=pred[j] - r.y, ratio=r.N_tied / maxtr,
                        fit_E=f["E"], fit_A=f["A"], fit_alpha=f["alpha"], fit_B=f["B"], fit_beta=f["beta"],
                        fit_rmse_in=f["rmse_in"]))
    return out


def tasks():
    t = []
    for name in ALL_CLOUDS:
        m = len(L.sizes(cloud(name)))
        for v in variants_for(name, "full"):
            t.append((name, "full", v, -1))
            t.append((name, "largest_third", v, -1))
        for v in L.MAIN_VARIANTS:
            t.append((name, "reverse", v, -1))
            for k in range(6, m):
                if v == "tied_drop2" and k < 8:
                    continue
                t.append((name, "rolling", v, k))
    return t


def boot_largest_third(lt):
    """Per cloud: RMSE / macro-RMSE per variant with intervals, and paired differences, resampling held-out sizes."""
    rows = []
    for ci, (name, g) in enumerate(lt.groupby("cloud", sort=False)):
        held = sorted(g.size_id.unique())
        rng = np.random.default_rng([L.SEED, ci])
        draws = [rng.choice(held, size=len(held), replace=True) for _ in range(B_BOOT)]
        stats = {}
        for v, gv in g.groupby("variant"):
            e_by = {s: gv[gv.size_id == s].err.values for s in held}
            pt, mac = [], []
            for dr in draws:
                e = np.concatenate([e_by[s] for s in dr])
                pt.append(L.rmse(e))
                mac.append(float(np.sqrt(np.mean([np.mean(e_by[s] ** 2) for s in dr]))))
            stats[v] = (np.array(pt), np.array(mac))
            rows.append(dict(cloud=name, variant=v, n_held_sizes=len(held), n_held_points=len(gv),
                             rmse=L.rmse(gv.err.values), macro_rmse=L.macro_rmse(gv.err.values, gv.size_id.values),
                             rmse_lo=np.percentile(pt, 2.5), rmse_hi=np.percentile(pt, 97.5),
                             macro_lo=np.percentile(mac, 2.5), macro_hi=np.percentile(mac, 97.5),
                             mean_err=float(gv.err.mean())))
        base = pd.DataFrame([r for r in rows if r["cloud"] == name]).set_index("variant")
        for v in [x for x in stats if x != "tied"]:
            for ref in ("tied", "tied_drop2"):
                if v == ref:
                    continue
                dpt = stats[v][0] - stats[ref][0]
                dmac = stats[v][1] - stats[ref][1]
                rows.append(dict(cloud=name, variant=f"{v}-minus-{ref}", n_held_sizes=len(held),
                                 n_held_points=int(base.loc[v, "n_held_points"]),
                                 rmse=base.loc[v, "rmse"] - base.loc[ref, "rmse"],
                                 macro_rmse=base.loc[v, "macro_rmse"] - base.loc[ref, "macro_rmse"],
                                 rmse_lo=np.percentile(dpt, 2.5), rmse_hi=np.percentile(dpt, 97.5),
                                 macro_lo=np.percentile(dmac, 2.5), macro_hi=np.percentile(dmac, 97.5),
                                 mean_err=np.nan))
    return pd.DataFrame(rows)


def rolling_bins(ro):
    ent = ro.groupby(["cloud", "variant", "k", "size_id"]).agg(ratio=("ratio", "first"),
                                                               rmse=("err", lambda e: L.rmse(e.values))).reset_index()
    rows = []
    for (name, v), g in ent.groupby(["cloud", "variant"]):
        for b, lo, hi in BINS:
            x = g[(g.ratio >= lo) & (g.ratio < hi)]
            rows.append(dict(cloud=name, variant=v, bin=b, entries=len(x),
                             median_rmse=float(x.rmse.median()) if len(x) else np.nan))
    piv = ent.pivot_table(index=["cloud", "k", "size_id", "ratio"], columns="variant", values="rmse").reset_index()
    for name, g in piv.groupby("cloud"):
        for b, lo, hi in BINS:
            x = g[(g.ratio >= lo) & (g.ratio < hi)]
            gain = (x["tied"] - x["e5_c"]).values
            rows.append(dict(cloud=name, variant="gain_tied_minus_e5_c", bin=b, entries=len(x),
                             median_rmse=float(np.median(gain)) if len(x) else np.nan,
                             wins=int((gain > 0).sum()), losses=int((gain < 0).sum())))
            y = x.dropna(subset=["tied_drop2"])
            d2 = (y["e5_c"] - y["tied_drop2"]).values
            rows.append(dict(cloud=name, variant="e5_c_minus_tied_drop2", bin=b, entries=len(y),
                             median_rmse=float(np.median(d2)) if len(y) else np.nan,
                             wins=int((d2 < 0).sum()), losses=int((d2 > 0).sum())))
    return ent, pd.DataFrame(rows)


def reverse_summary(rv):
    rv = rv.copy()
    rv["resid"] = -rv.err   # observed minus predicted
    rows = []
    for (name, v), g in rv.groupby(["cloud", "variant"]):
        rows.append(dict(cloud=name, variant=v, size_id="pooled", N_tied=np.nan, n_points=len(g),
                         mean_resid=float(g.resid.mean())))
        for s, gs in g.groupby("size_id"):
            rows.append(dict(cloud=name, variant=v, size_id=s, N_tied=gs.N_tied.iloc[0], n_points=len(gs),
                             mean_resid=float(gs.resid.mean())))
    return pd.DataFrame(rows)


def verdict(lt_sum, gate):
    r = lt_sum.set_index(["cloud", "variant"]).rmse
    imp = {c: float(r[(c, "tied")] - r[(c, "e5_c")]) for c in L.PORIAN_CLOUDS}
    gap = {c: float(r[(c, "e5_c")] - r[(c, "tied_drop2")]) for c in L.PORIAN_CLOUDS}
    chin = float(r[("chinchilla_clean234", "e5_c")] - r[("chinchilla_clean234", "tied")])
    wins = sum(v > 0 for v in imp.values())
    c1 = wins == 4 and float(np.median(list(imp.values()))) >= 0.005
    c2 = float(np.median(list(gap.values()))) <= 0.005
    c3 = chin <= 0.002
    rule = "PASS (E5 COUNT + JOINT TERM RESTORES FORECAST)" if (c1 and c2 and c3) else \
        "FAIL (" + ", ".join(n for n, ok in (("condition 1", c1), ("condition 2", c2), ("condition 3", c3)) if not ok) + ")"
    final = rule if gate["gate_pass"] else "UNRESOLVED (control gate failed)"
    return dict(final_verdict=final, rule_outcome_descriptive=rule, gate_pass=gate["gate_pass"],
                c1_improvement_tied_minus_e5=imp, c1_wins=wins, c1_median=float(np.median(list(imp.values()))),
                c1_holds=c1, c2_gap_e5_minus_drop2=gap, c2_median=float(np.median(list(gap.values()))), c2_holds=c2,
                c3_chin_e5_minus_tied=chin, c3_holds=c3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    t0, start = time.time(), datetime.now(timezone.utc).isoformat()
    hashes = L.input_hashes()
    gate = json.loads((L.HERE / "results" / "gate.json").read_text())
    T = tasks()
    with Pool(a.workers) as pool:
        out = pool.map(task_rows, T, chunksize=2)
    rows = [r for o in out for r in o]
    full = pd.DataFrame([r for r in rows if r["kind"] == "full"]).drop(columns="kind")
    pts = pd.DataFrame([r for r in rows if r["kind"] != "full"])
    R = L.HERE / "results"
    full.to_csv(R / "full_fits.csv", index=False)
    lt = pts[pts.kind == "largest_third"].drop(columns=["kind", "k"])
    lt.to_csv(R / "largest_third_predictions.csv", index=False)
    lt_sum = boot_largest_third(lt)
    lt_sum.to_csv(R / "largest_third.csv", index=False)
    ro = pts[pts.kind == "rolling"]
    ent, bins = rolling_bins(ro)
    ent.to_csv(R / "rolling_entries.csv", index=False)
    bins.to_csv(R / "rolling_bins.csv", index=False)
    rv = pts[pts.kind == "reverse"].drop(columns=["kind", "k"])
    rv.to_csv(R / "reverse_predictions.csv", index=False)
    reverse_summary(rv).to_csv(R / "reverse_residual.csv", index=False)
    v = verdict(lt_sum, gate)
    (R / "verdict.json").write_text(json.dumps(v, indent=1) + "\n")
    ru_s, ru_c = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    L.record_env("real_fits", dict(utc_start=start, utc_end=datetime.now(timezone.utc).isoformat(),
                                   wall_seconds=time.time() - t0, workers=a.workers, fits=len(T),
                                   bootstrap_draws=B_BOOT,
                                   cpu_seconds=ru_s.ru_utime + ru_s.ru_stime + ru_c.ru_utime + ru_c.ru_stime,
                                   input_sha256=hashes))
    print(json.dumps(v, indent=1))


if __name__ == "__main__":
    main()
