"""Experiment 22 (12-01-2026): real E5 phase-1 analysis. Run after controls.py (reads results/controls_summary.json).

    OPENBLAS_NUM_THREADS=1 python real.py [--B 500] [--workers 6]

Steps (all outputs in results/):
  0. reproduction: const@20 M1 profile on [0, 3] step 0.01 must give folder 11's analysis.json M1 c and RSS to 1e-9
     (both with this folder's copy of the fitter and with folder 11's own analyze.py, imported without bytecode)
  1. check 1: M1 c profile on [-0.07, 1.5] step 0.005 + bounded refinement (floor -0.081) on all 7 slices
  2. check 2: per-width c_w vs shared c, nested bootstrap LRT, const@20 and cool@20
  3. check 3: per-budget c_r vs shared c, cool@{5,10,20} (verdict, dBIC) and const@{2.5,5,10,20} (descriptive)
  4. check 4: joint M1_joint vs M2_joint on the 90 cool points, c fixed at 0.016594 (primary) and re-profiled
  5. T0 (untied - tied, paired by seed) on all 7 slices; tying-only c_tie(vocab, slice) normalized by the local body slope
  6. verdict.json and run_environment.json
"""
import argparse
import csv
import importlib.util
import json
import os
import platform
import socket
import sys
import time
from multiprocessing import Pool

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import scipy  # noqa: E402
from scipy import stats  # noqa: E402

import common as C  # noqa: E402
import lrt  # noqa: E402

SEED = 20261201
COOL = ["cool@5", "cool@10", "cool@20"]
CONST = ["const@2.5", "const@5", "const@10", "const@20"]
SET_BOX = (-0.07, 0.10)


def jdump(obj, name):
    with open(C.RESULTS / name, "w") as fh:
        json.dump(obj, fh, indent=1, default=float)


# ---------------------------------------------------------------- 0. reproduction

def reproduction(ev):
    with open(C.ANALYSIS_JSON, "r") as fh:
        ref = json.load(fh)["primary"]["fit"]["M1"]
    P = C.slice_points(ev, "const@20")
    _, c, rss = C.profile_m1(P, C.C_GRID_REPRO)
    spec = importlib.util.spec_from_file_location("e5_analyze_readonly", C.E5 / "analyze.py")
    A = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(A)          # sys.dont_write_bytecode is set in common: nothing is written in folder 11
    rows = A.load_runs([str(C.RAW)])
    fa = A.fit_full(A.points(A.cell_table(rows, "const")))["M1"]
    out = dict(ref_c=ref["c"], ref_rss=ref["rss"], copy_c=c, copy_rss=rss, analyze_c=fa["c"], analyze_rss=fa["rss"],
               abs_diff_copy_c=abs(c - ref["c"]), abs_diff_copy_rss=abs(rss - ref["rss"]),
               abs_diff_analyze_c=abs(fa["c"] - ref["c"]), abs_diff_analyze_rss=abs(fa["rss"] - ref["rss"]))
    out["pass_1e-9"] = bool(max(out["abs_diff_copy_c"], out["abs_diff_copy_rss"], out["abs_diff_analyze_c"],
                                out["abs_diff_analyze_rss"]) <= 1e-9)
    return out


# ---------------------------------------------------------------- 1. profiles

def check1(Pd, write=True):
    rows, summ = [], {}
    ext = np.round(np.arange(-0.080, -0.0699, 0.0025), 4)
    for nm in C.SLICES:
        P = Pd[nm]
        vals0, c, rss = C.profile_m1(P, C.C_GRID, floor=C.C_FLOOR)
        n = len(P["y"])
        # the set is read on the 0.005 grid plus the refined minimum and a 0.0005-step local grid within +-0.02 of it
        # (inside [-0.07, 1.5]), so a set narrower than one grid step is not lost between grid points
        loc = np.round(np.arange(max(c - 0.02, C.C_GRID[0]), min(c + 0.02, C.C_GRID[-1]) + 1e-12, 0.0005), 5)
        loc = np.setdiff1d(np.append(loc, c), C.C_GRID)
        grid = np.concatenate([C.C_GRID, loc])
        vals = np.concatenate([vals0, [C.m1_rss(x, P) for x in loc]])
        o = np.argsort(grid)
        grid, vals = grid[o], vals[o]
        ivs = C.profile_set(grid, vals, rss, n)
        lo_ext = None
        if ivs and ivs[0][2]:                       # set runs into the lower grid end: look below -0.07
            ev_ = np.array([C.m1_rss(x, P) for x in ext[:-1]])
            g2 = np.concatenate([ext[:-1], grid])
            ivs2 = C.profile_set(g2, np.concatenate([ev_, vals]), rss, n)
            lo_ext = ivs2[0][0]
        f = C.fit1g(C.n_of(c, P["ne"], P["emb"]), P["grp"], 3, P["y"])
        lo = min(iv[0] for iv in ivs) if lo_ext is None else lo_ext
        hi = max(iv[1] for iv in ivs)
        inside = bool(lo >= SET_BOX[0] - 1e-12 and hi <= SET_BOX[1] and not ivs[-1][3])
        excl = bool(all(not (iv[0] <= x <= iv[1]) for iv in ivs for x in (0.5, 1.0)))
        summ[nm] = dict(c=c, rss=rss, npts=n, alpha=f["alpha"], A=f["a"], E=dict(zip(C.VOCABS, f["E"].tolist())),
                        set=[dict(lo=a, hi=b, hits_low_grid_end=e1, hits_high_grid_end=e2) for a, b, e1, e2 in ivs],
                        set_lo_extended_below_grid=lo_ext, set_lo=lo, set_hi=hi, n_intervals=len(ivs),
                        inside_box=inside, excludes_0p5_and_1=excl, pass_=bool(inside and excl))
        stat = n * np.log(np.maximum(vals, 1e-300) / rss)
        rows += [dict(slice=nm, c=float(x), rss=float(v), stat=float(s)) for x, v, s in zip(grid, vals, stat)]
    if write:
        with open(C.RESULTS / "check1_profiles.csv", "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=["slice", "c", "rss", "stat"])
            wr.writeheader()
            wr.writerows(rows)
    return summ


# ---------------------------------------------------------------- 2-4. tests (parallel)

_G = {}


def _init():
    ev = C.load_evals()
    _G["Pd"] = {nm: C.slice_points(ev, nm) for nm in C.SLICES}
    _G["J"] = C.joint_points(ev)


def run_test(task):
    name, B = task
    t0 = time.process_time()
    Pd, J = _G["Pd"], _G["J"]
    if name.startswith("width_"):
        nm = name.split("_")[1]
        r = lrt.lrt_width(Pd[nm], Pd[nm]["y"], B, [SEED, 3, 0, C.SLICES.index(nm)])
    elif name == "budget_cool":
        r = lrt.lrt_budget([Pd[n] for n in COOL], [Pd[n]["y"] for n in COOL], B, [SEED, 3, 1, 0])
    elif name == "budget_const":
        r = lrt.lrt_budget([Pd[n] for n in CONST], [Pd[n]["y"] for n in CONST], B, [SEED, 3, 1, 1])
    elif name == "joint_fixed_c":
        r = lrt.lrt_joint(J, J["y"], B, [SEED, 3, 2, 0], c=C.C_JOINT)
    else:
        r = lrt.lrt_joint(J, J["y"], B, [SEED, 3, 2, 1], c=None)
    r["cpu_s"] = time.process_time() - t0
    return name, r


# ---------------------------------------------------------------- 5. T0 and c_tie

def t0_table(Pd):
    rows = []
    for nm in C.SLICES:
        P = Pd[nm]
        idx = {k: i for i, k in enumerate(P["keys"])}
        for w in C.WIDTHS:
            for V in C.VOCABS:
                u, t = P["seeds"][idx[(w, V, "untied")]], P["seeds"][idx[(w, V, "tied")]]
                s = sorted(set(u) & set(t))
                d = np.array([u[k] - t[k] for k in s])
                row = dict(slice=nm, width=w, V=V, n_pairs=len(d), seeds=" ".join(map(str, s)), T0=float(d.mean()),
                           lo=None, hi=None, per_seed=" ".join(f"{x:+.6f}" for x in d))
                if len(d) >= 2:
                    h = float(stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
                    row.update(lo=row["T0"] - h, hi=row["T0"] + h)
                rows.append(row)
    return rows


def c_tie(Pd, t0rows):
    """Per (vocab, slice): local body slope s(w) = dL/dN_nonemb from a 1-term fit of the TIED ladder of that vocab
    (y = E + A n^-alpha, n = N_nonemb / 1e6, 5 widths); untying adds V w parameters, so T0 ~ s V w c_tie;
    c_tie = sum(T0 x) / sum(x^2), x = s V w (least squares through 0 over the 5 widths). Within one vocab and width
    the E_g intercept cancels, so c_tie is free of the cross-vocab E_g / c trade-off."""
    out, per = [], []
    for nm in C.SLICES:
        P = Pd[nm]
        idx = {k: i for i, k in enumerate(P["keys"])}
        for V in C.VOCABS:
            ii = [idx[(w, V, "tied")] for w in C.WIDTHS]
            n = P["ne"][ii] / 1e6
            f = C.fit1g(n, np.zeros(5, int), 1, P["y"][ii])
            s = -f["alpha"] * f["a"] * n ** (-f["alpha"] - 1) / 1e6
            x = s * V * np.array(C.WIDTHS)
            T = np.array([next(r for r in t0rows if r["slice"] == nm and r["width"] == w and r["V"] == V)["T0"]
                          for w in C.WIDTHS])
            est = float((T @ x) / (x @ x))
            row = dict(slice=nm, V=V, c_tie=est, tied_ladder_alpha=f["alpha"], tied_ladder_A=f["a"],
                       tied_ladder_E=float(f["E"][0]), tied_ladder_rss=f["rss"], lo=None, hi=None, per_seed="")
            for w, xi, Ti, si in zip(C.WIDTHS, x, T, s):
                per.append(dict(slice=nm, V=V, width=w, T0=float(Ti), slope_per_param=float(si), x=float(xi),
                                c_tie_width=float(Ti / xi)))
            if nm.startswith("const"):
                cs = []
                for sd in (0, 1, 2):
                    Ts = np.array([P["seeds"][idx[(w, V, "untied")]][sd] - P["seeds"][idx[(w, V, "tied")]][sd]
                                   for w in C.WIDTHS])
                    cs.append(float((Ts @ x) / (x @ x)))
                cs = np.array(cs)
                h = float(stats.t.ppf(0.975, 2) * cs.std(ddof=1) / np.sqrt(3))
                row.update(lo=float(cs.mean() - h), hi=float(cs.mean() + h), per_seed=" ".join(f"{v:+.5f}" for v in cs))
            out.append(row)
    return out, per


def write_csv(rows, name):
    with open(C.RESULTS / name, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


# ---------------------------------------------------------------- 6. verdict

def verdict(c1, tests, ctrl):
    def ctrl_ok(t):
        return bool(ctrl[t]["passed"])
    chk = {}
    chk["1"] = dict(status="PASS" if all(v["pass_"] for v in c1.values()) else "FAIL",
                    failing_slices=[k for k, v in c1.items() if not v["pass_"]])
    st2 = {}
    for nm in ("const@20", "cool@20"):
        t = tests[f"width_{nm}"]
        if not ctrl_ok(f"width_{nm}"):
            st2[nm] = "UNRESOLVED (control failed)"
        else:
            st2[nm] = "PASS" if (t["p"] > 0.05 and t["dBIC"] <= 0) else "FAIL"
    chk["2"] = dict(status="PASS" if all(v == "PASS" for v in st2.values()) else
                    ("FAIL" if any(v == "FAIL" for v in st2.values()) else "UNRESOLVED (control failed)"), per_slice=st2)
    t = tests["budget_cool"]
    chk["3"] = dict(status="UNRESOLVED (control failed)" if not ctrl_ok("budget_cool") else
                    ("PASS" if t["dBIC"] <= 0 else "FAIL"), dBIC=t["dBIC"], p=t["p"])
    t = tests["joint_fixed_c"]
    chk["4"] = dict(status="UNRESOLVED (control failed)" if not ctrl_ok("joint_fixed_c") else
                    ("PASS" if t["p"] > 0.05 else "FAIL"), p_fixed=t["p"], p_reprofiled=tests["joint_reprofiled_c"]["p"])
    if all(v["status"] == "PASS" for v in chk.values()):
        v = "PASS (NEAR-ZERO INVARIANT EMBEDDING WEIGHT + CLEAN SMALL-END JOINT SURFACE)"
    else:
        broke = [k for k, x in chk.items() if x["status"] != "PASS"]
        v = "FAIL (check " + ", ".join(f"{k}: {chk[k]['status']}" for k in broke) + ")"
    return dict(verdict=v, checks=chk)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=500)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    w0, c0 = time.time(), time.process_time()
    os.makedirs(C.RESULTS, exist_ok=True)
    with open(C.RESULTS / "controls_summary.json", "r") as fh:
        ctrl = json.load(fh)                         # controls must exist before any real verdict is formed
    ev = C.load_evals()
    Pd = {nm: C.slice_points(ev, nm) for nm in C.SLICES}
    rep = reproduction(ev)
    jdump(rep, "reproduction.json")
    if not rep["pass_1e-9"]:
        raise SystemExit(f"reproduction failed: {rep}")
    c1 = check1(Pd)
    jdump(c1, "check1_summary.json")
    names = ["width_const@20", "width_cool@20", "budget_cool", "budget_const", "joint_fixed_c", "joint_reprofiled_c"]
    with Pool(a.workers, initializer=_init) as pool:
        res = dict(pool.map(run_test, [(n, a.B) for n in names], chunksize=1))
    jdump({k: res[k] for k in names[:2]}, "check2_width.json")
    # cross-check: per-slice alternative RSS of the budget tests vs check 1's profile minima
    for k, nms in (("budget_cool", COOL), ("budget_const", CONST)):
        res[k]["check1_sum_of_profile_minima"] = float(sum(c1[n]["rss"] for n in nms))
    jdump({k: res[k] for k in ("budget_cool", "budget_const")}, "check3_budget.json")
    jdump({k: res[k] for k in ("joint_fixed_c", "joint_reprofiled_c")}, "check4_joint.json")
    t0rows = t0_table(Pd)
    write_csv(t0rows, "t0_all_slices.csv")
    ct, ctw = c_tie(Pd, t0rows)
    write_csv(ct, "c_tie.csv")
    write_csv(ctw, "c_tie_per_width.csv")
    v = verdict(c1, res, ctrl)
    jdump(v, "verdict.json")
    # environment and cost
    with open(C.RESULTS / "controls_timing.json", "r") as fh:
        ct_t = json.load(fh)
    sha, nfiles = C.manifest_sha256()
    env = dict(date="12-01-2026", host=socket.gethostname(), platform=platform.platform(), python=sys.version.split()[0],
               numpy=np.__version__, scipy=scipy.__version__, openblas_num_threads=os.environ.get("OPENBLAS_NUM_THREADS"),
               workers=a.workers, B_real=a.B, input_result_json_files=nfiles, input_manifest_sha256=sha,
               input_manifest_rule="sha256 over sorted lines '<repo-relative path>  <sha256 of file>' joined by newline",
               real_wall_s=time.time() - w0, real_parent_cpu_s=time.process_time() - c0,
               real_worker_cpu_s=float(sum(r["cpu_s"] for r in res.values())),
               controls_wall_s=ct_t["wall_s"], controls_worker_cpu_s=ct_t["worker_cpu_s"],
               controls_parent_cpu_s=ct_t["parent_cpu_s"])
    env["total_cpu_core_hours"] = (env["real_parent_cpu_s"] + env["real_worker_cpu_s"] + env["controls_worker_cpu_s"]
                                   + env["controls_parent_cpu_s"]) / 3600
    jdump(env, "run_environment.json")
    print(json.dumps(v, indent=1))
    print(json.dumps({k: dict(T=r["T"], p=r["p"], dBIC=r["dBIC"]) for k, r in res.items()}, indent=1))


if __name__ == "__main__":
    main()
