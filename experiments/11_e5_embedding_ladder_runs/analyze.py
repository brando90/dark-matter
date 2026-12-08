"""E5 / DM-4 analysis, as fixed in ../dm2_real_ladders/PREREG.md ("DM-4 addendum", Amendments 1-2). Written 2026-11-30.

    python analyze.py --runs raw/phase1 [--runs raw/phase2 ...] --out out/phase1 [--nboot 1000] [--workers 4]
    python analyze.py --runs <dir> --out <dir> --nboot 0          # fits, T0, gates, no bootstrap (fast)

Reads every `run<idx>/result.json` under each --runs dir (train.py's format; partial data is fine, each cell reports its n),
and writes `analysis.json` and `analysis.md` in --out:
  * points: seed-mean y per (body, vocab, tie) at D/N = 20 from the const leg (primary) and from cool@20 (replication)
  * T0 (model-free): untied minus tied per body and vocab, paired by seed, mean and t-interval
  * M1 / M2 by variable projection, c profiled on [0, 3] step 0.01, one intercept E_g per vocab group g (8k / 32k / 50k),
    non-negative E_g, A, B, beta > alpha (same grids and refinement as fitlib / dm3)
  * P1 (95% profile set of c under M2 is one interval of width <= 0.5), P2 (Wald z(B) > 2, dBIC(M1 vs M2) > 2, bootstrap
    z > 2), P3 (reverse ladder, needs phase 2), gates G1 / G2, tokenizer-family control, LR check
  * the verdict by the PREREG decision rule; after phase 1 only it is an interim c statement, never a verdict
Needs numpy and scipy. Analysis code: written 2026-11-30 by ub9sc (Claude Code, claude-sonnet-5-5).
2026-12-07 (AT-3922): the linear step is now a true non-negative least-squares solve (scipy NNLS; `--solver legacy` is the
2026-11-30 rule that threw away any solution with a negative coefficient and made B = 0 look like the optimum); the 2-term
refinement always runs and starts at the delta bound too; the bootstrap, P3 and verdict are also computed for cool@20 (own
phase-2 bodies only). Code and fix by ub9sc (Claude Code, claude-sonnet-5-5).
"""
import argparse
import csv
import glob
import itertools
import json
import math
import os
import sys
from multiprocessing import Pool

import numpy as np
from scipy import stats
from scipy.optimize import minimize, minimize_scalar, nnls

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "dm2_real_ladders"))
import fitlib as F  # noqa: E402  (ALPHA_GRID, A2_GRID, D2_GRID, bic: DM-1..3's grids and BIC)

SOLVER = "nnls"                      # "nnls" (true non-negative least squares, AT-3922) or "legacy" (reject any solution with a negative coefficient)
N_REF = 1e6
CHI2_95 = 3.841
C_GRID = np.round(np.arange(0, 3.0001, 0.01), 3)
C_GRID_BOOT = np.round(np.arange(0, 3.0001, 0.05), 3)
BODY = {128: dict(lr=0.0115, nonemb=1048576), 160: dict(lr=0.0105), 224: dict(lr=0.0090), 288: dict(lr=0.0080),
        320: dict(lr=0.0074), 384: dict(lr=0.0068), 480: dict(lr=0.0059), 576: dict(lr=0.0051), 640: dict(lr=0.0047),
        704: dict(lr=0.0043)}
PHASE1_WIDTHS = [128, 160, 224, 288, 320]
LARGE_NONEMB_MIN = 17.6e6            # P3: bodies w384 and up (N_nonemb 17,694,720; w320 has 12,533,760)
G1_BARS = {128: (4.695, 4.795, 4.796, 0.051), 160: (4.501, 4.601, 4.598, 0.047)}   # raw seed-mean window (Amendment 2), Porian, slice offset
PORIAN_Y = {128: 4.796, 160: 4.598, 224: 4.335, 288: 4.169, 320: 4.045, 480: 3.771}
EVAL_COOL = "cool@20"


# ---------------------------------------------------------------- loading

def load_runs(dirs):
    """-> list of dict, one per finished eval: width, V, vocab_name, tie, seed, idx, nonemb, emb, kind, tpp, y, lr, lr_mult."""
    out, seen = [], set()
    for d in dirs:
        for p in sorted(glob.glob(os.path.join(d, "**", "result.json"), recursive=True)):
            r = json.load(open(p))
            m, a = r["meta"], r["meta"]["args"]
            key = os.path.realpath(p)
            if key in seen:
                continue
            seen.add(key)
            w, lr = int(a["width"]), float(a["lr"])
            for e in r["evals"]:
                out.append(dict(idx=int(a["index"]), width=w, V=int(m["V"]), vocab_name=a["vocab_name"],
                                tie="tied" if m["tied"] else "untied", seed=int(a["seed"]), nonemb=float(m["N_nonemb"]),
                                emb=float(m["N_emb"]), kind=e["kind"], tpp=float(e["tpp"]), y=float(e["y"]),
                                lr=lr, lr_mult=lr / BODY[w]["lr"], path=p))
    return out


def is_main(r):
    """A main-design point: body LR x1 and not the own-BPE 50k tokenizer control."""
    return abs(r["lr_mult"] - 1) < 1e-6 and r["vocab_name"] != "bpe50k"


def cell_table(rows, kind, tpp=20.0):
    """points keyed (width, V, tie): dict(ys=[per seed], nonemb, emb). Only main-design rows of that kind at tpp."""
    cells = {}
    for r in rows:
        if is_main(r) and r["kind"] == kind and abs(r["tpp"] - tpp) < 1e-9:
            c = cells.setdefault((r["width"], r["V"], r["tie"]), dict(ys={}, nonemb=r["nonemb"], emb=r["emb"]))
            c["ys"][r["seed"]] = r["y"]
    return cells


def points(cells):
    """sorted arrays: nt (N_total), ne (N_nonemb), y (seed mean), grp (V), tag, per-seed lists."""
    keys = sorted(cells)
    P = dict(key=keys, ne=np.array([cells[k]["nonemb"] for k in keys]),
             emb=np.array([cells[k]["emb"] for k in keys]), grp=np.array([k[1] for k in keys]),
             y=np.array([np.mean(list(cells[k]["ys"].values())) for k in keys]),
             seeds=[list(cells[k]["ys"].values()) for k in keys])
    return P


# ---------------------------------------------------------------- fits (group intercepts, c profiled)

def n_of(c, ne, emb):
    return (ne + c * emb) / N_REF


def _design(n, grp_idx, G, alphas, betas=None):
    """X (grid, npts, G + 1 [+ 1]): group indicators, n^-alpha [, n^-beta]."""
    gi = np.zeros((len(n), G))
    gi[np.arange(len(n)), grp_idx] = 1.0
    cols = [np.broadcast_to(gi, (len(alphas),) + gi.shape), (n[None, :] ** -alphas[:, None])[..., None]]
    if betas is not None:
        cols.append((n[None, :] ** -betas[:, None])[..., None])
    return np.concatenate(cols, axis=2)


def _nnls_enum(X, y):
    """Reference NNLS by support enumeration (independent of scipy): for the rows whose unconstrained solution has a negative
    coefficient, the optimum is the unconstrained least-squares solution on some support (KKT), so the best feasible one over
    all supports is the constrained minimum. Used by test checks (k <= 6), not by the fits."""
    coef, rss = F._solve(X, y)
    bad = (coef < 0).any(1)
    if not bad.any():
        return coef, rss
    k = X.shape[2]
    Xb = X[bad]
    best_rss = np.full(Xb.shape[0], float(y @ y))          # all-zero support
    best_coef = np.zeros((Xb.shape[0], k))
    for mask in itertools.product((0, 1), repeat=k):
        idx = [j for j in range(k) if mask[j]]
        if not idx or len(idx) == k:
            continue
        c, r = F._solve(Xb[:, :, idx], y)
        ok = (c >= 0).all(1) & (r < best_rss)
        if ok.any():
            best_rss[ok] = r[ok]
            full = np.zeros((int(ok.sum()), k))
            full[:, idx] = c[ok]
            best_coef[ok] = full
    coef, rss = coef.copy(), rss.copy()
    coef[bad], rss[bad] = best_coef, best_rss
    return coef, rss


def _nnls_batched(X, y):
    """True non-negative least squares for a batch: X (g, n, k), y (n,) -> coefficients (g, k) >= 0, RSS (g,).
    Rows whose unconstrained solution is already >= 0 are optimal as is; the others go through scipy's active-set NNLS
    (Lawson-Hanson), which solves min ||X c - y|| s.t. c >= 0 exactly (checked against _nnls_enum in tests)."""
    coef, rss = F._solve(X, y)
    for i in np.flatnonzero((coef < 0).any(1)):
        c, rn = nnls(X[i], y, maxiter=50 * X.shape[2])
        coef[i], rss[i] = c, rn * rn
    return coef, rss


def _prof(n, gx, G, y, alphas, betas=None):
    X = _design(n, gx, G, np.atleast_1d(alphas), None if betas is None else np.atleast_1d(betas))
    if SOLVER == "legacy":
        coef, rss = F._solve(X, y)
        return coef, np.where((coef < 0).any(1), np.inf, rss)
    return _nnls_batched(X, y)


def fit1g(n, gx, G, y):
    coef, rss = _prof(n, gx, G, y, F.ALPHA_GRID)
    i = int(np.argmin(rss))
    if not np.isfinite(rss[i]):
        return None
    lo, hi = F.ALPHA_GRID[max(i - 1, 0)], F.ALPHA_GRID[min(i + 1, len(F.ALPHA_GRID) - 1)]
    r = minimize_scalar(lambda al: _prof(n, gx, G, y, al)[1][0], bounds=(lo, hi), method="bounded", options={"xatol": 1e-7})
    al = r.x if r.fun <= rss[i] else F.ALPHA_GRID[i]
    c, s = _prof(n, gx, G, y, al)
    return dict(E=c[0, :G], a=float(c[0, G]), alpha=float(al), rss=float(s[0]))


def fit2g(n, gx, G, y, f1, coarse=False):
    """2-term fit over (alpha, delta = beta - alpha); b = 0 (the 1-term fit) allowed, so RSS_2 <= RSS_1.
    Grid over (alpha, delta) then Nelder-Mead (delta in (0.005, 4.0), the PREREG-era bound). With the true NNLS solver the
    refinement always runs, from the best grid point and from (alpha_M1, delta 3.9): the optimum can sit at the delta bound,
    where a grid ending at delta 3.0 never looks (AT-3922); the grid gets two extra delta values (3.5, 3.999) for that."""
    A, D = (F.A2_GRID[::2], F.D2_GRID[::2]) if coarse else (F.A2_GRID, F.D2_GRID)
    if SOLVER != "legacy":
        D = np.concatenate([D, [3.5, 3.999]])
    AA, DD = np.meshgrid(A, D, indexing="ij")
    aa, dd = AA.ravel(), DD.ravel()
    coef, rss = _prof(n, gx, G, y, aa, aa + dd)
    i = int(np.argmin(rss))
    best = dict(E=f1["E"], a=f1["a"], alpha=f1["alpha"], b=0.0, beta=f1["alpha"] + 1.0, rss=f1["rss"])

    def obj(p):
        if not (0.005 < p[0] < 2.5 and 0.005 < p[1] < 4.0):
            return 1e9
        v = _prof(n, gx, G, y, p[0], p[0] + p[1])[1][0]
        return v if np.isfinite(v) else 1e9

    if SOLVER == "legacy":
        starts = [(aa[i], dd[i])] if np.isfinite(rss[i]) and rss[i] < best["rss"] else []
    else:
        starts = [(aa[i], dd[i]), (min(max(f1["alpha"], 0.01), 2.4), 3.9)]
        starts.append((min(max(f1["alpha"], 0.01), 2.4), 3.999))   # the delta-bound face (QA 2026-12-07 M1: one start missed it in bootstrap refits)
    for st in starts:
        r = minimize(obj, list(st), method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-14, "maxiter": 1500})
        p = r.x if (SOLVER != "legacy" or r.fun < rss[i]) and r.fun < 1e8 else np.array(st)
        if not (0.005 < p[0] < 2.5 and 0.005 < p[1] < 4.0):
            continue
        c, s = _prof(n, gx, G, y, p[0], p[0] + p[1])
        if np.isfinite(s[0]) and s[0] < best["rss"]:
            best = dict(E=c[0, :G], a=float(c[0, G]), alpha=float(p[0]), b=float(c[0, G + 1]), beta=float(p[0] + p[1]),
                        rss=float(s[0]))
    return best


def wald_b(n, gx, G, y, f2, drop_bound=False):
    """Wald z for B in (E_g, a, alpha, b, beta); stable via SVD pinv; z = 0 when b = 0.
    drop_bound=True (sensitivity, not the PREREG statistic): leave out the E_g that sit at their 0 bound, dof reduced to match."""
    a, al, b, be = f2["a"], f2["alpha"], f2["b"], f2["beta"]
    gi = np.zeros((len(n), G))
    gi[np.arange(len(n)), gx] = 1.0
    ln = np.log(n)
    J = np.column_stack([gi, n ** -al, -a * n ** -al * ln, n ** -be, -b * n ** -be * ln])
    keep = np.ones(J.shape[1], bool)
    if drop_bound:
        keep[:G] = np.array(f2["E"]) > 0
    J = J[:, keep]
    jb = J.shape[1] - 2
    dof = len(n) - J.shape[1]
    if b <= 0 or dof <= 0:
        return 0.0, float("nan")
    s = np.linalg.norm(J, axis=0)
    s[s == 0] = 1.0
    cov = f2["rss"] / dof * np.linalg.pinv((J / s).T @ (J / s)) / np.outer(s, s)
    se = math.sqrt(cov[jb, jb]) if cov[jb, jb] > 0 else float("nan")
    return (b / se if np.isfinite(se) and se > 0 else 0.0), se


def groups(grp):
    vs = sorted(set(grp.tolist()))
    return vs, np.array([vs.index(g) for g in grp])


def refine_c(fun, grid, vals):
    i = int(np.nanargmin(vals))
    a, b = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    if b <= a:
        return float(grid[i]), float(vals[i])
    r = minimize_scalar(fun, bounds=(a, b), method="bounded", options={"xatol": 1e-5 if SOLVER == "legacy" else 1e-7})
    return (float(r.x), float(r.fun)) if r.fun <= vals[i] else (float(grid[i]), float(vals[i]))


def profile(ne, emb, gx, G, y, grid, two, coarse=False):
    """RSS(c) over the grid for M1 or M2 and the refined minimum."""
    def rss(c):
        n = n_of(c, ne, emb)
        f1 = fit1g(n, gx, G, y)
        if f1 is None:
            return np.inf
        return fit2g(n, gx, G, y, f1, coarse)["rss"] if two else f1["rss"]
    vals = np.array([rss(c) for c in grid])
    if not np.isfinite(vals).any():
        return vals, float("nan"), float("inf")
    c, v = refine_c(rss, grid, np.where(np.isfinite(vals), vals, np.inf))
    return vals, c, v


def profile_set(grid, rss, rss_min, npts):
    """95% set {c : n ln(RSS/RSS_min) <= 3.84}: list of (lo, hi, runs_into_grid_end), edges interpolated."""
    stat = npts * np.log(np.maximum(rss, 1e-300) / rss_min)
    ok = stat <= CHI2_95
    ivs, i = [], 0
    while i < len(grid):
        if ok[i]:
            j = i
            while j + 1 < len(grid) and ok[j + 1]:
                j += 1

            def edge(p, q):
                s0, s1 = stat[p], stat[q]
                return grid[p] + (CHI2_95 - s0) * (grid[q] - grid[p]) / (s1 - s0) if np.isfinite(s1) and s1 != s0 else grid[p]
            lo = edge(i, i - 1) if i > 0 else grid[0]
            hi = edge(j, j + 1) if j < len(grid) - 1 else grid[-1]
            ivs.append((float(lo), float(hi), bool(j == len(grid) - 1)))
            i = j + 1
        else:
            i += 1
    return ivs


def fit_full(P, grid=C_GRID):
    """M1 and M2 with c profiled: best c, parameters, profile set, Wald z, dBIC."""
    vs, gx = groups(P["grp"])
    G, npts = len(vs), len(P["y"])
    k1, k2 = G + 3, G + 5
    out = dict(npts=npts, groups=vs, k1=k1, k2=k2)
    if npts <= k2:
        out["error"] = f"{npts} points <= {k2} parameters of M2: no fit"
        return out
    v1, c1, r1 = profile(P["ne"], P["emb"], gx, G, P["y"], grid, False)
    v2, c2, r2 = profile(P["ne"], P["emb"], gx, G, P["y"], grid, True)
    if not np.isfinite(r1) or not np.isfinite(r2):
        out["error"] = "no admissible fit (non-negative E_g, A, B)"
        return out
    n1, n2 = n_of(c1, P["ne"], P["emb"]), n_of(c2, P["ne"], P["emb"])
    f1 = fit1g(n1, gx, G, P["y"])
    f1b = fit1g(n2, gx, G, P["y"])
    f2 = fit2g(n2, gx, G, P["y"], f1b)
    z, se = wald_b(n2, gx, G, P["y"], f2)
    zf, _ = wald_b(n2, gx, G, P["y"], f2, drop_bound=True)
    out.update(M1=dict(c=c1, rss=r1, alpha=f1["alpha"], A=f1["a"], E=dict(zip(vs, f1["E"].tolist())),
                       set=profile_set(grid, v1, r1, npts)),
               M2=dict(c=c2, rss=r2, alpha=f2["alpha"], beta=f2["beta"], A=f2["a"], B=f2["b"],
                       E=dict(zip(vs, f2["E"].tolist())), set=profile_set(grid, v2, r2, npts), z_wald=z, se_b=se, z_wald_free=zf),
               dbic=F.bic(r1, npts, k1) - F.bic(r2, npts, k2), prof1=v1.tolist(), prof2=v2.tolist(), grid=grid.tolist())
    return out


# ---------------------------------------------------------------- bootstrap of B (P2)

def _boot_one(args):
    seed, P, f = args
    rng = np.random.default_rng(seed)
    vs, gx = groups(P["grp"])
    G = len(vs)
    m2 = f["M2"]
    n = n_of(m2["c"], P["ne"], P["emb"])
    fitted = m2["A"] * n ** -m2["alpha"] + m2["B"] * n ** -m2["beta"] + np.array([m2["E"][g] for g in P["grp"]])
    resid = P["y"] - fitted
    y = np.empty_like(P["y"])
    for i, s in enumerate(P["seeds"]):
        if len(s) >= 3:
            y[i] = np.mean(rng.choice(s, size=len(s), replace=True))      # seeds resampled where there are 3 (PREREG)
        else:
            y[i] = fitted[i] + rng.choice(resid)                          # residual bootstrap elsewhere
    _, c, _ = profile(P["ne"], P["emb"], gx, G, y, C_GRID_BOOT, True, coarse=True)
    if not np.isfinite(c):
        return float("nan")
    nb = n_of(c, P["ne"], P["emb"])
    f1 = fit1g(nb, gx, G, y)
    if not f1:
        return float("nan")
    full = fit2g(nb, gx, G, y, f1)
    if SOLVER != "legacy":
        coarse = fit2g(nb, gx, G, y, f1, coarse=True)        # keep the better of the full and the coarse candidate (QA 2026-12-07 M2)
        if coarse["rss"] < full["rss"]:
            full = coarse
    return full["b"]


def bootstrap_b(P, f, nboot, workers, seed=20261130):
    if nboot <= 0:
        return None
    with Pool(workers) as pool:
        bs = np.array(pool.map(_boot_one, [(seed + i, P, f) for i in range(nboot)]))
    bs = bs[np.isfinite(bs)]
    sd = float(bs.std(ddof=1)) if len(bs) > 2 else float("nan")
    b = f["M2"]["B"]
    return dict(n=int(len(bs)), sd=sd, z=float(b / sd) if sd > 0 else 0.0, share_b_zero=float((bs <= 0).mean()),
                q025=float(np.quantile(bs, 0.025)), q975=float(np.quantile(bs, 0.975)))


# ---------------------------------------------------------------- T0, gates, controls, P3

def t0(rows):
    """untied minus tied at each (width, V), main design, const leg D/N = 20, paired by seed."""
    cells = cell_table(rows, "const")
    out = []
    for (w, V, tie) in sorted(cells):
        if tie != "untied" or (w, V, "tied") not in cells:
            continue
        u, t = cells[(w, V, "untied")]["ys"], cells[(w, V, "tied")]["ys"]
        d = np.array([u[s] - t[s] for s in sorted(set(u) & set(t))])
        if len(d) == 0:
            continue
        row = dict(width=w, V=V, n_pairs=int(len(d)), mean=float(d.mean()))
        if len(d) >= 2:
            h = float(stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d)))
            row.update(lo=row["mean"] - h, hi=row["mean"] + h)
        out.append(row)
    return out


def gates(rows):
    cells = cell_table(rows, "const")
    g = {}
    for w, (lo, hi, por, off) in G1_BARS.items():
        c = cells.get((w, 50432, "untied"))
        if c:
            m = float(np.mean(list(c["ys"].values())))
            g[f"G1 w{w}"] = dict(n=len(c["ys"]), seed_mean=m, bar=[lo, hi], pass_=bool(lo <= m <= hi),
                                 diff_to_porian_slice_adjusted=m - (por - off))   # our slice is `off` nats easier than Porian's
    for w in (224, 288, 320):
        c = cells.get((w, 50432, "untied"))
        if c:
            m = float(np.mean(list(c["ys"].values())))
            g[f"G1 w{w}"] = dict(n=len(c["ys"]), seed_mean=m, porian=PORIAN_Y[w], diff_raw=m - PORIAN_Y[w],
                                 note="no slice offset measured for this width; read the raw difference with the offset ~0.05")
    c = cells.get((480, 50432, "untied"))
    if c:
        m = float(np.mean(list(c["ys"].values())))
        g["G2 w480"] = dict(n=len(c["ys"]), seed_mean=m, porian=PORIAN_Y[480], diff_raw=m - PORIAN_Y[480])
    return g


def tokenizer_control(rows):
    """own byte-level BPE at 50,432 (tied, seed 0) minus NeoX 50,432 tied, seed 0, at the same width: reported, not fitted."""
    out = []
    for r in rows:
        if r["vocab_name"] == "bpe50k" and r["kind"] == "const" and abs(r["tpp"] - 20) < 1e-9 and abs(r["lr_mult"] - 1) < 1e-6:
            ref = [q for q in rows if q["vocab_name"] == "neox" and q["tie"] == r["tie"] and q["width"] == r["width"]
                   and q["seed"] == r["seed"] and q["kind"] == "const" and abs(q["tpp"] - 20) < 1e-9 and abs(q["lr_mult"] - 1) < 1e-6]
            out.append(dict(width=r["width"], tie=r["tie"], seed=r["seed"], own_bpe=r["y"],
                            neox=ref[0]["y"] if ref else None, diff=r["y"] - ref[0]["y"] if ref else None))
    return out


def lr_check(rows):
    """y at lr x0.5 / x2 minus the x1 seed-0 value of the same arm; flagged when it beats x1 by more than 2 seed sd."""
    out = []
    base = {}
    for r in rows:
        if r["kind"] == "const" and abs(r["tpp"] - 20) < 1e-9 and r["vocab_name"] != "bpe50k":
            base.setdefault((r["width"], r["V"], r["tie"], round(r["lr_mult"], 3)), {})[r["seed"]] = r["y"]
    for (w, V, tie, m), ys in sorted(base.items()):
        if abs(m - 1) < 1e-3:
            continue
        x1 = base.get((w, V, tie, 1.0), {})
        if 0 in x1 and 0 in ys:
            sd = float(np.std(list(x1.values()), ddof=1)) if len(x1) >= 2 else float("nan")
            d = ys[0] - x1[0]
            out.append(dict(width=w, V=V, tie=tie, lr_mult=m, y=ys[0], y_x1=x1[0], diff=d, seed_sd_x1=sd,
                            flagged=bool(np.isfinite(sd) and d < -2 * sd)))
    return out


def load_porian(path):
    P = dict(ne=[], emb=[], y=[], w=[])
    for r in csv.DictReader(open(path)):
        if r["curve"] == "porian/rw/tuned-short-const" and r["slice"] == "D=20N" and r["y"]:
            P["ne"].append(float(r["N_nonemb"]))
            P["emb"].append(2.0 * (float(r["N_total"]) - float(r["N_nonemb"])))   # Amendment 1: untied, N_emb = 2 V w (the csv N_total holds V w once)
            P["y"].append(float(r["y"]))
            P["w"].append(int(float(r["width"])))
    return {k: np.array(v) for k, v in P.items()}


def p3(rows, p1pts, por, kind="const"):
    """M1 (c profiled) fitted on bodies w384 and up (N_nonemb >= 17.6M; own phase 2 + Porian untied-50k if given), predicting
    every phase-1 point whose vocab group exists in that fit; mean residual (observed - predicted) and share positive."""
    cells = cell_table(rows, kind)
    big = {k: v for k, v in cells.items() if v["nonemb"] >= LARGE_NONEMB_MIN}
    if not big:
        return dict(status="needs phase 2: no body with N_nonemb >= 17.6M (w384 and up) landed")
    Q = points(big)
    ne, emb, grp, y = Q["ne"], Q["emb"], Q["grp"], Q["y"]
    if por is not None and len(por["y"]):
        m = por["ne"] >= LARGE_NONEMB_MIN
        ne, emb = np.concatenate([ne, por["ne"][m]]), np.concatenate([emb, por["emb"][m]])
        grp, y = np.concatenate([grp, np.full(m.sum(), 50432)]), np.concatenate([y, por["y"][m]])
    vs, gx = groups(grp)
    G = len(vs)
    if len(y) <= G + 3:
        return dict(status=f"too few large-body points ({len(y)}) for M1 with {G} groups")
    _, c, _ = profile(ne, emb, gx, G, y, C_GRID, False)
    f1 = fit1g(n_of(c, ne, emb), gx, G, y)
    E = dict(zip(vs, f1["E"].tolist()))
    sel = [i for i, g in enumerate(p1pts["grp"]) if g in E and p1pts["ne"][i] < LARGE_NONEMB_MIN]
    pred = np.array([E[p1pts["grp"][i]] + f1["a"] * n_of(c, p1pts["ne"][i], p1pts["emb"][i]) ** -f1["alpha"] for i in sel])
    res = p1pts["y"][sel] - pred
    return dict(status="ok", c=c, alpha=f1["alpha"], n_fit=int(len(y)), groups=vs, n_pred=int(len(sel)),
                mean_resid=float(res.mean()), share_positive=float((res > 0).mean()),
                note="vocab groups without a large-body ladder (32k) are not predicted")


# ---------------------------------------------------------------- verdict and report

def verdict(fit, boot, p3r, phase2):
    if "error" in fit:
        return "undetermined", fit["error"]
    w = [hi - lo for lo, hi, _ in fit["M2"]["set"]]
    p1 = len(fit["M2"]["set"]) == 1 and w[0] <= 0.5
    zb = boot["z"] if boot else None
    p2 = fit["M2"]["z_wald"] > 2 and fit["dbic"] > 2 and (zb is not None and zb > 2)
    if not phase2 or p3r.get("status") != "ok":
        return "interim", (f"after phase 1 only: c's 95% set under M2 {fit['M2']['set']} (P1 {'holds' if p1 else 'fails'}), "
                           f"M1 set {fit['M1']['set']}; P2 {'passes' if p2 else 'fails' if zb is not None else 'not run (no bootstrap)'}; "
                           "no verdict (P3 needs phase 2)")
    r = p3r["mean_resid"]
    # NOT checked here (PREREG: any of these makes the verdict undetermined): gate G1/G2 outcomes (see "Gates" in the report;
    # the Porian points enter P3 whenever --porian-csv exists) and agreement of the const and cool@20 schedules.
    chk = " [read the Gates section and the replication fit by hand: G1/G2 and schedule agreement are not enforced here]"
    if p1 and not p2 and abs(r) <= 0.05:
        return "embedding accounting", "P1 holds, P2 fails, P3 mean residual within +-0.05" + chk
    if p1 and p2 and r > 0.05 and p3r["share_positive"] >= 0.8:
        return "dark matter (survives a pinned count)", "P1 holds, P2 passes, P3 residual > +0.05 with >= 80% positive" + chk
    return "undetermined", f"P1 {p1}, P2 {p2}, P3 mean residual {r:+.3f}, share positive {p3r['share_positive']:.2f}" + chk


def fmt_set(s):
    return " U ".join(f"[{lo:.2f}, {hi:.2f}{'+' if end else ''}]" for lo, hi, end in s) or "empty"


def analyse(rows, nboot, workers, porian_csv=None):
    res = dict(n_rows=len(rows), n_runs=len({r["path"] for r in rows}), solver=SOLVER)
    cells = {k: cell_table(rows, k) for k in ("const", EVAL_COOL)}
    res["cells"] = {k: {f"w{c[0]}-V{c[1]}-{c[2]}": dict(n=len(v["ys"]), y_mean=float(np.mean(list(v["ys"].values()))),
                                                         y_sd=float(np.std(list(v["ys"].values()), ddof=1)) if len(v["ys"]) > 1 else None)
                        for c, v in cells[k].items()} for k in cells}
    res["T0"] = t0(rows)
    res["gates"] = gates(rows)
    res["tokenizer_control"] = tokenizer_control(rows)
    res["lr_check"] = lr_check(rows)
    por = load_porian(porian_csv) if porian_csv else None
    phase2 = any(c[0] > 320 for c in cells["const"])
    res["phase2_present"] = phase2
    for name, key in (("primary", "const"), ("replication", EVAL_COOL)):
        if not cells[key]:
            res[name] = dict(error="no points yet")
            continue
        P = points(cells[key])
        fit = fit_full(P)
        boot = bootstrap_b(P, fit, nboot, workers) if "error" not in fit else None
        # replication (cool@20): own phase-2 bodies only; the Porian points are constant-LR losses, not comparable to cooldown losses
        p3r = p3(rows, P, por if name == "primary" else None, key)
        v = verdict(fit, boot, p3r, phase2)
        res[name] = dict(npts=len(P["y"]), fit=fit, bootstrap=boot, P3=p3r, verdict=v)
    return res


def write_md(res, path, cmd):
    L = [f"# E5 analysis (generated by analyze.py; {cmd})", "",
         "Harness: analysis code by ub9sc (Claude Code, claude-sonnet-5-5), run on the collected result.json files; training: train.py on Sherlock L40S.", "",
         f"Rows read: {res['n_rows']} evals from {res['n_runs']} runs. Phase 2 present: {res['phase2_present']}. Solver: {res['solver']}.", ""]
    for name in ("primary", "replication"):
        s = res[name]
        L.append(f"## {name} (const leg D/N=20)" if name == "primary" else f"## {name} (cool@20)")
        if "error" in s:
            L += [s["error"], ""]
            continue
        f = s["fit"]
        L.append(f"{s['npts']} points (seed means).")
        if "error" in f:
            L += [f["error"], ""]
            continue
        L += [f"- M1: c = {f['M1']['c']:.3f}, 95% set {fmt_set(f['M1']['set'])}, alpha {f['M1']['alpha']:.3f}, RSS {f['M1']['rss']:.5f}",
              f"- M2: c = {f['M2']['c']:.3f}, 95% set {fmt_set(f['M2']['set'])}, alpha {f['M2']['alpha']:.3f}, beta {f['M2']['beta']:.3f}, "
              f"B {f['M2']['B']:.4g}, Wald z(B) {f['M2']['z_wald']:.2f} (E_g at 0 left out: {f['M2'].get('z_wald_free', float('nan')):.2f}), RSS {f['M2']['rss']:.5f}",
              f"- dBIC (M1 minus M2, c counted, k {f['k1']} vs {f['k2']}): {f['dbic']:.2f}"]
        if s["bootstrap"]:
            b = s["bootstrap"]
            L.append(f"- bootstrap B: {b['n']} refits, z {b['z']:.2f}, 95% [{b['q025']:.4g}, {b['q975']:.4g}], share B=0 {b['share_b_zero']:.2f}")
        if s["P3"]:
            L.append(f"- P3: {json.dumps(s['P3'])}")
        if s["verdict"]:
            L.append(f"- **Verdict: {s['verdict'][0]}**. {s['verdict'][1]}")
        L.append("")
    L += ["## T0: untied minus tied (nats), paired by seed", "", "| width | V | pairs | mean | 95% t-interval |", "|---|---|---|---|---|"]
    for r in res["T0"]:
        L.append(f"| {r['width']} | {r['V']} | {r['n_pairs']} | {r['mean']:+.4f} | " +
                 (f"[{r['lo']:+.4f}, {r['hi']:+.4f}]" if "lo" in r else "n/a") + " |")
    L += ["", "## Gates", ""] + [f"- {k}: {json.dumps(v)}" for k, v in res["gates"].items()]
    L += ["", "## Tokenizer-family control (reported, not fitted)", ""] + [f"- {json.dumps(v)}" for v in res["tokenizer_control"]]
    L += ["", "## LR check", ""] + [f"- {json.dumps(v)}" for v in res["lr_check"]]
    open(path, "w").write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", action="append", required=True, help="dir with run*/result.json (repeatable)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--nboot", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--solver", choices=("nnls", "legacy"), default="nnls",
                    help="nnls: true non-negative least squares (default, AT-3922); legacy: the 2026-11-30 rule that discards any "
                         "solution with a negative coefficient (kept only to reproduce the earlier numbers)")
    ap.add_argument("--porian-csv", default=os.path.join(HERE, "..", "dm2_real_ladders", "results", "curves.csv"))
    a = ap.parse_args()
    global SOLVER
    SOLVER = a.solver
    rows = load_runs(a.runs)
    por = a.porian_csv if os.path.exists(a.porian_csv) else None
    res = analyse(rows, a.nboot, a.workers, por)
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "analysis.json"), "w"), indent=1, default=float)
    write_md(res, os.path.join(a.out, "analysis.md"), " ".join(sys.argv[1:]))
    print(open(os.path.join(a.out, "analysis.md")).read())


if __name__ == "__main__":
    main()
