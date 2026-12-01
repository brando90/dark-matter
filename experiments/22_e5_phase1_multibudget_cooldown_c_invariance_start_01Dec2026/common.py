"""Experiment 22 (12-01-2026): shared loading and fitting code.

Reads experiments/11_e5_embedding_ladder_runs/raw/phase1/run*/result.json strictly read-only (open(..., "r") only).
Two fitters:
  * `profile_m1` / `fit1g`: a copy of folder 11 analyze.py's M1 variable-projection fit (fitlib's 400-point alpha grid,
    bounded alpha refinement, a fit with any negative E_g or A is inadmissible), generalized to any c grid and to a
    refinement floor below the grid (c > -min(N_nonemb / N_emb)).
  * `varpro`: a fast variable-projection least-squares fitter (scipy least_squares, trust-region reflective, on the
    nonlinear exponents and c; linear coefficients by least squares, non-negative least squares whenever a coefficient
    goes negative). Used for every nested likelihood-ratio test and its bootstrap, the same procedure for the observed
    data and every bootstrap draw.
All models are additive (E_g + A n^-alpha [+ B d^-beta] [+ C n^-gamma]); never multiplicative.
"""
import glob
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.dont_write_bytecode = True          # never write __pycache__ next to folder 11 / dm2 code we import

import numpy as np
from scipy.optimize import least_squares, minimize_scalar, nnls

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
E5 = REPO / "experiments" / "11_e5_embedding_ladder_runs"
RAW = E5 / "raw" / "phase1"
ANALYSIS_JSON = E5 / "out" / "phase1" / "analysis.json"
RESULTS = HERE / "results"

sys.path.insert(0, str(REPO / "experiments" / "dm2_real_ladders"))
import fitlib as F  # noqa: E402  (ALPHA_GRID and _solve, exactly what analyze.py uses)

N_REF = 1e6
CHI2_95 = 3.841
BODY_LR = {128: 0.0115, 160: 0.0105, 224: 0.0090, 288: 0.0080, 320: 0.0074}
WIDTHS = [128, 160, 224, 288, 320]
VOCABS = [8192, 32768, 50432]
SLICES = ["const@2.5", "const@5", "const@10", "const@20", "cool@5", "cool@10", "cool@20"]
C_GRID = np.round(np.arange(-0.07, 1.50001, 0.005), 3)          # check 1 grid
C_GRID_REPRO = np.round(np.arange(0, 3.0001, 0.01), 3)           # analyze.py's grid
C_FLOOR = -0.081                                                  # c > -min(N_nonemb / N_emb) = -0.08122
C_HI = 1.5
C_JOINT = 0.016594                                                # check 4 primary fixed c


# ---------------------------------------------------------------- loading

def result_files():
    return sorted(glob.glob(str(RAW / "**" / "result.json"), recursive=True))


def manifest_sha256():
    """SHA-256 over 'relative path  sha256(file)' lines of every input result.json (sorted)."""
    lines = []
    for p in result_files():
        with open(p, "rb") as fh:
            lines.append(f"{os.path.relpath(p, REPO)}  {hashlib.sha256(fh.read()).hexdigest()}")
    return hashlib.sha256("\n".join(lines).encode()).hexdigest(), len(lines)


def load_evals():
    """One dict per eval of every run: width, V, tie, seed, nonemb, emb, slice name, y, d (NeoX ref tokens / 1e9)."""
    out = []
    for p in result_files():
        with open(p, "r") as fh:
            r = json.load(fh)
        m, a = r["meta"], r["meta"]["args"]
        w, lr = int(a["width"]), float(a["lr"])
        main = abs(lr / BODY_LR[w] - 1) < 1e-6 and a["vocab_name"] != "bpe50k"
        for e in r["evals"]:
            kind = e["kind"]
            name = f"const@{e['tpp']:g}" if kind == "const" else kind
            out.append(dict(idx=int(a["index"]), width=w, V=int(m["V"]), tie="tied" if m["tied"] else "untied",
                            seed=int(a["seed"]), nonemb=float(m["N_nonemb"]), emb=float(m["N_emb"]), slice=name,
                            tpp=float(e["tpp"]), y=float(e["y"]), d=(float(e["bytes"]) / float(m["bpt_ref"])) / 1e9,
                            main=main, vocab_name=a["vocab_name"], path=p))
    return out


def configs():
    """The 30 configurations (width, V, tie) in a fixed order."""
    return [(w, V, t) for w in WIDTHS for V in VOCABS for t in ("tied", "untied")]


def slice_points(evals, name):
    """Seed-mean points of one slice, one per configuration, in configs() order.
    -> dict(ne, emb, grp (vocab index), w (width index), y, d, seeds (per-config dict seed->y))."""
    cells = {}
    for r in evals:
        if r["main"] and r["slice"] == name:
            c = cells.setdefault((r["width"], r["V"], r["tie"]), dict(ys={}, ne=r["nonemb"], emb=r["emb"], d={}))
            c["ys"][r["seed"]] = r["y"]
            c["d"][r["seed"]] = r["d"]
    keys = configs()
    missing = [k for k in keys if k not in cells]
    if missing:
        raise RuntimeError(f"{name}: missing configurations {missing}")
    ds = [np.mean(list(cells[k]["d"].values())) for k in keys]
    return dict(name=name, keys=keys, ne=np.array([cells[k]["ne"] for k in keys]),
                emb=np.array([cells[k]["emb"] for k in keys]),
                grp=np.array([VOCABS.index(k[1]) for k in keys]), w=np.array([WIDTHS.index(k[0]) for k in keys]),
                y=np.array([np.mean(list(cells[k]["ys"].values())) for k in keys]), d=np.array(ds),
                nseeds=np.array([len(cells[k]["ys"]) for k in keys]), seeds=[dict(cells[k]["ys"]) for k in keys])


def n_of(c, ne, emb):
    return (ne + c * emb) / N_REF


# ---------------------------------------------------------------- analyze.py's M1 (copied, grid-generalized)

def _design(n, gx, G, alphas):
    gi = np.zeros((len(n), G))
    gi[np.arange(len(n)), gx] = 1.0
    return np.concatenate([np.broadcast_to(gi, (len(alphas),) + gi.shape), (n[None, :] ** -alphas[:, None])[..., None]], 2)


def _prof(n, gx, G, y, alphas):
    X = _design(n, gx, G, np.atleast_1d(alphas))
    coef, rss = F._solve(X, y)
    return coef, np.where((coef < 0).any(1), np.inf, rss)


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


def m1_rss(c, P):
    f = fit1g(n_of(c, P["ne"], P["emb"]), P["grp"], 3, P["y"])
    return np.inf if f is None else f["rss"]


def profile_m1(P, grid, floor=None):
    """RSS(c) on the grid and the refined minimum (analyze.py's refine_c; at the lower grid end the refinement
    bracket extends down to `floor` when given)."""
    vals = np.array([m1_rss(c, P) for c in grid])
    i = int(np.nanargmin(np.where(np.isfinite(vals), vals, np.inf)))
    a = grid[i - 1] if i > 0 else (floor if floor is not None else grid[0])
    b = grid[min(i + 1, len(grid) - 1)]
    if b <= a:
        return vals, float(grid[i]), float(vals[i])
    r = minimize_scalar(lambda c: m1_rss(c, P), bounds=(a, b), method="bounded", options={"xatol": 1e-5})
    c, v = (float(r.x), float(r.fun)) if r.fun <= vals[i] else (float(grid[i]), float(vals[i]))
    return vals, c, v


def profile_set(grid, rss, rss_min, npts):
    """analyze.py's 95% set {c : n ln(RSS/RSS_min) <= 3.84}: list of (lo, hi, hits_low_end, hits_high_end)."""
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
            ivs.append((float(lo), float(hi), bool(i == 0), bool(j == len(grid) - 1)))
            i = j + 1
        else:
            i += 1
    return ivs


def bic(rss, npts, k):
    return npts * np.log(max(rss, 1e-300) / npts) + k * np.log(npts)


# ---------------------------------------------------------------- fast variable projection

def lin(X, y):
    try:
        coef = np.linalg.solve(X.T @ X, X.T @ y)
    except np.linalg.LinAlgError:
        coef = np.linalg.lstsq(X, y, rcond=None)[0]
    if (coef < 0).any():
        coef = nnls(X, y)[0]
    return coef


def varpro(design, y, starts, lb, ub):
    """min over theta of ||y - X(theta) beta_hat(theta)||^2 from each start; -> (rss, theta, coef) of the best."""
    def res(th):
        X = design(th)
        return y - X @ lin(X, y)
    best = (np.inf, None, None)
    for s in starts:
        s = np.clip(np.asarray(s, float), np.asarray(lb) + 1e-9, np.asarray(ub) - 1e-9)
        try:
            r = least_squares(res, s, bounds=(lb, ub), method="trf", xtol=1e-9, ftol=1e-11, gtol=1e-11, max_nfev=400)
            th = r.x
        except Exception:
            th = s
        rr = res(th)
        v = float(rr @ rr)
        if v < best[0]:
            X = design(th)
            best = (v, th, lin(X, y))
    return best


def grp_matrix(gx, G):
    gi = np.zeros((len(gx), G))
    gi[np.arange(len(gx)), gx] = 1.0
    return gi


# ---- models on one slice (30 points): shared c, per-width c_w

ALPHA_B = (0.005, 2.5)


def m1_shared(P, y, starts=None):
    """theta = (alpha, c). -> rss, theta, coef (E_8k, E_32k, E_50k, A)."""
    gi = grp_matrix(P["grp"], 3)

    def design(th):
        return np.column_stack([gi, n_of(th[1], P["ne"], P["emb"]) ** -th[0]])
    if starts is None:
        starts = [(0.2, c) for c in (-0.05, 0.0, 0.05, 0.2, 0.5, 1.0)]
    return varpro(design, y, starts, [ALPHA_B[0], C_FLOOR], [ALPHA_B[1], C_HI])


def m1_perwidth(P, y, null_theta):
    """theta = (alpha, c_128, ..., c_320); starts: the shared fit, all c_w = 0, all c_w = 0.5."""
    gi = grp_matrix(P["grp"], 3)

    def design(th):
        c = th[1:][P["w"]]
        return np.column_stack([gi, n_of(c, P["ne"], P["emb"]) ** -th[0]])
    a0, c0 = null_theta
    starts = [[a0] + [c0] * 5] + [[a0] + [v] * 5 for v in (0.0, 0.5)]
    return varpro(design, y, starts, [ALPHA_B[0]] + [C_FLOOR] * 5, [ALPHA_B[1]] + [C_HI] * 5)


def width_pred(P, theta, coef):
    c = theta[1:][P["w"]] if len(theta) > 2 else theta[1]
    return grp_matrix(P["grp"], 3) @ coef[:3] + coef[3] * n_of(c, P["ne"], P["emb"]) ** -theta[0]


# ---- models on R slices stacked: shared c vs per-slice c_r (each slice its own E_g, A, alpha)

def budget_shared(Ps, ys, starts=None):
    """theta = (alpha_1..alpha_R, c). ys: list of y arrays. -> rss, theta, fitted values per slice."""
    R = len(Ps)
    gis = [grp_matrix(P["grp"], 3) for P in Ps]

    def res(th):
        out = []
        for r in range(R):
            X = np.column_stack([gis[r], n_of(th[R], Ps[r]["ne"], Ps[r]["emb"]) ** -th[r]])
            out.append(ys[r] - X @ lin(X, ys[r]))
        return np.concatenate(out)
    best = (np.inf, None, None)
    lb, ub = [ALPHA_B[0]] * R + [C_FLOOR], [ALPHA_B[1]] * R + [C_HI]
    if starts is None:
        starts = [[0.2] * R + [c0] for c0 in (-0.05, 0.0, 0.05, 0.2, 0.5, 1.0)]
    for s0 in starts:
        s = np.clip(np.array(s0, float), np.array(lb) + 1e-9, np.array(ub) - 1e-9)
        try:
            th = least_squares(res, s, bounds=(lb, ub), method="trf", xtol=1e-9, ftol=1e-11, gtol=1e-11, max_nfev=600).x
        except Exception:
            th = s
        rr = res(th)
        if rr @ rr < best[0]:
            best = (float(rr @ rr), th, [ys[r] - p for r, p in enumerate(np.split(rr, np.cumsum([len(v) for v in ys])[:-1]))])
    return best


def budget_perslice(Ps, ys, null_theta):
    """Each slice its own M1 with its own c; starts include the shared-c solution. -> rss, list of (theta, coef)."""
    R = len(Ps)
    tot, fits = 0.0, []
    for r in range(R):
        st = [(null_theta[r], null_theta[R]), (null_theta[r], 0.0), (null_theta[r], 0.5)]
        v, th, coef = m1_shared(Ps[r], ys[r], starts=st)
        tot += v
        fits.append((th, coef))
    return tot, fits


# ---- joint (N_c, D) models on the 90 stacked cool points

GAP = 0.15


def joint_design(J, th, c, two):
    """th = (alpha, beta[, delta]); gamma = alpha + 0.15 + delta."""
    n = n_of(c, J["ne"], J["emb"])
    cols = [J["gi"], n ** -th[0], J["d"] ** -th[1]]
    if two:
        cols.append(n ** -(th[0] + GAP + th[2]))
    return np.column_stack(cols)


M1J_STARTS = [(0.2, 0.3), (0.5, 0.3), (0.2, 0.8), (1.0, 1.0), (0.1, 0.1), (0.4, 0.6)]
DELTA_STARTS = (0.3, 1.5, 3.5)


def joint_m1(J, y, c=None, starts=None):
    """c None: c is fitted too (theta = alpha, beta, c)."""
    if c is not None:
        return varpro(lambda th: joint_design(J, th, c, False), y, starts or M1J_STARTS, [0.005, 0.005], [2.5, 2.5])
    starts = starts or [(a, b, c0) for (a, b) in M1J_STARTS[:4] for c0 in (C_JOINT, 0.1, 0.5)]
    return varpro(lambda th: joint_design(J, th[:2], th[2], False), y, starts, [0.005, 0.005, C_FLOOR], [2.5, 2.5, C_HI])


def joint_m2(J, y, m1_theta, c=None):
    a, b = m1_theta[0], m1_theta[1]
    if c is not None:
        starts = [(a, b, dl) for dl in DELTA_STARTS]
        return varpro(lambda th: joint_design(J, th, c, True), y, starts, [0.005, 0.005, 0.0], [2.5, 2.5, 4.0])
    c0 = m1_theta[2]
    starts = [(a, b, dl, c0) for dl in DELTA_STARTS]
    return varpro(lambda th: joint_design(J, th[:3], th[3], True), y, starts, [0.005, 0.005, 0.0, C_FLOOR],
                  [2.5, 2.5, 4.0, C_HI])


def joint_points(evals, names=("cool@5", "cool@10", "cool@20")):
    Ps = [slice_points(evals, nm) for nm in names]
    J = dict(ne=np.concatenate([P["ne"] for P in Ps]), emb=np.concatenate([P["emb"] for P in Ps]),
             grp=np.concatenate([P["grp"] for P in Ps]), w=np.concatenate([P["w"] for P in Ps]),
             d=np.concatenate([P["d"] for P in Ps]), y=np.concatenate([P["y"] for P in Ps]),
             slice=np.concatenate([[P["name"]] * len(P["y"]) for P in Ps]))
    J["gi"] = grp_matrix(J["grp"], 3)
    return J


def pvalue(t_obs, t_boot):
    t_boot = np.asarray(t_boot)
    t_boot = t_boot[np.isfinite(t_boot)]
    return float((1 + np.sum(t_boot >= t_obs - 1e-12)) / (len(t_boot) + 1)), int(len(t_boot))
