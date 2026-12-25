"""Experiment 24 library: Full E5 ladder D/N_nonemb and cross-vocab deconfounding."""
from __future__ import annotations

import glob
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats
from scipy.optimize import minimize, minimize_scalar, nnls

REPO_ROOT = Path(__file__).resolve().parents[2]
E5_RAW_P1 = REPO_ROOT / "experiments" / "11_e5_embedding_ladder_runs" / "raw" / "phase1"
E5_RAW_P2 = REPO_ROOT / "experiments" / "11_e5_embedding_ladder_runs" / "raw" / "phase2"

BODY_LR = {
    128: 0.0115, 160: 0.0105, 224: 0.0090, 288: 0.0080, 320: 0.0074,
    384: 0.0068, 480: 0.0059, 576: 0.0051, 640: 0.0047, 704: 0.0043,
}
PHASE1_WIDTHS = (128, 160, 224, 288, 320)
PHASE2_WIDTHS = (384, 480, 576, 640, 704)
ALL_WIDTHS = PHASE1_WIDTHS + PHASE2_WIDTHS
VOCABS = (8192, 32768, 50432)

N_SCALE = 1e6
D_SCALE = 1e9
CHI2_95 = 3.841458820694124


def load_e5_evals(dirs: list[Path] | None = None) -> list[dict[str, Any]]:
    """Load all main-design E5 evals from phase1 and phase2 raw result.json files."""
    if dirs is None:
        dirs = [E5_RAW_P1, E5_RAW_P2]
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for d in dirs:
        for p in sorted(glob.glob(str(d / "**" / "result.json"), recursive=True)):
            rp = os.path.realpath(p)
            if rp in seen:
                continue
            seen.add(rp)
            with open(p) as f:
                r = json.load(f)
            m, a = r["meta"], r["meta"]["args"]
            w = int(a["width"])
            lr = float(a["lr"])
            if abs(lr / BODY_LR[w] - 1.0) > 1e-6 or a["vocab_name"] == "bpe50k":
                continue
            bpt_ref = float(m["bpt_ref"])
            for e in r["evals"]:
                d_bytes = float(e["bytes"])
                d_ref = d_bytes / bpt_ref
                d_tok = float(e["tokens"])
                out.append(
                    dict(
                        idx=int(a["index"]),
                        phase="phase1" if w in PHASE1_WIDTHS else "phase2",
                        width=w,
                        V=int(m["V"]),
                        vocab_name=a["vocab_name"],
                        tie="tied" if m["tied"] else "untied",
                        seed=int(a["seed"]),
                        nonemb=float(m["N_nonemb"]),
                        emb=float(m["N_emb"]),
                        n_ref=float(m["N_ref"]),
                        kind=str(e["kind"]),
                        tpp=float(e["tpp"]),
                        step=int(e["step"]),
                        D_bytes=d_bytes,
                        D_ref=d_ref,
                        D_tok=d_tok,
                        y=float(e["y"]),
                    )
                )
    return out


def aggregate_cells(
    rows: list[dict[str, Any]],
    kinds: list[str] | None = None,
    tpps: list[float] | None = None,
    widths: tuple[int, ...] | None = None,
    vocabs: tuple[int, ...] | None = None,
    ties: tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    """Average seeds per (width, V, tie, kind, tpp) cell."""
    buckets: dict[tuple, list[dict[str, Any]]] = {}
    for r in rows:
        if kinds is not None and r["kind"] not in kinds:
            continue
        if tpps is not None and not any(abs(r["tpp"] - t) < 1e-9 for t in tpps):
            continue
        if widths is not None and r["width"] not in widths:
            continue
        if vocabs is not None and r["V"] not in vocabs:
            continue
        if ties is not None and r["tie"] not in ties:
            continue
        key = (r["width"], r["V"], r["tie"], r["kind"], r["tpp"])
        buckets.setdefault(key, []).append(r)
    cells = []
    for key in sorted(buckets):
        items = sorted(buckets[key], key=lambda x: x["seed"])
        ys = [x["y"] for x in items]
        first = items[0]
        cells.append(
            dict(
                width=first["width"],
                phase=first["phase"],
                V=first["V"],
                tie=first["tie"],
                kind=first["kind"],
                tpp=first["tpp"],
                nonemb=first["nonemb"],
                emb=first["emb"],
                n_ref=first["n_ref"],
                D_ref=float(np.mean([x["D_ref"] for x in items])),
                D_tok=float(np.mean([x["D_tok"] for x in items])),
                D_bytes=float(np.mean([x["D_bytes"] for x in items])),
                n_seeds=len(ys),
                y=float(np.mean(ys)),
                ys=ys,
            )
        )
    return cells


def _nnls_solve(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """Column-normalized NNLS solve returning (coef, rss, yhat)."""
    norms = np.linalg.norm(X, axis=0)
    norms = np.where(norms > 0, norms, 1.0)
    coef_s, _ = nnls(X / norms, y)
    coef = coef_s / norms
    yhat = X @ coef
    resid = y - yhat
    return coef, float(np.dot(resid, resid)), yhat


def _vocab_onehot(Vs: np.ndarray) -> tuple[np.ndarray, list[int]]:
    u = sorted({int(v) for v in Vs})
    M = np.zeros((len(Vs), len(u)), dtype=float)
    for j, v in enumerate(u):
        M[:, j] = (Vs == v).astype(float)
    return M, u


def _unpack_cells(cells: list[dict[str, Any]], d_key: str = "D_ref"):
    nonemb = np.array([c["nonemb"] for c in cells], dtype=float)
    emb = np.array([c["emb"] for c in cells], dtype=float)
    D = np.array([c[d_key] for c in cells], dtype=float)
    Vs = np.array([c["V"] for c in cells], dtype=int)
    ws = np.array([c["width"] for c in cells], dtype=int)
    y = np.array([c["y"] for c in cells], dtype=float)
    return nonemb, emb, D, Vs, ws, y


# ---------------- 1D N-only models (M1(c), M_AV(c=0), M_alphaV(c=0)) ----------------


def fit_m1_1d(cells: list[dict[str, Any]], c: float) -> dict[str, Any]:
    """Fit L = E_V + A * ((N_nonemb + c * N_emb)/1e6)^(-alpha) with NNLS."""
    nonemb, emb, _, Vs, _, y = _unpack_cells(cells)
    Vmat, uV = _vocab_onehot(Vs)
    N = (nonemb + c * emb) / N_SCALE

    def obj(alpha: float) -> float:
        if alpha <= 0.01 or alpha >= 2.5:
            return 1e18
        X = np.column_stack([Vmat, N ** (-alpha)])
        _, rss, _ = _nnls_solve(X, y)
        return rss

    grid = np.linspace(0.03, 1.2, 40)
    vals = [obj(a) for a in grid]
    best_a = float(grid[int(np.argmin(vals))])
    res = minimize_scalar(obj, bounds=(max(0.015, best_a - 0.15), min(2.4, best_a + 0.15)), method="bounded")
    alpha = float(res.x) if res.fun < min(vals) else best_a
    X = np.column_stack([Vmat, N ** (-alpha)])
    coef, rss, yhat = _nnls_solve(X, y)
    return dict(
        c=float(c),
        alpha=alpha,
        E={v: float(coef[i]) for i, v in enumerate(uV)},
        A=float(coef[-1]),
        rss=rss,
        rmse=math.sqrt(rss / len(y)),
        yhat=yhat,
        uV=uV,
        n=len(y),
        k=len(uV) + 2,  # E_V + A + alpha (fixed c)
    )


def profile_m1_1d(cells: list[dict[str, Any]], c_grid: np.ndarray | None = None) -> dict[str, Any]:
    if c_grid is None:
        c_grid = np.concatenate([np.linspace(0.0, 0.25, 51), np.linspace(0.26, 3.0, 56)])
    fits = [fit_m1_1d(cells, float(c)) for c in c_grid]
    rss_arr = np.array([f["rss"] for f in fits])
    idx = int(np.argmin(rss_arr))
    c0 = float(c_grid[idx])
    lo = float(c_grid[max(0, idx - 2)])
    hi = float(c_grid[min(len(c_grid) - 1, idx + 2)])
    res = minimize_scalar(lambda cc: fit_m1_1d(cells, float(cc))["rss"], bounds=(lo, hi), method="bounded")
    best = fit_m1_1d(cells, float(res.x))
    if best["rss"] > fits[idx]["rss"]:
        best = fits[idx]
    n = len(cells)
    best["k"] = best["k"] + 1  # +1 for profiled c
    thresh = best["rss"] * math.exp(CHI2_95 / n)
    inside = c_grid[rss_arr <= thresh]
    ci_lo = float(inside[0]) if len(inside) else best["c"]
    ci_hi = float(inside[-1]) if len(inside) else best["c"]
    best["c_ci95"] = [ci_lo, ci_hi]
    best["bic"] = n * math.log(max(best["rss"] / n, 1e-30)) + best["k"] * math.log(n)
    return best


def fit_m_av_1d(cells: list[dict[str, Any]]) -> dict[str, Any]:
    """Fit L = E_V + A_V * (N_nonemb/1e6)^(-alpha) with c = 0 (vocab-specific amplitude)."""
    nonemb, _, _, Vs, _, y = _unpack_cells(cells)
    Vmat, uV = _vocab_onehot(Vs)
    N = nonemb / N_SCALE

    def build_X(alpha: float) -> np.ndarray:
        nf = N ** (-alpha)
        return np.column_stack([Vmat, Vmat * nf[:, None]])

    def obj(alpha: float) -> float:
        if alpha <= 0.01 or alpha >= 2.5:
            return 1e18
        _, rss, _ = _nnls_solve(build_X(alpha), y)
        return rss

    grid = np.linspace(0.03, 1.2, 40)
    vals = [obj(a) for a in grid]
    best_a = float(grid[int(np.argmin(vals))])
    res = minimize_scalar(obj, bounds=(max(0.015, best_a - 0.15), min(2.4, best_a + 0.15)), method="bounded")
    alpha = float(res.x) if res.fun < min(vals) else best_a
    coef, rss, yhat = _nnls_solve(build_X(alpha), y)
    n = len(y)
    k = 2 * len(uV) + 1  # E_V + A_V + alpha
    return dict(
        alpha=alpha,
        E={v: float(coef[i]) for i, v in enumerate(uV)},
        A={v: float(coef[len(uV) + i]) for i, v in enumerate(uV)},
        rss=rss,
        rmse=math.sqrt(rss / n),
        bic=n * math.log(max(rss / n, 1e-30)) + k * math.log(n),
        yhat=yhat,
        uV=uV,
        n=n,
        k=k,
    )


def predict_m1_1d(fit: dict[str, Any], cells: list[dict[str, Any]]) -> np.ndarray:
    nonemb, emb, _, Vs, _, _ = _unpack_cells(cells)
    N = (nonemb + fit["c"] * emb) / N_SCALE
    E = np.array([fit["E"][int(v)] for v in Vs])
    return E + fit["A"] * (N ** (-fit["alpha"]))


def predict_m_av_1d(fit: dict[str, Any], cells: list[dict[str, Any]]) -> np.ndarray:
    nonemb, _, _, Vs, _, _ = _unpack_cells(cells)
    N = nonemb / N_SCALE
    E = np.array([fit["E"][int(v)] for v in Vs])
    A = np.array([fit["A"][int(v)] for v in Vs])
    return E + A * (N ** (-fit["alpha"]))


# ---------------- Additive Joint (N_eff, D) models ----------------


def fit_joint_m1(
    cells: list[dict[str, Any]],
    c: float,
    d_key: str = "D_ref",
    fast: bool = False,
) -> dict[str, Any]:
    """Fit additive joint law: L = E_V + A * N_eff^(-alpha) + G * D^(-gamma)."""
    nonemb, emb, D_raw, Vs, _, y = _unpack_cells(cells, d_key=d_key)
    Vmat, uV = _vocab_onehot(Vs)
    N = (nonemb + c * emb) / N_SCALE
    D = D_raw / D_SCALE

    def eval_ag(alpha: float, gamma: float) -> float:
        if not (0.015 <= alpha <= 2.5 and 0.015 <= gamma <= 2.5):
            return 1e18
        X = np.column_stack([Vmat, N ** (-alpha), D ** (-gamma)])
        _, rss, _ = _nnls_solve(X, y)
        return rss

    a_grid = np.array([0.05, 0.12, 0.25, 0.45, 0.75]) if fast else np.array([0.04, 0.10, 0.20, 0.35, 0.55, 0.85])
    g_grid = np.array([0.08, 0.20, 0.40, 0.70]) if fast else np.array([0.06, 0.15, 0.28, 0.45, 0.70, 1.0])
    cand = []
    for a in a_grid:
        for g in g_grid:
            cand.append((eval_ag(float(a), float(g)), float(a), float(g)))
    cand.sort(key=lambda t: t[0])

    best_rss, best_a, best_g = cand[0]
    n_starts = 2 if fast else 4
    for _, a0, g0 in cand[:n_starts]:
        res = minimize(
            lambda p: eval_ag(float(p[0]), float(p[1])),
            x0=np.array([a0, g0]),
            method="Nelder-Mead",
            options={"xatol": 1e-4, "fatol": 1e-9, "maxiter": 300 if fast else 600},
        )
        if res.fun < best_rss:
            best_rss = float(res.fun)
            best_a, best_g = float(res.x[0]), float(res.x[1])

    X = np.column_stack([Vmat, N ** (-best_a), D ** (-best_g)])
    coef, rss, yhat = _nnls_solve(X, y)
    n = len(y)
    k = len(uV) + 4  # E_V + A + alpha + G + gamma (fixed c)
    return dict(
        c=float(c),
        alpha=best_a,
        gamma=best_g,
        E={v: float(coef[i]) for i, v in enumerate(uV)},
        A=float(coef[-2]),
        G=float(coef[-1]),
        rss=rss,
        rmse=math.sqrt(rss / n),
        bic=n * math.log(max(rss / n, 1e-30)) + k * math.log(n),
        yhat=yhat,
        uV=uV,
        n=n,
        k=k,
        d_key=d_key,
    )


def profile_joint_m1(
    cells: list[dict[str, Any]],
    d_key: str = "D_ref",
    c_grid: np.ndarray | None = None,
    fast: bool = False,
) -> dict[str, Any]:
    if c_grid is None:
        if fast:
            c_grid = np.concatenate([np.linspace(0.0, 0.15, 16), np.linspace(0.2, 1.5, 14)])
        else:
            c_grid = np.concatenate([np.linspace(0.0, 0.20, 41), np.linspace(0.25, 3.0, 24)])
    fits = [fit_joint_m1(cells, float(c), d_key=d_key, fast=fast) for c in c_grid]
    rss_arr = np.array([f["rss"] for f in fits])
    idx = int(np.argmin(rss_arr))
    lo = float(c_grid[max(0, idx - 2)])
    hi = float(c_grid[min(len(c_grid) - 1, idx + 2)])
    res = minimize_scalar(
        lambda cc: fit_joint_m1(cells, float(cc), d_key=d_key, fast=True)["rss"],
        bounds=(lo, hi),
        method="bounded",
        options={"xatol": 1e-3},
    )
    best = fit_joint_m1(cells, float(res.x), d_key=d_key, fast=fast)
    if best["rss"] > fits[idx]["rss"]:
        best = fits[idx]
    n = len(cells)
    best["k"] = best["k"] + 1  # +1 for profiled c
    best["bic"] = n * math.log(max(best["rss"] / n, 1e-30)) + best["k"] * math.log(n)
    thresh = best["rss"] * math.exp(CHI2_95 / n)
    inside = c_grid[rss_arr <= thresh]
    ci_lo = float(inside[0]) if len(inside) else best["c"]
    ci_hi = float(inside[-1]) if len(inside) else best["c"]
    best["c_ci95"] = [ci_lo, ci_hi]
    best["profile"] = [(float(c), float(r)) for c, r in zip(c_grid, rss_arr)]
    return best


def fit_joint_m2(
    cells: list[dict[str, Any]],
    c: float,
    m1_fit: dict[str, Any] | None = None,
    d_key: str = "D_ref",
    fast: bool = False,
) -> dict[str, Any]:
    """Fit M2_joint: E_V + A*N_eff^(-alpha) + B*N_eff^(-beta) + G*D^(-gamma), beta = alpha + delta, delta in [0.15, 4.0]."""
    if m1_fit is None:
        m1_fit = fit_joint_m1(cells, c, d_key=d_key, fast=fast)
    nonemb, emb, D_raw, Vs, _, y = _unpack_cells(cells, d_key=d_key)
    Vmat, uV = _vocab_onehot(Vs)
    N = (nonemb + c * emb) / N_SCALE
    D = D_raw / D_SCALE

    def eval_agd(alpha: float, gamma: float, delta: float) -> float:
        if not (0.015 <= alpha <= 2.5 and 0.015 <= gamma <= 2.5 and 0.15 <= delta <= 4.0):
            return 1e18
        beta = alpha + delta
        X = np.column_stack([Vmat, N ** (-alpha), N ** (-beta), D ** (-gamma)])
        _, rss, _ = _nnls_solve(X, y)
        return rss

    a0, g0 = m1_fit["alpha"], m1_fit["gamma"]
    d_grid = [0.4, 1.2, 2.5, 4.0] if fast else [0.25, 0.6, 1.2, 2.2, 3.5, 4.0]
    starts = [(a0, g0, d) for d in d_grid] + [(0.12, g0, 1.5), (0.25, 0.30, 2.0)]
    best_rss = m1_fit["rss"]
    best_p = (a0, g0, 4.0)
    for sa, sg, sd in starts:
        r0 = eval_agd(sa, sg, sd)
        if r0 < best_rss:
            best_rss, best_p = r0, (sa, sg, sd)
    # Refine from top starts + delta=4 face
    cand = sorted([(eval_agd(sa, sg, sd), sa, sg, sd) for sa, sg, sd in starts], key=lambda t: t[0])
    for _, sa, sg, sd in cand[: (2 if fast else 3)]:
        res = minimize(
            lambda p: eval_agd(float(p[0]), float(p[1]), float(p[2])),
            x0=np.array([sa, sg, sd]),
            method="Nelder-Mead",
            options={"xatol": 1e-4, "fatol": 1e-9, "maxiter": 350 if fast else 700},
        )
        if res.fun < best_rss:
            best_rss = float(res.fun)
            best_p = (float(res.x[0]), float(res.x[1]), float(res.x[2]))

    alpha, gamma, delta = best_p
    beta = alpha + delta
    X = np.column_stack([Vmat, N ** (-alpha), N ** (-beta), D ** (-gamma)])
    coef, rss, yhat = _nnls_solve(X, y)
    # Strict nesting guarantee
    if rss > m1_fit["rss"]:
        return dict(
            c=float(c),
            alpha=m1_fit["alpha"],
            gamma=m1_fit["gamma"],
            delta=delta,
            beta=m1_fit["alpha"] + delta,
            E=m1_fit["E"],
            A=m1_fit["A"],
            B=0.0,
            G=m1_fit["G"],
            rss=m1_fit["rss"],
            rmse=m1_fit["rmse"],
            bic=m1_fit["n"] * math.log(max(m1_fit["rss"] / m1_fit["n"], 1e-30)) + (m1_fit["k"] + 2) * math.log(m1_fit["n"]),
            yhat=m1_fit["yhat"],
            uV=uV,
            n=len(y),
            k=m1_fit["k"] + 2,
            d_key=d_key,
        )
    n = len(y)
    k = len(uV) + 6  # fixed c: E_V + A + alpha + B + delta + G + gamma
    return dict(
        c=float(c),
        alpha=alpha,
        gamma=gamma,
        delta=delta,
        beta=beta,
        E={v: float(coef[i]) for i, v in enumerate(uV)},
        A=float(coef[-3]),
        B=float(coef[-2]),
        G=float(coef[-1]),
        rss=rss,
        rmse=math.sqrt(rss / n),
        bic=n * math.log(max(rss / n, 1e-30)) + k * math.log(n),
        yhat=yhat,
        uV=uV,
        n=n,
        k=k,
        d_key=d_key,
    )


def joint_lrt_bootstrap(
    cells: list[dict[str, Any]],
    c: float,
    n_boot: int = 200,
    seed: int = 20261225,
    d_key: str = "D_ref",
) -> dict[str, Any]:
    """Parametric bootstrap LRT of M1_joint vs M2_joint at fixed c."""
    m1 = fit_joint_m1(cells, c, d_key=d_key, fast=False)
    m2 = fit_joint_m2(cells, c, m1_fit=m1, d_key=d_key, fast=False)
    n = len(cells)
    T_obs = n * math.log(max(m1["rss"], 1e-30) / max(m2["rss"], 1e-30))
    sigma_hat = math.sqrt(m1["rss"] / max(n - (len(m1["uV"]) + 4), 1))
    rng = np.random.default_rng(seed)
    T_boot = np.zeros(n_boot, dtype=float)
    base_cells = [dict(x) for x in cells]
    yhat1 = m1["yhat"]
    for b in range(n_boot):
        yb = yhat1 + rng.normal(0.0, sigma_hat, size=n)
        for i in range(n):
            base_cells[i]["y"] = float(yb[i])
        b1 = fit_joint_m1(base_cells, c, d_key=d_key, fast=True)
        b2 = fit_joint_m2(base_cells, c, m1_fit=b1, d_key=d_key, fast=True)
        T_boot[b] = n * math.log(max(b1["rss"], 1e-30) / max(b2["rss"], 1e-30))
    p_val = float((1 + np.sum(T_boot >= T_obs - 1e-12)) / (n_boot + 1))
    dBIC = float(m1["bic"] - m2["bic"])  # positive favors M2
    return dict(
        T_obs=float(T_obs),
        p_val=p_val,
        dBIC=dBIC,
        sigma_hat=float(sigma_hat),
        m1=m1,
        m2=m2,
        n_boot=n_boot,
    )


def fit_joint_m_av(cells: list[dict[str, Any]], d_key: str = "D_ref", fast: bool = False) -> dict[str, Any]:
    """Fit additive joint law with c=0 and vocab-specific amplitude A_V: E_V + A_V * N_nonemb^(-alpha) + G * D^(-gamma)."""
    nonemb, _, D_raw, Vs, _, y = _unpack_cells(cells, d_key=d_key)
    Vmat, uV = _vocab_onehot(Vs)
    N = nonemb / N_SCALE
    D = D_raw / D_SCALE

    def build_X(alpha: float, gamma: float) -> np.ndarray:
        nf = N ** (-alpha)
        return np.column_stack([Vmat, Vmat * nf[:, None], D ** (-gamma)])

    def eval_ag(alpha: float, gamma: float) -> float:
        if not (0.015 <= alpha <= 2.5 and 0.015 <= gamma <= 2.5):
            return 1e18
        _, rss, _ = _nnls_solve(build_X(alpha, gamma), y)
        return rss

    a_grid = [0.05, 0.12, 0.25, 0.45, 0.75] if fast else [0.04, 0.10, 0.20, 0.35, 0.55, 0.85]
    g_grid = [0.08, 0.20, 0.40, 0.70] if fast else [0.06, 0.15, 0.28, 0.45, 0.70, 1.0]
    cand = sorted([(eval_ag(a, g), a, g) for a in a_grid for g in g_grid], key=lambda t: t[0])
    best_rss, best_a, best_g = cand[0]
    for _, a0, g0 in cand[: (2 if fast else 4)]:
        res = minimize(
            lambda p: eval_ag(float(p[0]), float(p[1])),
            x0=np.array([a0, g0]),
            method="Nelder-Mead",
            options={"xatol": 1e-4, "fatol": 1e-9, "maxiter": 300 if fast else 600},
        )
        if res.fun < best_rss:
            best_rss, best_a, best_g = float(res.fun), float(res.x[0]), float(res.x[1])
    coef, rss, yhat = _nnls_solve(build_X(best_a, best_g), y)
    n = len(y)
    k = 2 * len(uV) + 3  # E_V + A_V + alpha + G + gamma
    return dict(
        alpha=best_a,
        gamma=best_g,
        E={v: float(coef[i]) for i, v in enumerate(uV)},
        A={v: float(coef[len(uV) + i]) for i, v in enumerate(uV)},
        G=float(coef[-1]),
        rss=rss,
        rmse=math.sqrt(rss / n),
        bic=n * math.log(max(rss / n, 1e-30)) + k * math.log(n),
        yhat=yhat,
        uV=uV,
        n=n,
        k=k,
        d_key=d_key,
    )


def predict_joint_m1(fit: dict[str, Any], cells: list[dict[str, Any]]) -> np.ndarray:
    nonemb, emb, D_raw, Vs, _, _ = _unpack_cells(cells, d_key=fit["d_key"])
    N = (nonemb + fit["c"] * emb) / N_SCALE
    D = D_raw / D_SCALE
    E = np.array([fit["E"][int(v)] for v in Vs])
    return E + fit["A"] * (N ** (-fit["alpha"])) + fit["G"] * (D ** (-fit["gamma"]))


def predict_joint_m_av(fit: dict[str, Any], cells: list[dict[str, Any]]) -> np.ndarray:
    nonemb, _, D_raw, Vs, _, _ = _unpack_cells(cells, d_key=fit["d_key"])
    N = nonemb / N_SCALE
    D = D_raw / D_SCALE
    E = np.array([fit["E"][int(v)] for v in Vs])
    A = np.array([fit["A"][int(v)] for v in Vs])
    return E + A * (N ** (-fit["alpha"])) + fit["G"] * (D ** (-fit["gamma"]))


def fit_body_free_cw(cells: list[dict[str, Any]]) -> dict[str, Any]:
    """Body-curvature-free per-width embedding weight c_w across all widths.

    Model: L(w, V, t) = mu_w + E_V + s_w * c_w * (N_emb / 1e6),
    where mu_w absorbs 100% of body-scaling curvature at each width w,
    and s_w = dL/d(N_nonemb/1e6) is the local empirical body slope at width w.
    We also estimate a shared body-free c_shared across all widths.
    """
    # Compute local body slope s_w from untied-50k across all widths (monotone smooth spline / finite diff in log N_nonemb)
    by_w_50k = {c["width"]: (c["nonemb"] / N_SCALE, c["y"]) for c in cells if c["V"] == 50432 and c["tie"] == "untied"}
    ws_sorted = sorted(by_w_50k)
    logN = np.array([math.log(by_w_50k[w][0]) for w in ws_sorted])
    y50 = np.array([by_w_50k[w][1] for w in ws_sorted])
    # Local dL/d(log N) via central finite differences, then dL/dN = (dL/dlogN)/N
    dL_dlogN = np.gradient(y50, logN)
    s_w = {w: float(dL_dlogN[i] / by_w_50k[w][0]) for i, w in enumerate(ws_sorted)}

    # Also compute direct within-width Delta_V(w) = L(tied-8k) - L(untied-50k)
    by_w_8k = {c["width"]: c["y"] for c in cells if c["V"] == 8192 and c["tie"] == "tied"}
    delta_v = {w: float(by_w_8k[w] - by_w_50k[w][1]) for w in ws_sorted if w in by_w_8k}

    # Build linear design for shared body-free c: y = mu_w + E_V (with E_50432=0) + c * (s_w * N_emb/1e6)
    uW = sorted({c["width"] for c in cells})
    uV = sorted({c["V"] for c in cells})
    n = len(cells)
    X_w = np.zeros((n, len(uW)))
    X_v = np.zeros((n, len(uV) - 1))  # omit last vocab (50432) for identifiability
    z_emb = np.zeros(n)
    y = np.array([c["y"] for c in cells], dtype=float)
    for i, c in enumerate(cells):
        X_w[i, uW.index(c["width"])] = 1.0
        if c["V"] != uV[-1]:
            X_v[i, uV.index(c["V"])] = 1.0
        z_emb[i] = s_w[c["width"]] * (c["emb"] / N_SCALE)

    # Shared c_bodyfree
    X_shared = np.column_stack([X_w, X_v, z_emb])
    beta_sh, _, _, _ = np.linalg.lstsq(X_shared, y, rcond=None)
    yhat_sh = X_shared @ beta_sh
    rss_sh = float(np.sum((y - yhat_sh) ** 2))
    c_shared = float(beta_sh[-1])

    # Null model: c = 0 (pure mu_w + E_V)
    X_null = np.column_stack([X_w, X_v])
    beta_0, _, _, _ = np.linalg.lstsq(X_null, y, rcond=None)
    yhat_0 = X_null @ beta_0
    rss_0 = float(np.sum((y - yhat_0) ** 2))

    # Per-width c_w (only identifiable where width has >= 2 arms; on Phase 2 there are 2 arms: 8k-tied and 50k-untied,
    # so with E_8k shared across widths, per-width c_w IS identifiable for every width except one reference E_8k degree of freedom!)
    # Specifically, fit E_V from Phase 1+2 jointly, and allow c_w per width (drop one E_8k? Wait: z_emb differs across w, so X_w + X_v + diag(z_emb) is full rank!)
    Z_w = X_w * z_emb[:, None]
    X_pw = np.column_stack([X_w, X_v, Z_w])
    rank_pw = int(np.linalg.matrix_rank(X_pw))
    beta_pw, _, _, _ = np.linalg.lstsq(X_pw, y, rcond=None)
    yhat_pw = X_pw @ beta_pw
    rss_pw = float(np.sum((y - yhat_pw) ** 2))
    c_w_map = {w: float(beta_pw[len(uW) + (len(uV) - 1) + j]) for j, w in enumerate(uW)}

    # F-test: shared c_bodyfree vs c=0, and per-width c_w vs shared c_bodyfree
    df_sh = n - X_shared.shape[1]
    f_sh = ((rss_0 - rss_sh) / 1.0) / max(rss_sh / max(df_sh, 1), 1e-18)
    p_sh = float(1.0 - stats.f.cdf(f_sh, 1, max(df_sh, 1)))

    df_pw_num = X_pw.shape[1] - X_shared.shape[1]
    df_pw_den = n - X_pw.shape[1]
    f_pw = ((rss_sh - rss_pw) / max(df_pw_num, 1)) / max(rss_pw / max(df_pw_den, 1), 1e-18)
    p_pw = float(1.0 - stats.f.cdf(f_pw, max(df_pw_num, 1), max(df_pw_den, 1)))

    # Spearman trend of Delta_V(w) with width
    dv_ws = sorted(delta_v)
    dv_vals = [delta_v[w] for w in dv_ws]
    rho_dv, p_dv = stats.spearmanr(dv_ws, dv_vals)

    return dict(
        s_w=s_w,
        delta_v=delta_v,
        delta_v_spearman=float(rho_dv),
        delta_v_spearman_p=float(p_dv),
        c_shared_bodyfree=c_shared,
        rss_null=rss_0,
        rss_shared=rss_sh,
        rss_per_width=rss_pw,
        rmse_null=math.sqrt(rss_0 / n),
        rmse_shared=math.sqrt(rss_sh / n),
        rmse_per_width=math.sqrt(rss_pw / n),
        f_shared_vs_null=float(f_sh),
        p_shared_vs_null=p_sh,
        f_per_width_vs_shared=float(f_pw),
        p_per_width_vs_shared=p_pw,
        c_w=c_w_map,
        rank_pw=rank_pw,
        ncols_pw=int(X_pw.shape[1]),
        n=n,
    )
