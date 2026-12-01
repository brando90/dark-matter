"""Experiment 20 shared code (12-01-2026): run clouds, parameter counts, the 5-parameter additive joint fitter, scores.

Law (additive Chinchilla form, never multiplicative):
    L(N_c, D) = E + A * (N_c / 1e6)^(-alpha) + B * (D / 1e9)^(-beta),   E, A, B >= 0.
Porian is read only through py_src.safe_pickle.load_xz_pickle. DM-2's data.py is imported for porian_counts,
interp_log and chinchilla_points (its load_porian, which calls pd.read_pickle, is never called).
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, nnls

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DM2 = ROOT / "experiments" / "dm2_real_ladders"
F19 = ROOT / "experiments" / "19_token_budget_nested_lrt_controls_first_start_27Nov2026_end_27Nov2026"
PORIAN_PKL = ROOT / "data" / "data_resolving_discrepancies" / "experiment_results.pickle.xz"
SEED_SIGMA = DM2 / "results" / "seed_sigma.csv"
for p in (str(ROOT), str(DM2)):
    if p not in sys.path:
        sys.path.insert(0, p)
import data as DM2DATA  # noqa: E402  (dm2_real_ladders/data.py)
from py_src.safe_pickle import load_xz_pickle  # noqa: E402

V = 50432
C_E5 = 0.016594           # E5 phase 1, M1 (primary)
C_E5_M2 = 0.015667        # E5 phase 1, M2
C_E5_LO, C_E5_HI = 0.004845, 0.030552   # M1 95% set ends
TS_SLICES = (5, 10, 20, 40, 80)
CLOUDS = ("porian_rw_bc", "porian_owt2_bc", "porian_rw_ts", "porian_owt2_ts", "chinchilla_clean234")
PORIAN_CLOUDS = CLOUDS[:4]
MAIN_VARIANTS = ("e5_c", "nonemb", "tied", "untied", "tied_drop2")
SEED = 20261201


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


INPUTS = {
    "porian_pickle": PORIAN_PKL,
    "seed_sigma": SEED_SIGMA,
    "chinchilla_points": DM2 / "data" / "epoch_research_svg_extracted_data.csv",
    "chinchilla_arch": DM2 / "data" / "chinchilla_model_parameters.csv",
    "dm2_data_py": DM2 / "data.py",
    "design_rw_f19": F19 / "results" / "design_rw.csv",
    "design_owt2_f19": F19 / "results" / "design_owt2.csv",
    "e5_analysis_json": ROOT / "experiments" / "11_e5_embedding_ladder_runs" / "out" / "phase1" / "analysis.json",
    "readme_prereg": HERE / "README.md",
}


def input_hashes():
    return {k: sha256(p) for k, p in INPUTS.items()}


def record_env(stage, info):
    """Merge one stage's record into results/run_environment.json (versions, host, CPU/wall, UTC times, input
    SHA-256s; no environment variables are stored except the three BLAS thread settings, by name)."""
    import json
    import os
    import platform
    import scipy
    path = HERE / "results" / "run_environment.json"
    env = json.loads(path.read_text()) if path.exists() else {}
    env["common"] = dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                         pandas=pd.__version__, platform=platform.platform(), host=platform.node(),
                         cpu_count=os.cpu_count(),
                         blas_threads={k: os.environ.get(k) for k in
                                       ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")})
    env[stage] = info
    path.write_text(json.dumps(env, indent=1, sort_keys=True) + "\n")


# ---------------------------------------------------------------- data
_P = None


def porian_runs():
    """One row per Porian run (975), counts from DM-2's porian_counts; loaded via the allow-list unpickler only."""
    global _P
    if _P is not None:
        return _P
    df = load_xz_pickle(PORIAN_PKL)
    rows = []
    for i, r in df.iterrows():
        c = DM2DATA.porian_counts(r.width, r.depth)
        vl = r["val/loss"].dropna()
        tps = float(r.bs * r.seq_len)
        rows.append(dict(run=i, dataset=r.dataset, hparams=r.hparams, warmup=r.warmup, decay=r.decay,
                         width=float(r.width), depth=float(r.depth), seed=r.seed,
                         N_nonemb=float(c["N_nonemb"]), N_tied=float(c["N_total"]),
                         steps=vl.index.values.astype(float), losses=vl.values.astype(float), tok_per_step=tps,
                         final_loss=float(vl.values[-1]), final_tokens=float(vl.index.values[-1]) * tps))
    _P = pd.DataFrame(rows)
    return _P


def _porian_frame(rows):
    d = pd.DataFrame(rows)
    d["N_emb_unique"] = 2.0 * V * d.width
    d["size_id"] = d.width
    return d.sort_values(["N_tied", "D"]).reset_index(drop=True)


def cloud_bc(ds, min_tpp=None):
    P = porian_runs()
    s = P[(P.dataset == ds) & (P.hparams == "base") & (P.warmup == "short") & (P.decay == "chinchilla")]
    rows = [dict(width=r.width, N_nonemb=r.N_nonemb, N_tied=r.N_tied, D=r.final_tokens, y=r.final_loss)
            for r in s.itertuples()]
    d = _porian_frame(rows)
    if min_tpp is not None:
        d = d[d.D / d.N_tied >= min_tpp].reset_index(drop=True)
    return d


def cloud_ts(ds):
    """Folder 14's ladder(ds, 'TS', k): the single tuned/short/const run per width read at tokens = k * N_tied."""
    P = porian_runs()
    s = P[(P.dataset == ds) & (P.hparams == "tuned") & (P.warmup == "short") & (P.decay == "const")]
    rows = []
    for k in TS_SLICES:
        for w, g in s.groupby("width"):
            assert len(g) == 1
            r = g.iloc[0]
            y = DM2DATA.interp_log(k * r.N_tied / r.tok_per_step, r.steps, r.losses)
            if np.isfinite(y):
                rows.append(dict(width=w, N_nonemb=r.N_nonemb, N_tied=r.N_tied, D=k * r.N_tied, y=float(y), k=k))
    return _porian_frame(rows)


def cloud_chinchilla():
    pts, arch = DM2DATA.chinchilla_points()
    emb = arch["Embedding Parameters"].values.astype(float)
    pts = pts[pts.D / pts.N_source >= 1.0].copy()
    d = pd.DataFrame(dict(size_id=pts.arch_row.values, N_nonemb=pts.N_nonemb.values.astype(float),
                          N_emb_unique=emb[pts.arch_row.values], N_reported=pts.N_reported.values.astype(float),
                          D=pts.D.values.astype(float), y=pts.L.values.astype(float),
                          N_source=pts.N_source.values.astype(float)))
    d["N_tied"] = d.N_nonemb + d.N_emb_unique
    return d.sort_values(["N_tied", "D"]).reset_index(drop=True)


def load_cloud(name):
    if name == "porian_rw_bc":
        return cloud_bc("rw")
    if name == "porian_owt2_bc":
        return cloud_bc("owt2")
    if name == "porian_rw_bc99":
        return cloud_bc("rw", min_tpp=1.0)
    if name == "porian_owt2_bc99":
        return cloud_bc("owt2", min_tpp=1.0)
    if name == "porian_rw_bc_tpp5":      # post hoc only (posthoc_bc_tpp5.py)
        return cloud_bc("rw", min_tpp=5.0)
    if name == "porian_owt2_bc_tpp5":
        return cloud_bc("owt2", min_tpp=5.0)
    if name == "porian_rw_ts":
        return cloud_ts("rw")
    if name == "porian_owt2_ts":
        return cloud_ts("owt2")
    if name == "chinchilla_clean234":
        return cloud_chinchilla()
    raise KeyError(name)


def seed_sd_fn(ds):
    t = pd.read_csv(SEED_SIGMA)
    t = t[t.dataset == ds].sort_values("width")
    lw, ls = np.log(t.width.values), np.log(t.sd.values)
    return lambda w: np.exp(np.interp(np.log(np.asarray(w, float)), lw, ls))   # np.interp holds the end values


# ---------------------------------------------------------------- counts
def count(df, variant, is_chinchilla):
    """Parameter count N_c for a variant. N_emb_unique is 2 V w on Porian and the table's Embedding Parameters on
    Chinchilla; the tied count is N_nonemb + V w (Porian) and N_nonemb + Emb (Chinchilla)."""
    ne, emb = df.N_nonemb.values, df.N_emb_unique.values
    tied_emb = emb / 2.0 if not is_chinchilla else emb
    if variant in ("tied", "tied_drop2"):
        return ne + tied_emb
    if variant == "untied":
        return ne + 2.0 * tied_emb
    if variant == "nonemb":
        return ne.copy()
    cs = {"e5_c": C_E5, "e5_c_m2": C_E5_M2, "e5_c_lo": C_E5_LO, "e5_c_hi": C_E5_HI}
    if variant in cs:
        return ne + cs[variant] * emb
    if variant == "e5_c_emb2x":
        assert is_chinchilla
        return ne + C_E5 * 2.0 * emb
    raise KeyError(variant)


# ---------------------------------------------------------------- fitter
A_GRID = np.exp(np.linspace(np.log(0.05), np.log(2.0), 12))
EXP_LO, EXP_HI = 0.02, 3.0


def _design(n, d, a, b):
    return np.column_stack([np.ones_like(n), n ** (-a), d ** (-b)])


def _project(n, d, y, a, b):
    X = _design(n, d, a, b)
    coef, rnorm = nnls(X, y)
    return coef, rnorm ** 2


def predict(p, N, D):
    E, A, a, B, b = p
    return E + A * (np.asarray(N, float) / 1e6) ** (-a) + B * (np.asarray(D, float) / 1e9) ** (-b)


def fit_joint(N, D, y, n_polish=4):
    """Returns dict(E, A, alpha, B, beta, sse, rmse_in). Variable projection on a 12 x 12 (alpha, beta) grid, Nelder-Mead
    polish of the 4 best on (log alpha, log beta), then L-BFGS-B on all five parameters."""
    n, d, y = np.asarray(N, float) / 1e6, np.asarray(D, float) / 1e9, np.asarray(y, float)
    if len(np.unique(n)) < 2 or len(y) < 6:
        raise ValueError("too few points for a 5-parameter joint fit")
    grid = []
    for a in A_GRID:
        for b in A_GRID:
            grid.append((_project(n, d, y, a, b)[1], a, b))
    grid.sort(key=lambda t: t[0])
    best = None

    def vp(z):
        a, b = np.exp(np.clip(z, np.log(EXP_LO), np.log(EXP_HI)))
        return _project(n, d, y, a, b)[1]

    def full(p):
        E, A, a, B, b = p
        r = E + A * n ** (-a) + B * d ** (-b) - y
        return float(r @ r)

    for _, a0, b0 in grid[:n_polish]:
        r = minimize(vp, np.log([a0, b0]), method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-12, maxiter=2000))
        a, b = np.exp(np.clip(r.x, np.log(EXP_LO), np.log(EXP_HI)))
        coef, _ = _project(n, d, y, a, b)
        p0 = np.array([coef[0], coef[1], a, coef[2], b])
        r2 = minimize(full, p0, method="L-BFGS-B",
                      bounds=[(0, None), (0, None), (EXP_LO, EXP_HI), (0, None), (EXP_LO, EXP_HI)],
                      options=dict(ftol=1e-15, gtol=1e-12, maxiter=5000))
        cand = [(full(p0), p0)]
        if np.all(np.isfinite(r2.x)):
            cand.append((full(r2.x), r2.x))
        for s, p in cand:
            if best is None or s < best[0]:
                best = (s, np.asarray(p, float))
    s, p = best
    return dict(E=p[0], A=p[1], alpha=p[2], B=p[3], beta=p[4], sse=s, rmse_in=float(np.sqrt(s / len(y))))


def params(f):
    return np.array([f["E"], f["A"], f["alpha"], f["B"], f["beta"]])


# ---------------------------------------------------------------- splits and scores
def sizes(df):
    """Distinct size ids sorted by N_tied."""
    g = df.groupby("size_id").N_tied.first().sort_values()
    return list(g.index)


def n_train_largest_third(m):
    return m - int(np.ceil(m / 3))


def fit_variant(df, variant, train_sizes, is_chin):
    tr = list(train_sizes)
    if variant == "tied_drop2":
        tr = tr[2:]
    m = df.size_id.isin(tr).values
    N = count(df, variant, is_chin)
    f = fit_joint(N[m], df.D.values[m], df.y.values[m])
    return f, N


def errors(df, variant, f, N, mask):
    """prediction minus observed on the masked rows"""
    return predict(params(f), N[mask], df.D.values[mask]) - df.y.values[mask]


def rmse(e):
    return float(np.sqrt(np.mean(np.square(e))))


def macro_rmse(e, sid):
    s = pd.Series(np.square(e)).groupby(np.asarray(sid)).mean()
    return float(np.sqrt(s.mean()))
