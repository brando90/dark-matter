"""Experiment 25 library: James-Stein calibrated sweep envelope and convex quadratic hyperparameter law."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from py_src.safe_pickle import load_xz_pickle  # noqa: E402

PORIAN = ROOT / "data" / "data_resolving_discrepancies" / "experiment_results.pickle.xz"
SEED_SIGMA = ROOT / "experiments" / "dm2_real_ladders" / "results" / "seed_sigma.csv"

VOCAB = 50432
C_E5_P2 = 0.03867  # E5 Phase 2 full-ladder M1 c (11_e5_embedding_ladder_runs/out/phase2_nnls)
WIDTHS = [96.0, 128.0, 224.0, 320.0, 480.0, 640.0, 832.0]
SMALL = [96.0, 128.0]
SMALL_128 = [128.0, 224.0]
LARGE = [640.0, 832.0]
TINY_TRAIN = [224.0, 320.0, 480.0, 640.0, 832.0]
LARGE_TRAIN = [96.0, 128.0, 224.0, 320.0, 480.0]
VARIANTS = {
    "fixed_b64_lr3e3_b95": (64.0, 0.003, 0.95),
    "fixed_b128_lr3e3_b99": (128.0, 0.003, 0.99),
}
COUNTS = ("N_e5_p2", "N_nonemb", "N_tied")


def porian_counts(w: float, depth: float) -> tuple[float, float]:
    h = 256 * ((int(2 * 4 * w / 3) + 255) // 256)
    nonemb = depth * (4 * w * w + 3 * w * h)
    return float(nonemb), float(nonemb + VOCAB * w)


def load_sweep_and_meta() -> tuple[pd.DataFrame, dict[float, float], dict[float, dict]]:
    raw = load_xz_pickle(PORIAN)
    sw = raw[(raw.hparams == "sweep") & (raw.dataset == "rw")]
    rows = []
    for i, r in sw.iterrows():
        v = r["val/loss"].dropna()
        y, lstep = float(v.values[-1]), float(v.index.values[-1])
        ne, nt = porian_counts(float(r.width), float(r.depth))
        rows.append(
            dict(
                run=int(i),
                width=float(r.width),
                depth=float(r.depth),
                bs=float(r.bs),
                lr=float(r.lr),
                beta2=float(r.beta2),
                y=y,
                logged_step=lstep,
                max_step=float(r.max_step),
                seq_len=float(r.seq_len),
                N_nonemb=ne,
                N_tied=nt,
                N_e5_p2=ne + C_E5_P2 * 2 * VOCAB * float(r.width),
            )
        )
    T = pd.DataFrame(rows).sort_values(["width", "bs", "lr", "beta2"]).reset_index(drop=True)

    s = pd.read_csv(SEED_SIGMA)
    s = s[s.dataset == "rw"]
    sd = {float(r.width): float(r.sd) for r in s.itertuples()}
    sd[640.0] = sd[480.0]
    sd[832.0] = sd[480.0]

    ts = raw[(raw.hparams == "tuned") & (raw.warmup == "short") & (raw.decay == "const") & (raw.dataset == "rw")]
    ts_map = {}
    for _, r in ts.iterrows():
        v = r["val/loss"].dropna()
        ts_map[float(r.width)] = dict(
            bs=float(r.bs),
            lr=float(r.lr),
            beta2=float(r.beta2),
            seq_len=float(r.seq_len),
            steps=v.index.values.astype(float),
            losses=v.values.astype(float),
        )
    return T, sd, ts_map


def _topk_mean(Y: np.ndarray, k: int = 6) -> np.ndarray:
    return np.sort(Y, axis=-1)[..., :k].mean(axis=-1)


def js_envelope_analysis(
    T: pd.DataFrame,
    y: np.ndarray,
    sd: dict[float, float],
    rng: np.random.Generator,
    B: int = 1000,
    k_top: int = 6,
) -> dict[str, Any]:
    """James-Stein empirical-Bayes calibrated top-k envelope and Delta_small."""
    y = np.asarray(y, dtype=float)
    ws = T["width"].values
    idx_w = {w: np.flatnonzero(ws == w) for w in WIDTHS}

    env = {}
    eps_by_w = {}
    for w in WIDTHS:
        ii = idx_w[w]
        yw = y[ii]
        sw = sd[w]
        m_w = len(ii)
        obs = float(_topk_mean(yw, k_top))
        # Variance-preserving empirical-Bayes James-Stein shrinkage:
        # Var(y_shrunk) = (sqrt(lam))^2 * Var(y_w) = max(0, Var(y_w) - s_w^2) = tau^2
        var_y = float(np.var(yw, ddof=1))
        lam = max(0.0, 1.0 - ((m_w - 3.0) / max(m_w - 1.0, 1.0)) * (sw * sw) / max(var_y, 1e-12))
        y_shrunk = float(np.mean(yw)) + math.sqrt(lam) * (yw - float(np.mean(yw)))
        # Shared noise draw bank eps per width (reused for variant draws to preserve Cov(y_j, top_k(y_w)))
        eps = rng.normal(0.0, sw, size=(B, m_w))
        eps_by_w[w] = eps
        draws_bias = _topk_mean(y_shrunk[None, :] + eps, k_top)
        bias = float(np.mean(draws_bias) - float(_topk_mean(y_shrunk, k_top)))
        corr = obs - bias
        # Pivotal bootstrap distribution for corr: corr - (draws_bias - mean(draws_bias))
        draws_corr = corr - (draws_bias - float(np.mean(draws_bias)))
        env[w] = dict(raw=obs, corr=corr, bias=bias, lam=lam, draws=draws_corr)

    # Variant deltas (reusing exact coupled noise column from eps_by_w[w])
    deltas = {}
    for vname, (bs, lr, b2) in VARIANTS.items():
        v_draws = {}
        v_obs = {}
        for w in WIDTHS:
            ii = idx_w[w]
            m = np.flatnonzero(
                (T.width.values == w)
                & (T.bs.values == bs)
                & np.isclose(T.lr.values, lr)
                & np.isclose(T.beta2.values, b2)
            )
            assert len(m) == 1, f"Expected 1 row for {vname} w={w}, got {len(m)}"
            j = int(m[0])
            local_j = int(np.flatnonzero(ii == j)[0])
            v_obs[w] = float(y[j])
            v_draws[w] = y[j] - eps_by_w[w][:, local_j]

        for stratum_name, small_set in [("all_w96_w128", SMALL), ("low_noise_w128_w224", SMALL_128)]:
            gap_small_obs = float(np.mean([v_obs[w] - env[w]["corr"] for w in small_set]))
            gap_large_obs = float(np.mean([v_obs[w] - env[w]["corr"] for w in LARGE]))
            d_obs = gap_small_obs - gap_large_obs

            gap_small_dr = np.mean([v_draws[w] - env[w]["draws"] for w in small_set], axis=0)
            gap_large_dr = np.mean([v_draws[w] - env[w]["draws"] for w in LARGE], axis=0)
            d_dr = gap_small_dr - gap_large_dr
            lo, hi = np.percentile(d_dr, [2.5, 97.5])
            deltas[f"{vname}__{stratum_name}"] = dict(
                delta_small=d_obs,
                ci95=[float(lo), float(hi)],
                gap_small=gap_small_obs,
                gap_large=gap_large_obs,
                per_width_gap={str(int(w)): float(v_obs[w] - env[w]["corr"]) for w in WIDTHS},
            )
    return dict(env={str(int(w)): {k: v for k, v in env[w].items() if k != "draws"} for w in WIDTHS}, deltas=deltas)


# ---------------- Convex Quadratic Hyperparameter-Mistuning Scaling Law ----------------


def fit_m_base(df: pd.DataFrame, count_col: str, y: np.ndarray | None = None) -> dict[str, Any]:
    """Fit M_base: E + A * (N/1e6)^(-alpha)."""
    N = df[count_col].values / 1e6
    yv = df["y"].values if y is None else np.asarray(y, dtype=float)

    def resid(p):
        E, A, alpha = p
        return (E + A * (N ** (-alpha))) - yv

    best = None
    for x0 in ([1.8, 3.0, 0.25], [2.2, 2.5, 0.15], [1.0, 4.0, 0.10]):
        r = least_squares(resid, x0=x0, bounds=([0.0, 0.0, 0.02], [10.0, 50.0, 2.0]), max_nfev=3000)
        if best is None or r.cost < best.cost:
            best = r
    E, A, alpha = [float(x) for x in best.x]
    yhat = E + A * (N ** (-alpha))
    rmse = math.sqrt(float(np.mean((yv - yhat) ** 2)))
    return dict(E=E, A=A, alpha=alpha, rmse=rmse, count_col=count_col, k=3)


def predict_m_base(fit: dict[str, Any], df: pd.DataFrame) -> np.ndarray:
    N = df[fit["count_col"]].values / 1e6
    return fit["E"] + fit["A"] * (N ** (-fit["alpha"]))


def fit_m_quad(
    df: pd.DataFrame,
    count_col: str,
    y: np.ndarray | None = None,
    diagonal: bool = False,
    loss: str = "linear",
    f_scale: float = 0.05,
) -> dict[str, Any]:
    """Fit convex PSD quadratic hyperparameter-mistuning scaling law:
    L(N, lr, bs, beta2) = E + A*(N/1e6)^(-alpha) + (L11*u)^2 + (L21*u + L22*v)^2 + d_b95 * I[beta2==0.95]
    where u = log(lr) - (a_lr + b_lr*log(N/1e6)), v = log(bs) - (a_bs + b_bs*log(N/1e6)).
    """
    N = df[count_col].values / 1e6
    logN = np.log(N)
    log_lr = np.log(df["lr"].values)
    log_bs = np.log(df["bs"].values)
    is_b95 = (np.isclose(df["beta2"].values, 0.95)).astype(float)
    yv = df["y"].values if y is None else np.asarray(y, dtype=float)

    def unpack(p):
        if diagonal:
            E, A, alpha, a_lr, b_lr, a_bs, b_bs, L11, L22, d95 = p
            L21 = 0.0
        else:
            E, A, alpha, a_lr, b_lr, a_bs, b_bs, L11, L21, L22, d95 = p
        return E, A, alpha, a_lr, b_lr, a_bs, b_bs, L11, L21, L22, d95

    def pred(p):
        E, A, alpha, a_lr, b_lr, a_bs, b_bs, L11, L21, L22, d95 = unpack(p)
        u = log_lr - (a_lr + b_lr * logN)
        v = log_bs - (a_bs + b_bs * logN)
        Q = (L11 * u) ** 2 + (L21 * u + L22 * v) ** 2
        return E + A * (N ** (-alpha)) + Q + d95 * is_b95

    def resid(p):
        return pred(p) - yv

    if diagonal:
        lo = [0.0, 0.0, 0.02, -10.0, -2.0, -2.0, -2.0, 0.0, 0.0, -0.5]
        hi = [10.0, 50.0, 2.0, 2.0, 2.0, 10.0, 2.0, 3.0, 3.0, 0.5]
        starts = [
            [2.0, 3.0, 0.20, -4.0, -0.35, 3.0, 0.45, 0.25, 0.25, 0.0],
            [1.5, 3.5, 0.15, -3.5, -0.30, 3.5, 0.40, 0.35, 0.20, 0.02],
            [2.5, 2.5, 0.30, -4.5, -0.40, 2.5, 0.50, 0.20, 0.30, -0.02],
        ]
    else:
        lo = [0.0, 0.0, 0.02, -10.0, -2.0, -2.0, -2.0, 0.0, -3.0, 0.0, -0.5]
        hi = [10.0, 50.0, 2.0, 2.0, 2.0, 10.0, 2.0, 3.0, 3.0, 3.0, 0.5]
        starts = [
            [2.0, 3.0, 0.20, -4.0, -0.35, 3.0, 0.45, 0.25, 0.0, 0.25, 0.0],
            [1.5, 3.5, 0.15, -3.5, -0.30, 3.5, 0.40, 0.35, -0.1, 0.20, 0.02],
            [2.5, 2.5, 0.30, -4.5, -0.40, 2.5, 0.50, 0.20, 0.1, 0.30, -0.02],
        ]

    best = None
    for x0 in starts:
        r = least_squares(resid, x0=x0, bounds=(lo, hi), loss=loss, f_scale=f_scale, max_nfev=6000)
        if best is None or r.cost < best.cost:
            best = r

    E, A, alpha, a_lr, b_lr, a_bs, b_bs, L11, L21, L22, d95 = [float(x) for x in unpack(best.x)]
    yhat = pred(best.x)
    rmse = math.sqrt(float(np.mean((yv - yhat) ** 2)))
    return dict(
        E=E,
        A=A,
        alpha=alpha,
        a_lr=a_lr,
        b_lr=b_lr,
        a_bs=a_bs,
        b_bs=b_bs,
        L11=L11,
        L21=L21,
        L22=L22,
        kappa_lr=L11 * L11 + L21 * L21,
        kappa_bs=L22 * L22,
        kappa_int=2.0 * L21 * L22,
        delta_b95=d95,
        rmse=rmse,
        count_col=count_col,
        diagonal=diagonal,
        loss=loss,
        k=10 if diagonal else 11,
    )


def predict_m_quad(fit: dict[str, Any], df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (total_pred, base_powerlaw_pred, mistuning_penalty_Q)."""
    N = df[fit["count_col"]].values / 1e6
    logN = np.log(N)
    u = np.log(df["lr"].values) - (fit["a_lr"] + fit["b_lr"] * logN)
    v = np.log(df["bs"].values) - (fit["a_bs"] + fit["b_bs"] * logN)
    Q = (fit["L11"] * u) ** 2 + (fit["L21"] * u + fit["L22"] * v) ** 2
    is_b95 = (np.isclose(df["beta2"].values, 0.95)).astype(float)
    base = fit["E"] + fit["A"] * (N ** (-fit["alpha"]))
    total = base + Q + fit["delta_b95"] * is_b95
    return total, base, Q + fit["delta_b95"] * is_b95
