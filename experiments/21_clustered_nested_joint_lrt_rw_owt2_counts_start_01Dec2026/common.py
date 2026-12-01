"""Folder 21 (12-01-2026) shared code: Porian loader (safe pickle only), design grids, parameter counts, and the
width random-effects (RE) bootstrap around py_src.nested_joint_lrt.Design.

Law forms are additive throughout (never multiplicative):
    M1 : y = E + A n^-alpha + B d^-beta                 n = N_c / 1e6, d = D / 1e9
    M2 : M1 + C n^-gamma,  gamma >= alpha + 0.15         (gamma is the FAST exponent, the term that matters at small N)

Width RE bootstrap. With standardized weighted M1 residuals e_i = sqrt(w_i) (y_i - f1.fitted_i) grouped by width g(i)
(W groups), the one-way random-effects method of moments gives
    MSW = sum_g sum_i (e_i - ebar_g)^2 / (npts - W),  MSB = sum_g n_g (ebar_g - ebar)^2 / (W - 1),
    n0  = (npts - sum_g n_g^2 / npts) / (W - 1),       tau2_raw = max(0, (MSB - MSW) / n0).
The total second moment m2 = sum_i e_i^2 / npts is split into tau2_raw and m2 - tau2_raw, and both are rescaled by
npts / (npts - 5):  tau2_hat = tau2_raw * npts / (npts - 5),  sigma_eps2_hat = max(1e-12, (m2 - tau2_raw) npts / (npts - 5)).
So tau2_hat + sigma_eps2_hat = RSS_1 / (npts - 5), folder 19's sigma_hat^2, and tau2_hat = 0 is folder 19's independent
bootstrap exactly (bit for bit with the same generator, because no width effect is drawn when tau2_hat = 0).
Per draw: u_g ~ N(0, tau2_hat), eps_i ~ N(0, sigma_eps2_hat), y* = f1.fitted + (u_g(i) + eps_i) / sqrt(w_i).
p = (1 + #{T* >= T - 1e-12}) / (B + 1); detect iff p <= 0.05.
"""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from py_src.nested_joint_lrt import Design, LEVEL, N_PARAMS_M1  # noqa: E402
from py_src.safe_pickle import load_xz_pickle  # noqa: E402

RESULTS = HERE / "results"
PORIAN = ROOT / "data" / "data_resolving_discrepancies" / "experiment_results.pickle.xz"
PORIAN_SHA256 = "eae02848c22e72f90d1a08fb4d3f9782941563fd70636a33ce30692ec709bc34"
SEED_SIGMA = ROOT / "experiments" / "dm2_real_ladders" / "results" / "seed_sigma.csv"
E19 = ROOT / "experiments" / "19_token_budget_nested_lrt_controls_first_start_27Nov2026_end_27Nov2026"
E5_ANALYSIS = ROOT / "experiments" / "11_e5_embedding_ladder_runs" / "out" / "phase1" / "analysis.json"

V = 50432                      # Porian vocabulary (dm2_real_ladders/data.py PORIAN_VOCAB)
C_E5 = 0.016594                # E5 phase 1 primary M1 c = 0.01659374357146154 (11_e5_*/out/phase1/analysis.json), rounded
DATASETS = ("rw", "owt2")
SCHEDULES = ("TS", "BC")      # TS: tuned-short-const read at D/N_tied in {5,10,20,40,80}; BC: base-short-chinchilla finals
COUNTS = ("tied", "e5_c", "nonemb")
TS_SLICES = (5, 10, 20, 40, 80)
BC_TPP = (5.0, 80.0)
W96 = 96.0


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---- data --------------------------------------------------------------------------------------------------------
def porian_counts(w, depth):
    """OpenLM SwiGLU count, identical to dm2_real_ladders/data.py porian_counts: N_nonemb and the tied total."""
    h = 256 * ((int(2 * 4 * w / 3) + 255) // 256)
    nonemb = depth * (4 * w * w + 3 * w * h)
    return dict(N_tied=nonemb + V * w, N_nonemb=nonemb)


def interp_log(x, xs, ys):
    """Linear interpolation of ys in log(xs) at x; nan outside [min, max] (dm2_real_ladders/data.py interp_log)."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    o = np.argsort(xs)
    xs, ys = xs[o], ys[o]
    if len(xs) == 0 or x < xs[0] or x > xs[-1]:
        return np.nan
    return float(np.interp(np.log(x), np.log(xs), ys))


def load_porian():
    """Porian runs through the exact allow-list loader (never pickle.load / pd.read_pickle). Same derived columns as
    dm2_real_ladders/data.py load_porian, which folder 19 used through folder 14's e2lib."""
    df = load_xz_pickle(PORIAN, sha256=PORIAN_SHA256)
    rows = []
    for i, r in df.iterrows():
        c = porian_counts(r.width, r.depth)
        vl = r["val/loss"].dropna()
        tok_per_step = r.bs * r.seq_len
        rows.append(dict(run=i, dataset=r.dataset, hparams=r.hparams, warmup=r.warmup, decay=r.decay,
                         width=float(r.width), depth=float(r.depth), seed=r.seed, **c,
                         steps=vl.index.values.astype(float), losses=vl.values.astype(float),
                         tok_per_step=tok_per_step, final_loss=float(vl.values[-1]),
                         final_tokens=float(vl.index.values[-1]) * tok_per_step))
    return pd.DataFrame(rows)


def seed_sd_interp(ds):
    """Folder 19's weights: DM-2 seed sd, linear in log width on log sd, held at the end widths outside 96..480."""
    t = pd.read_csv(SEED_SIGMA)
    t = t[t.dataset == ds].sort_values("width")
    lw, ls = np.log(t.width.values), np.log(t.sd.values)
    return lambda w: float(np.exp(np.interp(np.log(w), lw, ls)))


def count_values(count, N_nonemb, width):
    N_nonemb, width = np.asarray(N_nonemb, float), np.asarray(width, float)
    if count == "tied":
        return N_nonemb + V * width
    if count == "e5_c":
        return N_nonemb + C_E5 * 2.0 * V * width
    if count == "nonemb":
        return N_nonemb.copy()
    raise ValueError(count)


def load_design(ds, sched):
    return pd.read_csv(RESULTS / f"design_{ds}_{sched}.csv", float_precision="round_trip")


# ---- width RE bootstrap ----------------------------------------------------------------------------------------------
def width_groups(width):
    keys, idx = np.unique(np.asarray(width, float), return_inverse=True)
    return idx, len(keys)


def mom_components(e, idx, W):
    """(tau2_hat, sigma_eps2_hat, tau2_raw, m2) from standardized residuals e grouped by idx (see module docstring)."""
    e = np.asarray(e, float)
    npts = len(e)
    if W < 2 or npts <= W:
        raise ValueError("need at least 2 widths and more points than widths")
    n_g = np.bincount(idx, minlength=W).astype(float)
    mean_g = np.bincount(idx, weights=e, minlength=W) / n_g
    ebar = e.mean()
    msw = float(((e - mean_g[idx]) ** 2).sum() / (npts - W))
    msb = float((n_g * (mean_g - ebar) ** 2).sum() / (W - 1))
    n0 = (npts - (n_g ** 2).sum() / npts) / (W - 1)
    tau2_raw = max(0.0, (msb - msw) / n0)
    m2 = float((e ** 2).sum() / npts)
    scale = npts / (npts - N_PARAMS_M1)
    return tau2_raw * scale, max(1e-12, (m2 - tau2_raw) * scale), tau2_raw, m2


class ClusteredDesign:
    """Design plus width labels: the nested statistic of Design and a width random-effects parametric bootstrap."""

    def __init__(self, N, D, sd, width):
        self.design = Design(N, D, sd)
        self.idx, self.W = width_groups(width)
        if len(self.idx) != self.design.npts:
            raise ValueError("width must have one label per point")

    def components(self, y, f1):
        e = self.design._sw * (np.asarray(y, float) - f1.fitted)
        return mom_components(e, self.idx, self.W)

    def bootstrap(self, y, B, rng, independent=False, stat=None):
        """Width-RE bootstrap p (independent=True forces tau2_hat = 0, i.e. folder 19's bootstrap).
        Returns dict(T, p, detect, B, tau2_hat, sigma_eps2_hat, icc_hat, sigma_hat, fit1, fit2, T_boot)."""
        d = self.design
        T, f1, f2 = d.statistic(y) if stat is None else stat
        tau2, s2, _, _ = self.components(y, f1)
        if independent or tau2 == 0.0:
            # exactly Design.bootstrap_lrt's noise scale (the MoM split is the same number up to rounding)
            tau2, s2 = 0.0, float(f1.rss / (d.npts - N_PARAMS_M1))
        scale_e = np.sqrt(s2) / d._sw
        scale_u = np.sqrt(tau2) / d._sw
        T_boot = np.empty(B)
        for b in range(B):
            ystar = f1.fitted + scale_e * rng.standard_normal(d.npts)
            if tau2 > 0:
                ystar = ystar + scale_u * rng.standard_normal(self.W)[self.idx]
            T_boot[b] = d.statistic(ystar)[0]
        p = (1 + int((T_boot >= T - 1e-12).sum())) / (B + 1)
        return dict(T=T, p=p, detect=bool(p <= LEVEL), B=B, tau2_hat=tau2, sigma_eps2_hat=s2,
                    icc_hat=tau2 / (tau2 + s2), sigma_hat=float(np.sqrt(f1.rss / (d.npts - N_PARAMS_M1))),
                    fit1=f1, fit2=f2, T_boot=T_boot)


def fast_term_at(f1, f2, N_c):
    """Fitted M2 fast term C (N_c/1e6)^-gamma at size N_c; 0 when M2 does not improve on M1 (T = 0)."""
    if not f2.rss < f1.rss:
        return 0.0
    return float(f2.coef[3] * (N_c / 1e6) ** -f2.exps[2])


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (float(max(0.0, c - h)), float(min(1.0, c + h)))


def name_check():
    """No banned words in names of files we write (scientific term rule): 'arm', 'cell'."""
    return re.compile(r"\b(arm|arms|cell|cells)\b", re.I)
