"""Experiment 23 (12-01-2026) shared code: Porian rw sweep loader, counts, bias-corrected envelope, Delta_small,
marginal decomposition, M_base / M_hparam fits and held-out RMSE.

All rules and constants below were fixed before any real-data fit was read (see README.md).
The Porian pickle is loaded only through py_src.safe_pickle.load_xz_pickle.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PORIAN = ROOT / "data" / "data_resolving_discrepancies" / "experiment_results.pickle.xz"
SEED_SIGMA = ROOT / "experiments" / "dm2_real_ladders" / "results" / "seed_sigma.csv"
RESULTS = HERE / "results"

VOCAB = 50432
C_E5 = 0.016594                      # E5 phase-1 embedding weight: N_e5 = N_nonemb + C_E5 * (2 * V * w)
WIDTHS = [96.0, 128.0, 224.0, 320.0, 480.0, 640.0, 832.0]
SMALL = [96.0, 128.0]
LARGE = [640.0, 832.0]
TINY_TRAIN = [224.0, 320.0, 480.0, 640.0, 832.0]      # tiny-end held-out: train here, predict SMALL
LARGE_TRAIN = [96.0, 128.0, 224.0, 320.0, 480.0]      # large-end held-out: train here, predict LARGE
VARIANTS = {"fixed_b64_lr3e3_b95": (64.0, 0.003, 0.95), "fixed_b128_lr3e3_b99": (128.0, 0.003, 0.99)}
COUNTS = ("N_e5", "N_nonemb", "N_tied")
B_BOOT = 2000
PRIMARY_ENV = "top3"                 # primary envelope estimator (fixed in advance); "min" is reported alongside


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def porian_counts(w, depth):
    """OpenLM SwiGLU body (same formula as dm2_real_ladders/data.py): hidden = 256 * ceil(int(8w/3) / 256)."""
    h = 256 * ((int(2 * 4 * w / 3) + 255) // 256)
    nonemb = depth * (4 * w * w + 3 * w * h)
    return float(nonemb), float(nonemb + VOCAB * w)


def load_raw():
    import sys
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from py_src.safe_pickle import load_xz_pickle
    return load_xz_pickle(PORIAN)


def _last(v):
    v = v.dropna()
    return float(v.values[-1]), float(v.index.values[-1])


def sweep_table(raw):
    """One row per rw sweep configuration: (w, bs, lr, beta2), final logged val/loss y, logged step, counts."""
    sw = raw[(raw.hparams == "sweep") & (raw.dataset == "rw")]
    rows = []
    for i, r in sw.iterrows():
        y, lstep = _last(r["val/loss"])
        ne, nt = porian_counts(r.width, r.depth)
        rows.append(dict(run=int(i), width=float(r.width), depth=float(r.depth), bs=float(r.bs), lr=float(r.lr),
                         beta2=float(r.beta2), y=y, logged_step=lstep, max_step=float(r.max_step),
                         seq_len=float(r.seq_len), N_nonemb=ne, N_tied=nt,
                         N_e5=ne + C_E5 * 2 * VOCAB * float(r.width)))
    T = pd.DataFrame(rows).sort_values(["width", "bs", "lr", "beta2"]).reset_index(drop=True)
    T["logged_tokens"] = T.logged_step * T.bs * T.seq_len
    T["maxstep_tokens"] = T.max_step * T.bs * T.seq_len
    return T


def ts_runs(raw):
    """Porian TS = tuned / short warmup / constant LR, rw; one run per width with its val/loss curve."""
    ts = raw[(raw.hparams == "tuned") & (raw.warmup == "short") & (raw.decay == "const") & (raw.dataset == "rw")]
    out = {}
    for _, r in ts.iterrows():
        v = r["val/loss"].dropna()
        out[float(r.width)] = dict(bs=float(r.bs), lr=float(r.lr), beta2=float(r.beta2), seq_len=float(r.seq_len),
                                   steps=v.index.values.astype(float), losses=v.values.astype(float))
    return out


def interp_log(x, xs, ys):
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    o = np.argsort(xs)
    xs, ys = xs[o], ys[o]
    if x < xs[0] or x > xs[-1]:
        return np.nan
    return float(np.interp(np.log(x), np.log(xs), ys))


def seed_runs(raw):
    s = raw[(raw.hparams == "seed") & (raw.dataset == "rw")]
    return pd.DataFrame([dict(width=float(r.width), seed=float(r.seed), y=_last(r["val/loss"])[0])
                         for _, r in s.iterrows()])


def seed_sd():
    """rw seed sd per width from seed_sigma.csv (7 seeds each, 96..480); 640 and 832 use the 480 sd."""
    s = pd.read_csv(SEED_SIGMA)
    s = s[s.dataset == "rw"]
    d = {float(r.width): float(r.sd) for r in s.itertuples()}
    d[640.0] = d[480.0]
    d[832.0] = d[480.0]
    return d


# ---------------- envelope, Delta_small, decomposition ----------------

def _stat(Y, kind):
    """Y (..., n) -> min or mean of the 3 smallest along the last axis."""
    if kind == "min":
        return Y.min(-1)
    return np.sort(Y, -1)[..., :3].mean(-1)


class Analysis:
    """Everything that uses only the sweep losses y (observed or synthetic) and the seed sd per width.

    Parametric bootstrap: Y* = y + sd_w * eps, B draws, one shared draw bank per call. Monte Carlo selection-bias
    correction of an order statistic theta: bias = mean_b theta(Y*_b) - theta(y); theta_corr = theta(y) - bias.
    """

    def __init__(self, T: pd.DataFrame, y: np.ndarray, sd: dict, rng, B: int = B_BOOT):
        self.T, self.y, self.B = T, np.asarray(y, float), B
        self.sdv = T.width.map(sd).values
        self.eps = rng.normal(0.0, 1.0, (B, len(T)))
        self.Ys = self.y[None, :] + self.sdv[None, :] * self.eps
        self.idx = {w: np.flatnonzero(T.width.values == w) for w in WIDTHS}

    def corrected(self, idx, kind):
        """(point estimate after bias correction, bootstrap draws after the same correction, bias)."""
        obs = float(_stat(self.y[idx], kind))
        draws = _stat(self.Ys[:, idx], kind)
        bias = float(draws.mean() - obs)
        return obs - bias, draws - bias, bias

    def envelope(self):
        out = {}
        for kind in ("min", "top3"):
            for w in WIDTHS:
                est, draws, bias = self.corrected(self.idx[w], kind)
                out[(kind, w)] = dict(raw=float(_stat(self.y[self.idx[w]], kind)), corr=est, bias=bias, draws=draws)
        return out

    def variant_index(self, name):
        bs, lr, b2 = VARIANTS[name]
        T = self.T
        res = {}
        for w in WIDTHS:
            m = np.flatnonzero((T.width.values == w) & (T.bs.values == bs) & np.isclose(T.lr.values, lr)
                               & np.isclose(T.beta2.values, b2))
            res[w] = int(m[0]) if len(m) == 1 else None
        return res

    @staticmethod
    def delta(gap_point, gap_draws):
        """Delta_small = mean over SMALL of gap - mean over LARGE of gap; returns point, lo, hi, draws."""
        p = np.mean([gap_point[w] for w in SMALL]) - np.mean([gap_point[w] for w in LARGE])
        d = np.mean([gap_draws[w] for w in SMALL], 0) - np.mean([gap_draws[w] for w in LARGE], 0)
        lo, hi = np.percentile(d, [2.5, 97.5])
        return float(p), float(lo), float(hi), d

    def delta_variant(self, name, env, kind=PRIMARY_ENV):
        vi = self.variant_index(name)
        gp = {w: self.y[vi[w]] - env[(kind, w)]["corr"] for w in WIDTHS}
        gd = {w: self.Ys[:, vi[w]] - env[(kind, w)]["draws"] for w in WIDTHS}
        return self.delta(gp, gd), gp

    def delta_external(self, Lpoint: dict, Ldraws: dict, env, kind=PRIMARY_ENV):
        gp = {w: Lpoint[w] - env[(kind, w)]["corr"] for w in WIDTHS}
        gd = {w: Ldraws[w] - env[(kind, w)]["draws"] for w in WIDTHS}
        return self.delta(gp, gd), gp

    def marginals(self, name, env, kind=PRIMARY_ENV):
        """Free one factor of the variant at a time (others held at the variant's values); gain = L_variant minus the
        bias-corrected min over that one-factor family. Factors: step/batch (bs), LR (lr), beta2. The joint gap to the
        envelope minus the three marginal gains is the interaction / remainder (marginals are not additive)."""
        bs, lr, b2 = VARIANTS[name]
        T = self.T
        vi = self.variant_index(name)
        fam = {"step_batch": lambda m: m & np.isclose(T.lr.values, lr) & np.isclose(T.beta2.values, b2),
               "lr": lambda m: m & (T.bs.values == bs) & np.isclose(T.beta2.values, b2),
               "beta2": lambda m: m & (T.bs.values == bs) & np.isclose(T.lr.values, lr)}
        rows, dl = [], {}
        for f, sel in fam.items():
            gp, gd = {}, {}
            for w in WIDTHS:
                idx = np.flatnonzero(sel(T.width.values == w))
                est, draws, _ = self.corrected(idx, "min")
                gp[w] = float(self.y[vi[w]] - est)
                gd[w] = self.Ys[:, vi[w]] - draws
                rows.append(dict(variant=name, factor=f, width=w, family_size=len(idx), gain=gp[w],
                                 lo=float(np.percentile(gd[w], 2.5)), hi=float(np.percentile(gd[w], 97.5))))
            dl[f] = self.delta(gp, gd)
        return pd.DataFrame(rows), dl


# ---------------- M_base and M_hparam ----------------

def design(T, count):
    n = T[count].values / 1e6
    return dict(ln=np.log(n), ls=np.log(T.logged_step.values / 1e4), llr=np.log(T.lr.values),
                b95=np.isclose(T.beta2.values, 0.95).astype(float))


def pred_base(p, X):
    E, A, a = p
    return E + A * np.exp(-a * X["ln"])


def pred_hparam(p, X):
    E, A, a, Cs, z, Cl, c0, c1, d95 = p
    return (E + A * np.exp(-a * X["ln"]) + Cs * np.exp(-z * X["ls"]) + Cl * (X["llr"] - c0 - c1 * X["ln"]) ** 2
            + d95 * X["b95"])


LB_BASE, UB_BASE = [0.0, 0.0, 1e-3], [10.0, 1e3, 3.0]
LB_H = [0.0, 0.0, 1e-3, 0.0, 1e-3, 0.0, -15.0, -3.0, 0.0]
UB_H = [10.0, 1e3, 3.0, 50.0, 5.0, 10.0, 3.0, 3.0, 3.0]


def _fit(fun, X, y, starts, lb, ub):
    best = None
    for s in starts:
        s = np.clip(np.asarray(s, float), np.asarray(lb) + 1e-9, np.asarray(ub) - 1e-9)
        try:
            r = least_squares(lambda p: fun(p, X) - y, s, bounds=(lb, ub), x_scale="jac", max_nfev=4000,
                              xtol=1e-12, ftol=1e-12, gtol=1e-12)
        except Exception:  # noqa: BLE001  (a failed start is skipped; at least one must succeed)
            continue
        if np.isfinite(r.cost) and (best is None or r.cost < best.cost):
            best = r
    if best is None:
        raise RuntimeError("no start converged")
    return best


def fit_base(X, y):
    starts = [[E, 3.0, a] for E in (0.5, 2.0, 3.0) for a in (0.1, 0.3, 0.8)]
    return _fit(pred_base, X, y, starts, LB_BASE, UB_BASE)


def fit_hparam(X, y, base_p=None):
    starts = []
    for E, a in ((2.0, 0.15), (1.0, 0.3), (3.0, 0.5)):
        for z in (0.3, 1.0):
            for c1 in (-0.3, 0.0):
                starts.append([E, 2.0, a, 0.1, z, 0.05, np.log(0.006), c1, 0.01])
    if base_p is not None:
        starts.append([base_p[0], base_p[1], base_p[2], 0.01, 0.5, 0.01, np.log(0.006), 0.0, 0.0])
    return _fit(pred_hparam, X, y, starts, LB_H, UB_H)


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def heldout(T, y, count, train_w, test_w):
    tr, te = T.width.isin(train_w).values, T.width.isin(test_w).values
    X = design(T, count)
    Xtr = {k: v[tr] for k, v in X.items()}
    Xte = {k: v[te] for k, v in X.items()}
    fb = fit_base(Xtr, y[tr])
    fh = fit_hparam(Xtr, y[tr], fb.x)
    rb, rh = rmse(pred_base(fb.x, Xte), y[te]), rmse(pred_hparam(fh.x, Xte), y[te])
    return dict(count=count, n_train=int(tr.sum()), n_test=int(te.sum()), rmse_base=rb, rmse_hparam=rh,
                reduction=1.0 - rh / rb, train_rmse_base=rmse(pred_base(fb.x, Xtr), y[tr]),
                train_rmse_hparam=rmse(pred_hparam(fh.x, Xtr), y[tr]),
                p_base=fb.x.tolist(), p_hparam=fh.x.tolist(), pred_hparam_test=pred_hparam(fh.x, Xte),
                pred_base_test=pred_base(fb.x, Xte))
