"""Experiment 22 (12-01-2026): the three nested parametric-bootstrap likelihood-ratio tests and the synthetic data.

Every test: T = npts ln(RSS_null / RSS_alt) (RSS_alt clipped at RSS_null, so T >= 0); bootstrap draws
y* = fitted null + N(0, sd^2) with sd = sqrt(RSS_null / (npts - k_null)); each draw refitted by both models with the
same start rules; p = (1 + #{T* >= T}) / (B + 1); "reject" iff p <= 0.05. dBIC = BIC(null) - BIC(alt) (> 0 favours
the alternative). Independent Gaussian noise across points is assumed (see results.md for what that ignores).
"""
import numpy as np

import common as C

ALPHA = 0.05


def _T(v0, v1, n):
    return float(n * np.log(v0 / min(v1, v0)))


# ---------------------------------------------------------------- per-width c_w vs shared c, one slice (30 points)

def lrt_width(P, y, B, seed):
    n = len(y)
    v0, th0, co0 = C.m1_shared(P, y)
    v1, th1, co1 = C.m1_perwidth(P, y, th0)
    T = _T(v0, v1, n)
    fitted = C.width_pred(P, th0, co0)
    sd = float(np.sqrt(v0 / (n - 6)))
    rng = np.random.default_rng(seed)
    Tb = []
    for _ in range(B):
        yb = fitted + rng.normal(0, sd, n)
        u0, t0, _ = C.m1_shared(P, yb, starts=[tuple(th0), (th0[0], 0.0), (th0[0], 0.5)])
        u1, _, _ = C.m1_perwidth(P, yb, t0)
        Tb.append(_T(u0, u1, n))
    p, nb = C.pvalue(T, Tb)
    return dict(test="width", slice=P["name"], npts=n, k_null=6, k_alt=10, rss_null=v0, rss_alt=min(v1, v0), T=T, p=p,
                n_boot=nb, reject=bool(p <= ALPHA), dBIC=float(C.bic(v0, n, 6) - C.bic(min(v1, v0), n, 10)),
                null=dict(alpha=float(th0[0]), c=float(th0[1]), E=co0[:3].tolist(), A=float(co0[3])),
                alt=dict(alpha=float(th1[0]), c_w=dict(zip(C.WIDTHS, map(float, th1[1:]))), E=co1[:3].tolist(),
                         A=float(co1[3])), sd_boot=sd)


# ---------------------------------------------------------------- per-budget c_r vs shared c, R stacked slices

def lrt_budget(Ps, ys, B, seed):
    R = len(Ps)
    n = sum(len(y) for y in ys)
    k0, k1 = 5 * R + 1, 6 * R
    v0, th0, fit0 = C.budget_shared(Ps, ys)
    v1, fits1 = C.budget_perslice(Ps, ys, th0)
    T = _T(v0, v1, n)
    sd = float(np.sqrt(v0 / (n - k0)))
    rng = np.random.default_rng(seed)
    Tb = []
    for _ in range(B):
        yb = [f + rng.normal(0, sd, len(f)) for f in fit0]
        st = [list(th0), list(th0[:R]) + [0.0], list(th0[:R]) + [0.5]]
        u0, t0, _ = C.budget_shared(Ps, yb, starts=st)
        u1, _ = C.budget_perslice(Ps, yb, t0)
        Tb.append(_T(u0, u1, n))
    p, nb = C.pvalue(T, Tb)
    return dict(test="budget", slices=[P["name"] for P in Ps], npts=n, k_null=k0, k_alt=k1, rss_null=v0,
                rss_alt=min(v1, v0), T=T, p=p, n_boot=nb, reject=bool(p <= ALPHA),
                dBIC=float(C.bic(v0, n, k0) - C.bic(min(v1, v0), n, k1)),
                null=dict(c=float(th0[R]), alpha=dict(zip([P["name"] for P in Ps], map(float, th0[:R])))),
                alt=dict(c_r={P["name"]: float(f[0][1]) for P, f in zip(Ps, fits1)},
                         alpha_r={P["name"]: float(f[0][0]) for P, f in zip(Ps, fits1)}), sd_boot=sd)


# ---------------------------------------------------------------- joint M1_joint vs M2_joint on the 90 cool points

def lrt_joint(J, y, B, seed, c=C.C_JOINT):
    """c a float: fixed (primary); c None: c re-profiled in both models (secondary)."""
    n = len(y)
    fixed = c is not None
    k0, k1 = (7, 9) if fixed else (8, 10)
    v0, th0, co0 = C.joint_m1(J, y, c)
    v1, th1, co1 = C.joint_m2(J, y, th0, c)
    T = _T(v0, v1, n)
    cc = c if fixed else th0[2]
    fitted = C.joint_design(J, th0[:2], cc, False) @ co0
    sd = float(np.sqrt(v0 / (n - k0)))
    rng = np.random.default_rng(seed)
    if fixed:
        st = [tuple(th0), (0.2, 0.3), (0.5, 0.8)]
    else:
        st = [tuple(th0), (0.2, 0.3, th0[2]), (0.5, 0.8, 0.1)]
    Tb = []
    for _ in range(B):
        yb = fitted + rng.normal(0, sd, n)
        u0, t0, _ = C.joint_m1(J, yb, c, starts=st)
        u1, _, _ = C.joint_m2(J, yb, t0, c)
        Tb.append(_T(u0, u1, n))
    p, nb = C.pvalue(T, Tb)
    nc = C.n_of(cc if fixed else th1[3], J["ne"], J["emb"])
    g = th1[0] + C.GAP + th1[2]
    fast = co1[5] * nc ** -g
    w128 = J["w"] == 0
    out = dict(test="joint", c_mode="fixed" if fixed else "re-profiled", npts=n, k_null=k0, k_alt=k1, rss_null=v0,
               rss_alt=min(v1, v0), T=T, p=p, n_boot=nb, reject=bool(p <= ALPHA),
               dBIC=float(C.bic(v0, n, k0) - C.bic(min(v1, v0), n, k1)),
               null=dict(alpha=float(th0[0]), beta=float(th0[1]), E=co0[:3].tolist(), A=float(co0[3]), B=float(co0[4]),
                         c=float(cc)),
               alt=dict(alpha=float(th1[0]), beta=float(th1[1]), gamma=float(g), E=co1[:3].tolist(), A=float(co1[3]),
                        B=float(co1[4]), C=float(co1[5]), c=float(cc if fixed else th1[3]),
                        fast_term_mean_w128=float(fast[w128].mean()), fast_term_mean_w320=float(fast[J["w"] == 4].mean())),
               sd_boot=sd)
    return out


# ---------------------------------------------------------------- synthetic data

SD_SEED = 0.006
C_CONST = 0.016
C_WIDTH = [0.20, 0.12, 0.05, 0.02, 0.00]
TPP_DRIFT = {2.5: -0.08, 5: -0.08 + 0.1 / 3, 10: -0.08 + 0.2 / 3, 20: 0.02}   # linear in log2(tpp) between the endpoints
PLANT_GAMMA = 1.4                                                               # folder 19's planted fast exponent
PLANT_SIZE = 0.15


def slice_tpp(name):
    return float(name.split("@")[1])


def base_laws(evals):
    """Per slice: M1 at c = 0.016 fitted on the real slice (E_g, A, alpha) -- the synthetic truth's law."""
    out = {}
    for nm in C.SLICES:
        P = C.slice_points(evals, nm)
        f = C.fit1g(C.n_of(C_CONST, P["ne"], P["emb"]), P["grp"], 3, P["y"])
        out[nm] = dict(E=f["E"].tolist(), A=f["a"], alpha=f["alpha"])
    return out


def synth_phase1(Pd, laws, mode, rng):
    """mode in {'null', 'width', 'budget'} -> dict slice -> synthetic y (seed means for const, seed 0 for cool)."""
    ys = {}
    for nm in C.SLICES:
        P, L = Pd[nm], laws[nm]
        if mode == "null":
            c = np.full(len(P["ne"]), C_CONST)
        elif mode == "width":
            c = np.array(C_WIDTH)[P["w"]]
        else:
            c = np.full(len(P["ne"]), TPP_DRIFT[slice_tpp(nm)])
        truth = np.array(L["E"])[P["grp"]] + L["A"] * C.n_of(c, P["ne"], P["emb"]) ** -L["alpha"]
        k = 3 if nm.startswith("const") else 1
        ys[nm] = truth + rng.normal(0, SD_SEED, (k, len(truth))).mean(0)
    return ys


def joint_truth(J, evals_fit):
    """M1_joint at c = 0.016594 fitted on the real 90 cool points; planted term scale C so its mean over the six w128
    configurations is 0.15 nats."""
    v0, th0, co0 = evals_fit
    null = C.joint_design(J, th0[:2], C.C_JOINT, False) @ co0
    nc = C.n_of(C.C_JOINT, J["ne"], J["emb"])
    w128 = J["w"] == 0
    scale = PLANT_SIZE / float((nc[w128] ** -PLANT_GAMMA).mean())
    return null, scale * nc ** -PLANT_GAMMA, dict(alpha=float(th0[0]), beta=float(th0[1]), E=co0[:3].tolist(),
                                                  A=float(co0[3]), B=float(co0[4]), plant_C=scale)
