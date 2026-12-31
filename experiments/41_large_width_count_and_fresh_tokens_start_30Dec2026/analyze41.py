"""Apply the two registered decisions to a complete, verified set of receipts."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.stats import binom, binomtest, norm

from design41 import DEPTHS, FILES, SEEDS, TRAINER, fingerprints, spec, windows

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from py_src.two_term_lrt import N_REF, fit_batch, fit_chunked, lrt_stat

DRAWS = 3999
BENCHMARK = .05 / 40
MARGIN = .030
LARGE = DEPTHS[-4:]


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def load(raw):
    """Never silently drop, duplicate or substitute a run."""
    checks = json.loads((raw / "sanity_0.json").read_text())
    require(checks["shifted"] is True and checks["split_hashes"] == FILES and
            checks["trainer"] == TRAINER and abs(checks["uniform"]-math.log(8192)) < 1e-5 and
            abs(checks["initial"]-checks["uniform"]) < 2 and
            abs(checks["manual"]-checks["initial"]) < 1e-5 and
            0 < checks["after32"] < checks["initial"], "sanity checks failed")
    expected = {f"d{d:02}_s{s}.json": spec(d, s) for d in DEPTHS for s in SEEDS}
    found = {p.name for p in raw.glob("*.json") if not p.name.startswith("sanity_")}
    require(found == set(expected), f"missing or unexpected records: {sorted(found ^ expected.keys())}")
    fresh, repeat = [], []
    for name, cfg in expected.items():
        row = json.loads((raw / name).read_text())
        require(row["config"] == cfg and row["windows"] == fingerprints(windows(cfg)), name)
        require(abs(row["scale"]-1.2042118904986452) < 1e-12 and row["seconds"] > 0, name)
        scores = row["scores"]
        big = cfg["depth"] in LARGE
        require(set(scores) == ({"fresh", "repeat"} if big else {"fresh"}), name)
        require(all(math.isfinite(x) and x > 0 for x in scores.values()), name)
        fresh.append(scores["fresh"])
        if big:
            repeat.append(scores["repeat"])
    return np.reshape(fresh, (10, 4)), np.reshape(repeat, (4, 4))


def statistics(n, y):
    one, two = fit_chunked(n, y)
    require(np.isfinite(one["rss"]).all() and np.isfinite(two["rss"]).all(), "undefined fit")
    return lrt_stat(len(n), one["rss"], two["rss"]), one


def tail(samples, observed):
    k = int(np.count_nonzero(samples >= observed-1e-12))
    bounds = binomtest(k, len(samples)).proportion_ci(.95, method="exact")
    return dict(exceedances=k, p=(k+1)/(len(samples)+1), mc_ci95=list(bounds))


def paired(n0, n1, y):
    t0, one = statistics(n0, y[None, :])
    t1, _ = statistics(n1, y[None, :])
    mu = one["E"] + one["a"]*n0**(-one["alpha"])
    sigma = float(np.sqrt(one["rss"][0]/(len(y)-3)))
    require(sigma > 0, "zero null variance")
    sims = mu + sigma*np.random.default_rng(41000123).normal(size=(DRAWS, len(y)))
    b0, _ = statistics(n0, sims)
    b1, _ = statistics(n1, sims)
    delta = float(t1[0]-t0[0])
    return dict(T0=float(t0[0]), T1=float(t1[0]), delta=delta, sigma=sigma,
                B=DRAWS, control=tail(b0, t0[0]), contrast=tail(b1-b0, delta))


def sign_tail(values):
    """Enumerate signed sums without allocating a signs-by-pairs matrix."""
    sums = np.zeros(1)
    for v in values:
        sums = np.concatenate((sums+v, sums-v))
    k = int((sums >= sum(values)-1e-12).sum())
    return dict(exceedances=k, p=k/len(sums))


def freshness(d):
    require(d.shape == (4, 4) and np.isfinite(d).all(), "expected four widths by four starts")
    lo = sign_tail(d.ravel()+MARGIN)
    hi = sign_tail(MARGIN-d.ravel())
    idx = np.random.default_rng(41000124).integers(0, 4, size=(9999, 4, 4))
    replicates = d[np.arange(4)[:, None], idx].mean(axis=(1, 2))
    return dict(n=d.size, patterns=2**d.size, mean=float(d.mean()),
                ci95=np.quantile(replicates, [.025, .975]).tolist(),
                width_means=d.mean(axis=1).tolist(), differences=d.tolist(),
                lower=lo, upper=hi, p=max(lo["p"], hi["p"]))


def predict(n, small):
    """Pass only the six training means to the fitter."""
    require(len(small) == 6 and len(n) == 10, "wrong split")
    one, _ = fit_batch(n[:6], small[None, :])
    if not np.isfinite(one["rss"][0]):
        return None
    return one["E"] + one["a"]*n[6:]**(-one["alpha"])


def forecast(n0, n1, y):
    result = {}
    for name, n in (("body", n0), ("full", n1)):
        pred = predict(n, y[:6])
        if pred is None:
            result[name] = None
            continue
        err = pred-y[6:]
        result[name] = dict(pred=pred.tolist(), error=err.tolist(),
                            rmse=float(np.sqrt(np.mean(err**2))))
    if result["full"] and result["body"] and result["body"]["rmse"] > 0:
        result["ratio"] = result["full"]["rmse"]/result["body"]["rmse"]
    return result


def decisions(a, b):
    # Exactly two hypotheses. The control is a prerequisite, never an extra win.
    pa, pb = (a["contrast"]["p"] if a is not None else 1.), (b["p"] if b is not None else 1.)
    adj = [min(1., max(p, 2*min(pa, pb))) for p in (pa, pb)]
    test_a = a is not None and a["delta"] > 0 and a["control"]["p"] >= .05
    test_b = b is not None and all(abs(v) < MARGIN for v in b["width_means"])
    def label(data, gate, p, q):
        if data is None:
            return "unresolved"
        return "supported" if gate and p < BENCHMARK and q < .05 else "not supported"
    labels = [label(a, test_a, pa, adj[0]), label(b, test_b, pb, adj[1])]
    return dict(holm=adj, H41a=labels[0], H41b=labels[1], joint=labels == ["supported"]*2)


def analyze(raw):
    fresh, repeat = load(raw)
    y = fresh.mean(axis=1)
    ladder = [dict(width=64*d, body=spec(d, 0)["body"], full=spec(d, 0)["body"]+16384*64*d,
                   tokens=spec(d, 0)["tokens"], fresh_mean=float(x.mean()),
                   fresh_sd=float(x.std(ddof=1))) for d, x in zip(DEPTHS, fresh)]
    n0, n1 = [np.array([row[key] for row in ladder])/N_REF for key in ("body", "full")]
    sensitivity = dict(p_at_00025=float(binom.cdf(3, DRAWS, .00025)),
                       p_at_00125=float(binom.cdf(3, DRAWS, .00125)),
                       inside_probability=float((2*norm.cdf(MARGIN/.010)-1)**16))
    try:
        a = paired(n0, n1, y)
    except ValueError as exc:
        if str(exc) not in ("undefined fit", "zero null variance"):
            raise
        a = None
    b = freshness(fresh[-4:] - repeat)
    return dict(prereg="b0276e4", starts=fresh.size, endpoints=fresh.size+repeat.size,
                ladder=ladder, counting=a, freshness=b, decision=decisions(a, b),
                forecast=forecast(n0, n1, y), sensitivity=sensitivity)


def verify_summary(saved, replay):
    """Only SciPy's binomial interval inversion gets a rounding tolerance."""
    if replay["counting"] is None or saved.get("counting") is None:
        require(saved == replay, "summary differs from recomputation")
        return
    # Avoid mutating either the reference file or the caller's in-memory data.
    normalized = json.loads(json.dumps(saved))
    for name in ("control", "contrast"):
        observed = normalized["counting"][name]
        expected = replay["counting"][name]["mc_ci95"]
        require(len(observed["mc_ci95"]) == 2 and all(
            math.isclose(x, y, rel_tol=0., abs_tol=1e-12)
            for x, y in zip(observed["mc_ci95"], expected, strict=True)
        ), "binomial interval differs from recomputation")
        observed["mc_ci95"] = expected
    require(normalized == replay, "summary differs from recomputation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="recompute without modifying the saved result")
    args = parser.parse_args()
    summary = analyze(HERE/"raw")
    path = HERE/"out"/"summary.json"
    if args.check:
        verify_summary(json.loads(path.read_text()), summary)
    else:
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(summary["decision"])
