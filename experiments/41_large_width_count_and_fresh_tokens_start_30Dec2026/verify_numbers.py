"""Check the saved result against the raw grid and independent arithmetic."""
import hashlib
import itertools
import math
import json
from pathlib import Path
import statistics
import sys

import numpy as np

import analyze41 as exp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from py_src.two_term_lrt import fit_one_and_two_term


def equal(actual, target):
    np.testing.assert_allclose(actual, target, rtol=1e-10, atol=1e-12)


def verify():
    result = json.loads((HERE/"out/summary.json").read_text())
    sources = json.loads((HERE/"out/training_sources.json").read_text())
    assert sources["commit"] == "97953dfafc1f3d424e76fd13384a4d4b875b5308"
    assert sources["sha256"] == {
        name: hashlib.sha256((HERE/name).read_bytes()).hexdigest()
        for name in ("train41.py", "design41.py", "launch.sh")
    }
    raw = HERE/"raw"
    # Full deterministic replay checks both null tails and all random draws.
    exp.verify_summary(result, exp.analyze(raw))
    manifest = json.loads((HERE/"out/sha256.json").read_text())
    assert manifest == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in raw.glob("*.json")}
    assert len(manifest) == 41
    means, diffs, body, full = [], [], [], []
    for row, w in zip(result["ladder"], [256, 320, 384, 448, 576, 704, 896, 960, 1024, 1088], strict=True):
        d = w//64
        group = [json.loads((raw/f"d{d:02}_s{s}.json").read_text()) for s in range(4)]
        body.append(d*(4*w*w + 3*w*3*w))
        full.append(body[-1] + 2*8192*w)
        assert (row["width"], row["body"], row["full"]) == (w, body[-1], full[-1])
        ys = [z["scores"]["fresh"] for z in group]
        means.append(statistics.mean(ys))
        equal(row["fresh_mean"], means[-1])
        equal(row["fresh_sd"], statistics.stdev(ys))
        if body[-1] > 113541120:
            diffs.append([y-z["scores"]["repeat"] for y, z in zip(ys, group)])
    assert len(means)*4 == result["starts"] == 40 and 40+len(diffs)*4 == result["endpoints"] == 56
    lines = (HERE/"out/training.txt").read_text().splitlines()
    assert len(lines) == 83 and lines[0].startswith("sanity OK ") and lines[-1].split(",")[1].strip() == "0 MiB"
    cells = set()
    for start, end in zip(lines[1:-2:2], lines[2:-2:2], strict=True):
        kind, cell, seconds, peak = end.split()
        assert kind == "saved" and start == "begin " + cell and cell not in cells
        cells.add(cell)
        receipt = json.loads((raw/f"{cell}.json").read_text())
        assert round(receipt["seconds"], 2) == float(seconds) and receipt["peak_bytes"] == int(peak)
    print("PASS 40 starts, 56 endpoints, all stream hashes, full replay")
    b = result["freshness"]
    equal(diffs, b["differences"])
    equal(list(map(statistics.mean, diffs)), b["width_means"])
    x = np.ravel(diffs)
    equal(statistics.mean(x), b["mean"])
    signs = np.array(list(itertools.product([-1, 1], repeat=16)))
    for key, shifted in (("lower", x+.030), ("upper", .030-x)):
        k = int((signs @ shifted >= shifted.sum()-1e-12).sum())
        assert b[key] == {"exceedances": k, "p": k/65536}
    assert b["p"] == max(b["lower"]["p"], b["upper"]["p"])
    print("PASS independent enumeration of both 65,536-pattern tails")
    a = result["counting"]
    if a:
        for key, n in (("T0", body), ("T1", full)):
            one, two = fit_one_and_two_term(np.array(n, float), np.array(means))
            # Same optimizer, separate residual and LR calculation in raw units.
            rss1 = math.fsum((y - one.E - one.A*x**(-one.alpha))**2
                             for x, y in zip(n, means, strict=True))
            rss2 = math.fsum((y - two.E - two.A*x**(-two.alpha) - two.B*x**(-two.beta))**2
                             for x, y in zip(n, means, strict=True))
            equal([rss1, rss2], [one.rss, two.rss])
            equal(len(n)*math.log(rss1/rss2), a[key])
        equal(a["T1"]-a["T0"], a["delta"])
        for test in ("contrast", "control"):
            assert a[test]["p"] == (1+a[test]["exceedances"])/4000
        p = np.array([a["contrast"]["p"], b["p"]])
        order = np.argsort(p)
        q = np.minimum(np.maximum.accumulate(p[order]*[2, 1]), 1)
        equal(np.array(result["decision"]["holm"])[order], q)
        print("PASS raw-unit likelihood ratios and two-test Holm family")
    for name in ("full", "body"):
        r = result["forecast"][name]
        if r:
            errors = [u-v for u, v in zip(r["pred"], means[6:], strict=True)]
            equal(errors, r["error"])
            equal(statistics.mean(e**2 for e in errors)**.5, r["rmse"])
    print("PASS signed errors and four-width root mean square errors")


if __name__ == "__main__":
    verify()
