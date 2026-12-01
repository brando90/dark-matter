"""Experiment 22 (12-01-2026): recovery checks of the check-1 profile and of the descriptive c_tie estimator on
synthetic data on the real design (no real loss enters the responses; the law per slice is M1 fitted at c = 0.016).

    OPENBLAS_NUM_THREADS=1 python verify_estimators.py      -> results/estimator_checks.json
"""
import copy
import json
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402

import common as C  # noqa: E402
import lrt  # noqa: E402
import real  # noqa: E402


def main():
    ev = C.load_evals()
    Pd = {nm: C.slice_points(ev, nm) for nm in C.SLICES}
    laws = lrt.base_laws(ev)
    out = dict(check1={}, c_tie={})
    for mode in ("null", "budget", "width"):
        rng = np.random.default_rng([20261201, 9, ["null", "budget", "width"].index(mode)])
        ys = lrt.synth_phase1(Pd, laws, mode, rng)
        S = {}
        for nm in C.SLICES:
            P = copy.deepcopy(Pd[nm])
            P["y"] = ys[nm]
            S[nm] = P
        c1 = real.check1(S, write=False)
        out["check1"][mode] = {k: dict(c=v["c"], set_lo=v["set_lo"], set_hi=v["set_hi"], pass_=v["pass_"])
                               for k, v in c1.items()}
    for c_true in (0.0, 0.016, 0.1):
        rng = np.random.default_rng([20261201, 10, int(c_true * 1000)])
        S = {}
        for nm in C.SLICES:
            P, L = copy.deepcopy(Pd[nm]), laws[nm]
            truth = np.array(L["E"])[P["grp"]] + L["A"] * C.n_of(c_true, P["ne"], P["emb"]) ** -L["alpha"]
            P["seeds"] = [{s: truth[i] + rng.normal(0, 1e-4) for s in P["seeds"][i]} for i in range(len(truth))]
            P["y"] = np.array([np.mean(list(d.values())) for d in P["seeds"]])
            S[nm] = P
        ct, _ = real.c_tie(S, real.t0_table(S))
        out["c_tie"][str(c_true)] = [dict(slice=r["slice"], V=r["V"], c_tie=r["c_tie"]) for r in ct]
    with open(C.RESULTS / "estimator_checks.json", "w") as fh:
        json.dump(out, fh, indent=1)
    for k, v in out["c_tie"].items():
        vals = [r["c_tie"] for r in v]
        print(f"c_tie true {k}: recovered {min(vals):.4f} .. {max(vals):.4f}")
    for k, v in out["check1"].items():
        print(k, {s: round(x["c"], 4) for s, x in v.items()})


if __name__ == "__main__":
    main()
