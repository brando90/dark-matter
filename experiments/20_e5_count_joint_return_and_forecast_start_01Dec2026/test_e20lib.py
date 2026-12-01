"""Checks of e20lib before any scored fit (12-01-2026). python3 -P test_e20lib.py > results/test_e20lib.txt; exit 0 = pass.

1. Run-cloud sizes: BC 100 runs / 16 widths per dataset (99 with D/N_tied >= 1), TS 65 points / 16 widths, Chinchilla
   234 runs / 43 architectures / 9 under 200M reported with 37 runs.
2. TS clouds equal folder 19's design_{rw,owt2}.csv (N_tied, D, y) to 1e-12 relative.
3. The fitter recovers a noiseless planted law on the real rw_bc (N_e5, D) grid (relative parameter error < 1e-4 and
   in-sample RMSE < 1e-8) and on the Chinchilla grid.
4. Counts: e5_c on Porian equals N_nonemb + 0.016594 * 2 * 50432 * width; tied equals DM-2's N_total.
"""
import sys

import numpy as np
import pandas as pd

import e20lib as L

fails = 0


def check(name, ok, detail=""):
    global fails
    print(("PASS " if ok else "FAIL ") + name + (f" ({detail})" if detail else ""))
    fails += 0 if ok else 1


for ds in ("rw", "owt2"):
    bc = L.load_cloud(f"porian_{ds}_bc")
    bc99 = L.load_cloud(f"porian_{ds}_bc99")
    ts = L.load_cloud(f"porian_{ds}_ts")
    check(f"{ds} bc 100 runs, 16 widths", len(bc) == 100 and bc.width.nunique() == 16, f"{len(bc)}, {bc.width.nunique()}")
    check(f"{ds} bc99 99 runs", len(bc99) == 99, f"{len(bc99)}, widths {bc99.width.nunique()}")
    check(f"{ds} ts 65 points, 16 widths", len(ts) == 65 and ts.width.nunique() == 16, f"{len(ts)}, {ts.width.nunique()}")
    ref = pd.read_csv(L.F19 / "results" / f"design_{ds}.csv").sort_values(["N_tied", "D"]).reset_index(drop=True)
    rel = max(np.max(np.abs(ts[c].values - ref[c].values) / np.abs(ref[c].values)) for c in ("N_tied", "D", "y"))
    check(f"{ds} ts equals folder 19 design", len(ref) == len(ts) and rel < 1e-12, f"max rel diff {rel:.3e}")
    e5 = L.count(bc, "e5_c", False)
    want = bc.N_nonemb.values + 0.016594 * 2 * 50432 * bc.width.values
    check(f"{ds} e5_c count", np.allclose(e5, want, rtol=0, atol=1e-6))
    check(f"{ds} tied count = N_nonemb + V w", np.allclose(L.count(bc, "tied", False), bc.N_tied.values, rtol=1e-15))

ch = L.load_cloud("chinchilla_clean234")
small = ch[ch.N_reported < 200e6]
check("chinchilla 234 runs / 43 archs", len(ch) == 234 and ch.size_id.nunique() == 43, f"{len(ch)}, {ch.size_id.nunique()}")
check("chinchilla 9 archs < 200M with 37 runs", small.size_id.nunique() == 9 and len(small) == 37,
      f"{small.size_id.nunique()}, {len(small)}")

truth = np.array([1.8, 2.5, 0.35, 0.6, 0.3])
for name, df, chin in (("porian_rw_bc", L.load_cloud("porian_rw_bc"), False), ("chinchilla", ch, True)):
    N = L.count(df, "e5_c", chin)
    y = L.predict(truth, N, df.D.values)
    f = L.fit_joint(N, df.D.values, y)
    err = np.max(np.abs(L.params(f) - truth) / truth)
    check(f"noiseless recovery on {name}", err < 1e-4 and f["rmse_in"] < 1e-8, f"max rel err {err:.2e}, rmse {f['rmse_in']:.2e}")

print("ALL PASS" if fails == 0 else f"{fails} FAIL")
sys.exit(1 if fails else 0)
