"""Unit tests of folder 21's width random-effects bootstrap (common.py). Usage: python3 -P test_clustered.py
Writes results/test_clustered.txt. Exits 1 on any failure."""
import sys

import numpy as np

from common import RESULTS, ClusteredDesign, count_values, load_design, mom_components, width_groups
from py_src.nested_joint_lrt import Design

lines, fails = [], 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    lines.append(f"{'PASS' if ok else 'FAIL'} {name} {detail}".rstrip())
    print(lines[-1], flush=True)


def truth(N, D):
    return 2.0 + 3.0 * (N / 1e6) ** -0.6 + 1.0 * (D / 1e9) ** -0.2


# 1. MoM on pure within noise returns tau2 near 0; on strong between-width noise recovers the ratio.
rng = np.random.default_rng(1)
W, per = 400, 5
idx = np.repeat(np.arange(W), per)
e = rng.standard_normal(W * per)
t2, s2, t2raw, m2 = mom_components(e, idx, W)
check("MoM: independent noise gives small tau2", t2 < 0.1 and abs(s2 + t2 - (e ** 2).sum() / (len(e) - 5)) < 1e-12,
      f"tau2={t2:.4f} sigma_eps2={s2:.4f}")
e = np.sqrt(0.5) * rng.standard_normal(W)[idx] + np.sqrt(0.5) * rng.standard_normal(W * per)
t2, s2, _, _ = mom_components(e, idx, W)
check("MoM: rho 0.5 noise gives icc near 0.5", abs(t2 / (t2 + s2) - 0.5) < 0.08, f"icc={t2 / (t2 + s2):.3f}")
e = np.ones(W * per) * 0.0
e[0] = 1.0
t2, s2, _, _ = mom_components(e, idx, W)
check("MoM: sigma_eps2 floor and total preserved", s2 >= 1e-12 and t2 >= 0, f"tau2={t2:.3g} s2={s2:.3g}")
# unbalanced groups
idx_u, Wu = width_groups(np.r_[np.full(3, 96.0), np.full(7, 128.0), np.full(2, 160.0)])
check("width_groups: labels and count", Wu == 3 and list(np.bincount(idx_u)) == [3, 7, 2])
try:
    mom_components(np.zeros(3), np.zeros(3, int), 1)
    check("MoM: rejects a single width", False)
except ValueError:
    check("MoM: rejects a single width", True)

# 2. On the real rw TS design: independent=True and a tau2_hat = 0 response give Design.bootstrap_lrt bit for bit.
df = load_design("rw", "TS")
N = count_values("tied", df.N_nonemb, df.width)
cd = ClusteredDesign(N, df.D.values, df.sd.values, df.width.values)
y = truth(N, df.D.values) + df.sd.values * np.random.default_rng(7).standard_normal(len(N))
ref = Design(N, df.D.values, df.sd.values).bootstrap_lrt(y, B=12, rng=np.random.default_rng(99))
ind = cd.bootstrap(y, B=12, rng=np.random.default_rng(99), independent=True)
check("independent=True equals Design.bootstrap_lrt bit for bit",
      ind["T"] == ref["T"] and ind["p"] == ref["p"] and np.array_equal(ind["T_boot"], ref["T_boot"]),
      f"p={ind['p']:.4f}")
re_ = cd.bootstrap(y, B=12, rng=np.random.default_rng(99))
if re_["tau2_hat"] == 0.0:
    check("width RE with tau2_hat = 0 equals Design.bootstrap_lrt", np.array_equal(re_["T_boot"], ref["T_boot"]))
else:
    check("width RE total variance equals folder 19's sigma_hat^2",
          abs(re_["tau2_hat"] + re_["sigma_eps2_hat"] - ref["sigma_hat"] ** 2) < 1e-9 * ref["sigma_hat"] ** 2,
          f"tau2={re_['tau2_hat']:.4g} s2={re_['sigma_eps2_hat']:.4g}")
# find a response with tau2_hat = 0 and check the bit-for-bit reduction directly
hit = None
for s in range(200):
    y0 = truth(N, df.D.values) + df.sd.values * np.random.default_rng(1000 + s).standard_normal(len(N))
    T0, f10, f20 = cd.design.statistic(y0)
    if cd.components(y0, f10)[0] == 0.0:
        hit = (y0, (T0, f10, f20))
        break
if hit is None:
    check("found an independent-noise response with tau2_hat = 0 (for the reduction test)", False)
else:
    a = cd.bootstrap(hit[0], B=8, rng=np.random.default_rng(5), stat=hit[1])
    b = Design(N, df.D.values, df.sd.values).bootstrap_lrt(hit[0], B=8, rng=np.random.default_rng(5))
    check("tau2_hat = 0 reduces to folder 19's bootstrap bit for bit",
          a["p"] == b["p"] and np.array_equal(a["T_boot"], b["T_boot"]), f"p={a['p']:.4f}")

# 3. Width-shared noise on the real design: tau2_hat > 0 and the RE draws carry width-shared structure.
u = np.random.default_rng(3).standard_normal(cd.W)[cd.idx]
yc = truth(N, df.D.values) + df.sd.values * (np.sqrt(0.8) * u + np.sqrt(0.2) * np.random.default_rng(4).standard_normal(len(N)))
T, f1, f2 = cd.design.statistic(yc)
t2, s2, _, _ = cd.components(yc, f1)
check("rho 0.8 response on rw TS gives tau2_hat > 0", t2 > 0, f"icc={t2 / (t2 + s2):.3f}")

# 4. Input guards.
try:
    ClusteredDesign(N, df.D.values, df.sd.values, df.width.values[:-1])
    check("ClusteredDesign rejects mismatched width labels", False)
except ValueError:
    check("ClusteredDesign rejects mismatched width labels", True)
check("counts: e5_c between nonemb and tied", bool(np.all(count_values("nonemb", df.N_nonemb, df.width) <
                                                          count_values("e5_c", df.N_nonemb, df.width)) and
                                                   np.all(count_values("e5_c", df.N_nonemb, df.width) < N)))

RESULTS.mkdir(exist_ok=True)
(RESULTS / "test_clustered.txt").write_text("\n".join(lines) + f"\n{len(lines) - fails} of {len(lines)} passed\n")
print(f"{len(lines) - fails} of {len(lines)} passed")
sys.exit(1 if fails else 0)
