"""AT-3922 (2026-12-07, ub9sc, Claude Code claude-sonnet-5-5): checks of analyze.py's NNLS solver: scipy NNLS vs support enumeration on 500 random (alpha, beta) grid points, RSS at the QA witness (0.02403705), and the primary fit.
Run from this folder: python3 check_nnls_solver.py ."""
import sys, time, numpy as np
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else ".")
DIR = sys.argv[1] if len(sys.argv) > 1 else "."
import analyze as A
rng = np.random.default_rng(1)
rows = A.load_runs([DIR + "/raw/phase1", DIR + "/raw/phase2"])
P = A.points(A.cell_table(rows, "const")); vs, gx = A.groups(P["grp"]); G = len(vs); y = P["y"]
n = A.n_of(0.0384898994, P["ne"], P["emb"])
al = rng.uniform(0.02, 1.5, 500); be = al + rng.uniform(0.02, 3.0, 500)
X = A._design(n, gx, G, al, be)
c1, r1 = A._nnls_batched(X, y); c2, r2 = A._nnls_enum(X, y)
print("unconstrained solution has a negative coefficient at", int((A.F._solve(X, y)[0] < 0).any(1).sum()), "of 500 random grid points")
print("min coef", c1.min(), "max |RSS scipy - RSS enumeration|", np.abs(r1 - r2).max())
al0 = 0.0745049659
print("RSS at the QA witness (alpha 0.0745, delta 4):", A._prof(n, gx, G, y, al0, al0 + 3.999999)[1], "QA witness 0.02403705")
t = time.time(); f = A.fit_full(P); print("fit_full primary", round(time.time() - t, 1), "s")
print("M1 c", f["M1"]["c"], "rss", f["M1"]["rss"], "set", f["M1"]["set"])
print("M2 c", f["M2"]["c"], "rss", f["M2"]["rss"], "B", f["M2"]["B"], "alpha", f["M2"]["alpha"], "beta", f["M2"]["beta"], "z", f["M2"]["z_wald"], "set", f["M2"]["set"], "E", f["M2"]["E"])
print("dbic", f["dbic"])
