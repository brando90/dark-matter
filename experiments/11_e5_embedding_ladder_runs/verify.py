"""Positive and null control for analyze.py, plus a smoke test on the exploratory real rows (2026-11-30).

    python verify.py [--nboot 40] [--workers 4] [--out verify_out]

Positive control: a synthetic ladder with known c = 0.4 and a known fast second term (make_fake_runs.py): analyze.py must
put the true c inside M2's 95% profile set and detect the second term (Wald z > 2 and dBIC > 2; the bootstrap z is reported).
Null control: the same ladder with no second term: P2 must fail (not [Wald z > 2 and dBIC > 2 and bootstrap z > 2]).
Smoke: the exploratory A4000 rows in ../dm4_embedding_ladder/results_at1493_w224 (18 runs, 90 evals; EXPLORATORY, run after
Amendment 2; the other exploratory folders use run<idx>_result.json files, which the result.json loader does not read) must load, and T0 / gates must run on them. Exit 1 on any failure.
"""
import argparse, json, os, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze as A  # noqa: E402


def run_fake(out, B, nboot, workers):
    d = os.path.join(out, "fake_B%g" % B)
    subprocess.run([sys.executable, os.path.join(HERE, "make_fake_runs.py"), "--out", d, "--c", "0.4", "--B", str(B)], check=True)
    rows = A.load_runs([d])
    return A.analyse(rows, nboot, workers)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--nboot", type=int, default=40)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(HERE, "verify_out"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ok, lines = True, []

    pos = run_fake(a.out, 3.0, a.nboot, a.workers)["primary"]
    f = pos["fit"]
    inset = any(lo <= 0.4 <= hi for lo, hi, _ in f["M2"]["set"])
    det = f["M2"]["z_wald"] > 2 and f["dbic"] > 2
    lines.append(f"positive control (c=0.4, B=3.0): M2 c={f['M2']['c']:.3f}, set {A.fmt_set(f['M2']['set'])}, true c in set: {inset}; "
                 f"Wald z={f['M2']['z_wald']:.2f}, dBIC={f['dbic']:.2f}, bootstrap z={pos['bootstrap']['z'] if pos['bootstrap'] else None}; "
                 f"M1 c={f['M1']['c']:.3f}")
    ok &= inset and det

    nul = run_fake(a.out, 0.0, a.nboot, a.workers)["primary"]
    g = nul["fit"]
    zb = nul["bootstrap"]["z"] if nul["bootstrap"] else 0.0
    p2 = g["M2"]["z_wald"] > 2 and g["dbic"] > 2 and zb > 2
    inset0 = any(lo <= 0.4 <= hi for lo, hi, _ in g["M1"]["set"])
    lines.append(f"null control (c=0.4, B=0): M2 B={g['M2']['B']:.4g}, Wald z={g['M2']['z_wald']:.2f}, dBIC={g['dbic']:.2f}, "
                 f"bootstrap z={zb:.2f}, P2 passes: {p2}; M1 c={g['M1']['c']:.3f}, set {A.fmt_set(g['M1']['set'])}, true c in M1 set: {inset0}")
    ok &= (not p2) and inset0

    base = os.path.join(HERE, "..", "dm4_embedding_ladder")
    dirs = [os.path.join(base, d) for d in ("results_at1493_w224",)]
    rows = A.load_runs([d for d in dirs if os.path.isdir(d)])
    n_run = len({r["path"] for r in rows})
    sm = A.analyse(rows, 0, 1)
    lines.append(f"smoke on exploratory rows: {len(rows)} evals from {n_run} runs loaded; T0 rows {len(sm['T0'])}; "
                 f"gates {sorted(sm['gates'])}; primary {'fit' if 'fit' in sm['primary'] else sm['primary'].get('error')}")
    ok &= len(rows) > 0
    lines.append("RESULT: " + ("PASS" if ok else "FAIL"))
    open(os.path.join(a.out, "verify.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
