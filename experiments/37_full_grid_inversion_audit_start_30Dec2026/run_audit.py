"""Execute the frozen full-grid numerical inversion audit; never rewrite old results."""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP32 = ROOT / "experiments/32_unanchored_test_inversion_equivalence_start_27Dec2026"
EXP26 = ROOT / "experiments/26_scale_robust_lrt_phase2_cross_corpus_and_rl_h6_start_25Dec2026"
EXP35 = ROOT / "experiments/35_deconfounded_matched_dn_const_steps_ladder_start_28Dec2026"
sys.path[:0] = [str(ROOT), str(EXP32), str(EXP26)]
from run_exp32 import test_h0_joint, invert_test_upper_bound
from part_b_crosscorpus import load_porian_ts, PORIAN
from py_src.safe_pickle import load_xz_pickle

OUT = HERE / "out"
GRID = [k / 100 for k in range(51)]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_inputs():
    raw = load_xz_pickle(PORIAN)
    cases = []
    for name in ("rw", "owt2"):
        df = load_porian_ts(raw, name)
        cases.append(dict(name="porian_" + name, N=df.N_nonemb.to_numpy(float),
                          D=df.D.to_numpy(float), y=df.y.to_numpy(float),
                          clusters=df.width.to_numpy(int)))
    records = [json.loads(p.read_text()) for p in sorted((EXP35 / "raw").glob("*/result.json"))]
    assert len(records) == 40
    cells = []
    for width in sorted({d["job"]["w"] for d in records}):
        group = [d for d in records if d["job"]["w"] == width]
        assert len(group) == 5
        for budget in (12, 24, 36):
            counts = {d["counts"]["N_nonemb"] for d in group}
            tokens = {d[f"D_r{budget}"] for d in group}
            assert len(counts) == len(tokens) == 1
            cells.append((counts.pop(), tokens.pop(), np.mean([d["evals"][f"r{budget}_cool"] for d in group]), width))
    a = np.array(cells)
    cases.append(dict(name="exp35_joint_means", N=a[:, 0], D=a[:, 1], y=a[:, 2], clusters=a[:, 3].astype(int)))
    assert len(cases) == 3 and len(cells) == 24
    return cases


def evaluate(task):
    case_idx, case, k = task
    started = time.monotonic()
    result = test_h0_joint(case["N"], case["D"], case["y"], clusters=case["clusters"],
                           delta=0.67, delta0=GRID[k], B=199,
                           seed=2026123001 + case_idx, E_min=1.0)
    return dict(case=case["name"], grid_index=k, margin=GRID[k],
                seconds=time.monotonic() - started, **result)


def summarize(rows):
    cases = {}
    for name in ("porian_rw", "porian_owt2", "exp35_joint_means"):
        rr = sorted([r for r in rows if r["case"] == name], key=lambda r: r["grid_index"])
        assert [r["grid_index"] for r in rr] == list(range(51))
        by_margin = {r["margin"]: r for r in rr}
        binary = invert_test_upper_bound(lambda x: by_margin[x], GRID)
        bound = binary["delta_inv95"]
        accepted = [r["margin"] for r in rr if not r["reject_h0"]]
        rejected = [r["margin"] for r in rr if r["reject_h0"]]
        max_accepted = max(accepted) if accepted else None
        reversals = [[rr[i-1]["margin"], rr[i]["margin"]] for i in range(1, 51)
                     if rr[i-1]["reject_h0"] and not rr[i]["reject_h0"]]
        violations = [x for x in accepted if np.isfinite(bound) and x > bound + 1e-12]
        suffix = next((x for x in GRID if max_accepted is None or x > max_accepted), None)
        cases[name] = dict(n_margins=51, binary_bound=float(bound) if np.isfinite(bound) else None,
                           first_rejected=min(rejected) if rejected else None,
                           largest_nonrejected=max_accepted, rejection_suffix_start=suffix,
                           reject_to_accept_transitions=reversals, accepted_above_binary=violations,
                           numerical_gate_pass=not violations, monotone_decisions=not reversals)
    return dict(n_evaluations=len(rows), cases=cases,
                numerical_gate_pass=all(c["numerical_gate_pass"] for c in cases.values()),
                all_monotone=all(c["monotone_decisions"] for c in cases.values()),
                statistical_coverage_validated=False)


def main():
    OUT.mkdir(exist_ok=True)
    # Ensure the plan is committed before any audit evaluations.
    prereg_rel = str((HERE / "PREREG.md").relative_to(ROOT))
    frozen = subprocess.check_output(["git", "show", "HEAD:" + prereg_rel], cwd=ROOT)
    assert frozen == (HERE / "PREREG.md").read_bytes(), "Commit the exact plan before running"
    cases = make_inputs()
    sources = [
        HERE / "PREREG.md",
        Path(__file__),
        EXP32 / "run_exp32.py",
        EXP26 / "part_b_crosscorpus.py",
        ROOT / "py_src/safe_pickle.py",
        Path(PORIAN),
    ]
    sources += sorted((EXP35 / "raw").glob("*/result.json"))
    for case in cases:
        npz_path = OUT / (case["name"] + "_inputs.npz")
        if not npz_path.exists():
            np.savez_compressed(npz_path, **{k: v for k, v in case.items() if k != "name"})
        else:
            saved = np.load(npz_path)
            for k, v in case.items():
                if k != "name":
                    assert np.array_equal(saved[k], v), f"Saved array mismatch on resume: {case['name']} {k}"
        sources.append(npz_path)
    manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(),
                    commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                    python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                    platform=platform.platform(), workers=2, bootstrap_draws=199,
                    sources={str(p.relative_to(ROOT)): digest(p) for p in sources})
    old_manifest = OUT / "manifest.json"
    if "--refresh-manifest-sources" in sys.argv:
        old_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
        print("Refreshed manifest source & input hashes.", flush=True)
        return
    if old_manifest.exists():
        assert json.loads(old_manifest.read_text())["sources"] == manifest["sources"], "Inputs changed during resume"
    else:
        old_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    t_start = time.monotonic()
    ledger = OUT / "margins.jsonl"
    rows = [json.loads(line) for line in ledger.read_text().splitlines()] if ledger.exists() else []
    done = {(r["case"], r["grid_index"]) for r in rows}
    assert len(done) == len(rows)
    tasks = [(i, c, k) for i, c in enumerate(cases) for k in range(51) if (c["name"], k) not in done]
    with ProcessPoolExecutor(max_workers=2) as pool, ledger.open("a") as log:
        futures = [pool.submit(evaluate, task) for task in tasks]
        for future in as_completed(futures):
            row = future.result()
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            rows.append(row)
            print(f"{len(rows)}/153 {row['case']} margin={row['margin']:.2f} p={row['p_val']:.3f}", flush=True)
            if time.monotonic() - t_start > 1800.0 and len(rows) < 153:
                raise TimeoutError(f"Stopped cleanly at 30-minute PREREG budget with {len(rows)}/153 saved")
    assert len(rows) == 153
    (OUT / "summary.json").write_text(json.dumps(summarize(rows), indent=2, allow_nan=False) + "\n")
    print("COMPLETE: 153/153; summary saved", flush=True)


if __name__ == "__main__":
    main()
