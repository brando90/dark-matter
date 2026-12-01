"""Write results/run_environment.json (12-01-2026): software versions, host, workers, CPU and wall seconds per stage, and
SHA-256 of every input. No environment variable, key or token is read or written. Usage: python3 -P run_environment.py"""
import json
import os
import platform
import re
import sys

import numpy
import pandas as pd
import scipy

from common import E5_ANALYSIS, E19, PORIAN, RESULTS, ROOT, SEED_SIGMA, sha256
from controls import CONTROLS, GATE_CONTROLS, MDE_CONTROLS, OUT


def log_wall(name):
    p = RESULTS / "logs" / name
    if not p.exists():
        return None
    hits = re.findall(r"(\d+)/(\d+) done, (\d+) s wall", p.read_text())
    return dict(replicates=int(hits[-1][0]), planned=int(hits[-1][1]), wall_seconds=int(hits[-1][2])) if hits else None


def main():
    t = pd.concat([pd.read_csv(p, keep_default_na=False) for p in sorted(OUT.glob("*.csv"))], ignore_index=True)
    real = json.load(open(RESULTS / "real_results.json")) if (RESULTS / "real_results.json").exists() else None
    real_cpu = None
    if real:
        real_cpu = sum(v["cpu_seconds"] for g in real["tests"].values() for v in g.values())
        real_cpu += real["folder19_reproduction_owt2_TS_tied_independent"]["cpu_seconds"]
    stage_cpu = {s: float(t[t.control.isin(cs)].cpu_seconds.sum()) for s, cs in (("gates", GATE_CONTROLS), ("mde", MDE_CONTROLS))}
    total_cpu = sum(stage_cpu.values()) + (real_cpu or 0.0)
    inputs = [PORIAN, SEED_SIGMA, E19 / "results" / "design_rw.csv", E19 / "results" / "design_owt2.csv", E5_ANALYSIS,
              ROOT / "py_src" / "nested_joint_lrt.py", ROOT / "py_src" / "safe_pickle.py",
              ROOT / "py_src" / "scaling_laws_fit.py"]
    env = dict(
        date="12-01-2026",
        ran_by="Claude Code (Claude Agent SDK harness), model Claude Opus 5.5 (claude-opus-5-5); reasoning effort not exposed to the model",
        host=platform.node(), platform=platform.platform(), cpu_count=os.cpu_count(),
        python=sys.version.split()[0], numpy=numpy.__version__, scipy=scipy.__version__, pandas=pd.__version__,
        blas_threads_per_worker=1, workers=12,
        control_replicates=int(len(t)), control_replicates_planned=int(12 * sum(v[2] for v in CONTROLS.values())),
        cpu_seconds=dict(controls_gates=stage_cpu["gates"], controls_mde=stage_cpu["mde"], real_data=real_cpu,
                         total=total_cpu),
        cpu_hours_total=total_cpu / 3600.0,
        wall_seconds=dict(controls_gates=log_wall("controls_gates.log"), controls_mde=log_wall("controls_mde.log"),
                          real_data=real and real["wall_seconds"]),
        median_cpu_seconds_per_control_replicate=float(t.cpu_seconds.median()),
        inputs_sha256={str(p.relative_to(ROOT)): sha256(p) for p in inputs},
        prereg_hashes_before_controls=(RESULTS / "prereg_hashes_before_controls.txt").read_text().splitlines(),
    )
    json.dump(env, open(RESULTS / "run_environment.json", "w"), indent=1)
    print(json.dumps(env, indent=1))


if __name__ == "__main__":
    main()
