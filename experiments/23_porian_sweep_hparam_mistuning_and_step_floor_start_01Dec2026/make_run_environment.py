"""Write results/run_environment.json (12-01-2026): versions, host, workers, CPU and wall seconds, input SHA-256.
No environment variables are recorded. CPU/wall seconds come from the /usr/bin/time -v logs of each step.

    python -P make_run_environment.py
"""
from __future__ import annotations

import json
import platform
import re
import socket
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy  # noqa: E402
import pandas  # noqa: E402
import scipy  # noqa: E402

import lib23 as L  # noqa: E402


def timing(name):
    t = (L.RESULTS / name).read_text()
    g = lambda k: float(re.search(rf"{k}: ([0-9.]+)", t).group(1))  # noqa: E731
    el = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): ([0-9:.]+)", t).group(1).split(":")
    wall = sum(float(x) * 60 ** i for i, x in enumerate(reversed(el)))
    return dict(user_cpu_s=g("User time \\(seconds\\)"), system_cpu_s=g("System time \\(seconds\\)"), wall_s=wall)


steps = {"run_controls.py --workers 4": timing("controls_time.txt"), "run_real.py": timing("real_time.txt"),
         "diagnostics_posthoc.py --workers 4": timing("posthoc_time.txt")}
cpu = sum(v["user_cpu_s"] + v["system_cpu_s"] for v in steps.values())
code = ["lib23.py", "run_controls.py", "run_real.py", "diagnostics_posthoc.py"]
env = dict(date="12-01-2026", host=socket.gethostname(), platform=platform.platform(),
           python=sys.version.split()[0], numpy=numpy.__version__, scipy=scipy.__version__, pandas=pandas.__version__,
           blas_threads_per_process=1, workers=4, steps=steps, total_cpu_s=cpu, total_cpu_core_hours=cpu / 3600,
           note=("Timings are the final executions. Before them: a 2-replicate smoke test of run_controls.py and one "
                 "diagnostics_posthoc.py attempt that stopped on an inverted bound (10.76 s user, 1.93 s system); "
                 "neither wrote a result file used here."),
           repo_pin_python=">=3.11,<3.12 (this host ran the interpreter above)",
           inputs={str(p.relative_to(L.ROOT)): L.sha256(p) for p in (L.PORIAN, L.SEED_SIGMA)},
           code={c: L.sha256(HERE / c) for c in code})
(L.RESULTS / "run_environment.json").write_text(json.dumps(env, indent=2))
print(json.dumps(env, indent=2))
