#!/bin/bash
# E5: pack the small files of finished runs into raw/phase<k>/run<idx>/result.json, ready to commit (2026-11-30).
# Usage on the cluster:  collect.sh <phase> <runs dir, e.g. $DM4/phase1> <out dir, e.g. ./raw>  [runs.csv]
# Copies only result.json (never ckpt.pt, branch*.pt, checkpoints), only for runs whose "done" lists const and every
# cooldown branch of that row (a row is complete); lists the runs.csv const rows of that phase that are missing or partial.
# Writes <out>/phase<k>/MANIFEST.txt (complete idx list) and MISSING.txt (idx, state).
set -euo pipefail
phase="$1"; runs="$2"; out="$3"; csv="${4:-$(dirname "$0")/../dm4_embedding_ladder/runs.csv}"
dest="$out/phase$phase"; mkdir -p "$dest"
python3 - "$phase" "$runs" "$dest" "$csv" <<'PY'
import csv, json, os, shutil, sys
phase, runs, dest, csvp = sys.argv[1:]
rows = list(csv.DictReader(open(csvp)))
const = [r for r in rows if r["phase"] == phase and r["run"] == "const"]
done, missing = [], []
for r in const:
    i = r["array_index"]; p = os.path.join(runs, f"run{i}", "result.json")
    if not os.path.exists(p):
        missing.append((i, "not started or no result yet")); continue
    d = json.load(open(p)); got = set(d.get("done", []))
    want = {"const"} | {f"cool@{k}" for k in d["meta"].get("branches", {})}
    if want <= got:
        os.makedirs(os.path.join(dest, f"run{i}"), exist_ok=True)
        shutil.copy(p, os.path.join(dest, f"run{i}", "result.json")); done.append(i)
    else:
        missing.append((i, "partial: done=" + ",".join(sorted(got))))
open(os.path.join(dest, "MANIFEST.txt"), "w").write("\n".join(done) + "\n")
open(os.path.join(dest, "MISSING.txt"), "w").write("\n".join(f"{i}\t{s}" for i, s in missing) + "\n")
print(f"phase {phase}: {len(done)} of {len(const)} rows complete, {len(missing)} missing or partial -> {dest}")
PY
du -sh "$dest"
