#!/bin/bash
# E5 phase 1 on Sherlock: free the claims of rows that did not finish (killed or requeued tasks) and resubmit the pool (2026-11-30).
# Run on a Sherlock login node from $SCRATCH/dm4, with the code at $SCRATCH/dm4/code:   bash sherlock_resubmit.sh [--dry]
# Safe to repeat: a row is "finished" when run<idx>/result.json lists const and every cooldown branch; a claim is stale only
# when no dm4-p1 job of mine is RUNNING or PENDING. train.py resumes from run<idx>/ckpt.pt, so no work is lost.
set -uo pipefail
DM4="${DM4:-$SCRATCH/dm4}"; CODE="${CODE:-$DM4/code/experiments/dm4_embedding_ladder}"; dry="${1:-}"
cd "$DM4"
echo "== jobs"; squeue -u "$USER" -n dm4-p1 -h -o "%i %T %M %R" | head -30
live=$(squeue -u "$USER" -n dm4-p1 -h | wc -l)
echo "== accounting of the last pool"; sacct -n -X -u "$USER" --name=dm4-p1 -S now-3days -o JobID,State,ExitCode,Elapsed | head -60
python3 - <<'PY'
import csv, json, os
dm4 = os.environ.get("DM4", os.path.expandvars("$SCRATCH/dm4"))
code = os.environ.get("CODE", dm4 + "/code/experiments/dm4_embedding_ladder")
rows = [r for r in csv.DictReader(open(code + "/runs.csv")) if r["phase"] == "1" and r["run"] == "const"]
fin, part, none = [], [], []
for r in rows:
    i = r["array_index"]; p = f"{dm4}/phase1/run{i}/result.json"
    if not os.path.exists(p):
        none.append(i); continue
    d = json.load(open(p)); want = {"const"} | {f"cool@{k}" for k in d["meta"].get("branches", {})}
    (fin if want <= set(d["done"]) else part).append(i)
print(f"== rows: {len(fin)} finished, {len(part)} partial, {len(none)} no result of {len(rows)}")
open(dm4 + "/.finished_rows", "w").write(" ".join(fin))
PY
if [ "$live" -gt 0 ]; then echo "pool still has $live job(s) queued or running: nothing freed"; exit 0; fi
fin=" $(cat .finished_rows) "
for d in phase1_claims/run*; do
  i=${d##*/run}
  case "$fin" in *" $i "*) ;; *) echo "stale claim run$i (owner $(cat $d/owner 2>/dev/null))"; [ "$dry" = "--dry" ] || rm -rf "$d";; esac
done
echo "== submit (20 tasks, 6 h, L40S)"
[ "$dry" = "--dry" ] && exit 0
mkdir -p logs phase1 phase1_claims
CODE="$CODE" sbatch --export=ALL --chdir="$PWD" "$CODE/sherlock/phase1_pool.sbatch"
