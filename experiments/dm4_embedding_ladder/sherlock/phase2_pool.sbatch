#!/bin/bash
#SBATCH -J dm4-p2
#SBATCH -p gpu
#SBATCH -G 1
#SBATCH -C GPU_SKU:L40S
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 2-00:00:00
#SBATCH --array=0-9
#SBATCH --requeue
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=brandojazz@gmail.com,brando.science@gmail.com
#SBATCH -o logs/p2-%A_%a.log
# DM-4 phase 2 on Sherlock (E5, 2026-11-30): runs.csv phase 2, 10 const rows (w384-704, each with its cool@20 branch), ~95 L40S GPU-h in total,
# one array task per row, largest first (task 0 = w704 untied 50k, ~22 h with its cooldown). train.py resumes from $DM4/phase2/run<idx>/ckpt.pt, so a
# requeued or resubmitted task loses nothing. Needs the phase 2 data (32 train shards tokenized in neox and bpe8k: phase2_prep.sh).
# Submit from $SCRATCH/dm4:  mkdir -p logs phase2 && CODE=$PWD/code/experiments/dm4_embedding_ladder sbatch --export=ALL --chdir=$PWD $CODE/sherlock/phase2_pool.sbatch
set -uo pipefail
source "$CODE/sherlock/env.sh"
cd "$CODE"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
IDX=$(python - <<'PY'
import csv, os
rows = [r for r in csv.DictReader(open("runs.csv")) if r["phase"] == "2" and r["run"] == "const"]
assert len(rows) == 10, len(rows)
rows.sort(key=lambda r: -float(r["gpuh_measured"]))
print(rows[int(os.environ["SLURM_ARRAY_TASK_ID"])]["array_index"])
PY
)
echo "task ${SLURM_ARRAY_TASK_ID} runs row $IDX $(date -Is)"
python train.py --root "$DM4" --index "$IDX" --out "$DM4/phase2/run$IDX" --log-every 200 && echo P2_RUN_DONE "$IDX"
