#!/bin/bash
# Experiment 31 GPU worker on mercury2 (uses ONLY idle GPU passed as $1, atomic mkdir claims on DFS)
set -u
GPU_ID="$1"
BASE="/dfs/scratch0/brando9/exp31_round3"
DM4="/dfs/scratch0/brando9/exp29_matched_dn/dm4data"
PY="/lfs/mercury2/0/brando9/at979/venv128/bin/python"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export TMPDIR="$BASE/tmp"
export TORCHINDUCTOR_CACHE_DIR="$BASE/tmp"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

mkdir -p "$BASE/claims" "$BASE/runs" "$BASE/logs" "$BASE/tmp"
LOG="$BASE/logs/worker_gpu${GPU_ID}.log"
echo "WORKER_START gpu=$GPU_ID host=$(hostname) pid=$$ date=$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$LOG"

MEM_USED=$(nvidia-smi -i "$GPU_ID" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
if [ -n "$MEM_USED" ] && [ "$MEM_USED" -gt 1500 ]; then
  echo "ABORT gpu=$GPU_ID busy mem_used=${MEM_USED}MiB" >> "$LOG"
  exit 1
fi

cd "$BASE/code" || exit 1
tail -n +2 "$BASE/jobs.tsv" | while IFS=$'\t' read -r job_id arch w d vocab tie d_mult lr bs b2 seed micro; do
  OUT="$BASE/runs/$job_id"
  [ -f "$OUT/result.json" ] && continue
  mkdir "$BASE/claims/$job_id" 2>/dev/null || continue
  echo "START $job_id arch=$arch gpu=$GPU_ID date=$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$LOG"
  "$PY" train_exp31.py \
    --root "$DM4" \
    --out "$OUT" \
    --arch "$arch" \
    --width "$w" \
    --depth "$d" \
    --vocab-name "$vocab" \
    --tie "$tie" \
    --d-mult "$d_mult" \
    --lr "$lr" \
    --bs "$bs" \
    --beta2 "$b2" \
    --seed "$seed" \
    --micro-bs "$micro" > "$BASE/logs/train_${job_id}.log" 2>&1
  RC=$?
  echo "END $job_id rc=$RC gpu=$GPU_ID date=$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$LOG"
  if [ "$RC" -eq 0 ] && [ -f "$OUT/result.json" ]; then
    echo "gpu=$GPU_ID" > "$BASE/claims/$job_id/done"
  else
    echo "FAILED rc=$RC gpu=$GPU_ID" > "$BASE/claims/$job_id/failed"
  fi
done
echo "WORKER_DONE gpu=$GPU_ID date=$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$LOG"
