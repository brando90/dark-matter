#!/bin/bash
# Experiment 29 GPU worker on mercury2: claims jobs atomically via mkdir on DFS.
# Usage: exp29_worker.sh <gpu_id>
set -u
GPU_ID="$1"
BASE="/dfs/scratch0/brando9/exp29_matched_dn"
PY="/lfs/mercury2/0/brando9/at979/venv128/bin/python"
export DM4="$BASE/dm4data"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export TMPDIR="$BASE/tmp"
export TORCHINDUCTOR_CACHE_DIR="$BASE/tmp"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

mkdir -p "$BASE/claims" "$BASE/runs" "$BASE/logs" "$BASE/tmp"
LOG="$BASE/logs/worker_gpu${GPU_ID}.log"
echo "WORKER_START gpu=$GPU_ID host=$(hostname) pid=$$ date=$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$LOG"

# Verify GPU is actually idle before starting
MEM_USED=$(nvidia-smi -i "$GPU_ID" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
if [ -n "$MEM_USED" ] && [ "$MEM_USED" -gt 1500 ]; then
  echo "ABORT gpu=$GPU_ID busy mem_used=${MEM_USED}MiB" >> "$LOG"
  exit 1
fi

cd "$BASE/code" || exit 1

tail -n +2 "$BASE/jobs.tsv" | while IFS=$'\t' read -r job_id w d n_ne tpp lr bs b2 warmup vocab tie seed; do
  OUT="$BASE/runs/$job_id"
  [ -f "$OUT/result.json" ] && continue
  mkdir "$BASE/claims/$job_id" 2>/dev/null || continue
  echo "START $job_id gpu=$GPU_ID date=$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$LOG"
  MICRO=4
  [ "$vocab" = "neox" ] && MICRO=2
  "$PY" train.py \
    --root "$DM4" \
    --width "$w" \
    --depth "$d" \
    --vocab-name "$vocab" \
    --tie "$tie" \
    --seed "$seed" \
    --lr "$lr" \
    --bs "$bs" \
    --beta2 "$b2" \
    --warmup-tokens "$warmup" \
    --n-nonemb-ref "$n_ne" \
    --tpp "$tpp" \
    --eval-tpp "$tpp" \
    --cool-tpp "$tpp" \
    --micro-bs "$MICRO" \
    --log-every 200 \
    --out "$OUT" > "$BASE/logs/train_${job_id}.log" 2>&1
  RC=$?
  echo "END $job_id rc=$RC gpu=$GPU_ID date=$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$LOG"
  if [ "$RC" -eq 0 ] && [ -f "$OUT/result.json" ]; then
    echo "gpu=$GPU_ID" > "$BASE/claims/$job_id/done"
  else
    echo "FAILED rc=$RC gpu=$GPU_ID" > "$BASE/claims/$job_id/failed"
  fi
done

echo "WORKER_DONE gpu=$GPU_ID date=$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$LOG"
