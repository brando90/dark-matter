#!/bin/bash
# Multi-GPU atomic worker on SNAP mercury2 for Exp 34 (90 runs) -> Exp 35 (40 runs).
# Usage: worker_exp34_35.sh <gpu_id>
set -u
GPU_ID="$1"
BASE="/dfs/scratch0/brando9/exp34_35_dark_matter"
DATA="/dfs/scratch0/brando9/exp29_matched_dn/dm4data"
PY="/lfs/mercury2/0/brando9/at979/venv128/bin/python"

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export TMPDIR="$BASE/tmp"
export TORCHINDUCTOR_CACHE_DIR="$BASE/tmp"
export PYTHONUNBUFFERED=1

mkdir -p "$BASE/logs" "$BASE/tmp" "$BASE/exp34" "$BASE/exp35"
LOG="$BASE/logs/worker_gpu${GPU_ID}.log"
echo "WORKER_START gpu=$GPU_ID host=$(hostname) pid=$$ date=$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$LOG"

# Verify GPU is truly empty before starting (Rule 80 / compute-launch)
MEM_USED=$(nvidia-smi -i "$GPU_ID" --query-gpu=memory.used --format=csv,noheader,units=none 2>/dev/null || nvidia-smi -i "$GPU_ID" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
if [ -n "$MEM_USED" ] && [ "$MEM_USED" -gt 1500 ]; then
  echo "ABORT gpu=$GPU_ID busy mem_used=${MEM_USED}MiB" >> "$LOG"
  exit 1
fi

echo "=== PHASE 1: EXP 34 ===" >> "$LOG"
"$PY" -u "$BASE/code/train_exp34.py" --data-root "$DATA" --work-dir "$BASE/exp34" >> "$LOG" 2>&1
RC34=$?
echo "EXP34_END rc=$RC34 date=$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$LOG"

echo "=== PHASE 2: EXP 35 ===" >> "$LOG"
"$PY" -u "$BASE/code/train_exp35.py" --data-root "$DATA" --work-dir "$BASE/exp35" >> "$LOG" 2>&1
RC35=$?
echo "EXP35_END rc=$RC35 date=$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$LOG"
echo "WORKER_DONE gpu=$GPU_ID rc34=$RC34 rc35=$RC35 date=$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$LOG"
