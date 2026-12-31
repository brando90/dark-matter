#!/usr/bin/env bash
# Run only after checking gateway, host health, user queue and GPU occupancy.
set -euo pipefail
cd "$(dirname "$0")"
gpu=$1
data=$2
output=$3
seconds=$4
shift 4
export CUDA_VISIBLE_DEVICES="$gpu" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
read -r mem util <<<"$(nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')"
if ((mem != 0 || util != 0)); then echo "GPU busy, exiting"; exit 2; fi
child=
cleanup() {
    if [[ -n "$child" ]]; then kill -TERM "$child" 2>/dev/null || true; wait "$child" || true; fi
    nvidia-smi -i "$gpu" --query-gpu=index,memory.used,utilization.gpu --format=csv
}
trap cleanup EXIT
trap 'exit 143' TERM HUP INT
timeout --kill-after=15 "$seconds" "${PYTHON:-python}" -u train41.py "$data" "$output" "$@" &
child=$!
wait "$child"
child=
