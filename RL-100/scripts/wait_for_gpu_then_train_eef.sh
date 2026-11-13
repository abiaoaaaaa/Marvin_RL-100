#!/usr/bin/env bash
# Start the EEF chunk100 BC run only after the requested delay and a free GPU.
set -Eeuo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/xlb/miniconda3/envs/rl100/bin/python}"
WAIT_SECONDS="${WAIT_SECONDS:-9000}"          # 2.5 hours
POLL_SECONDS="${POLL_SECONDS:-60}"
GPU_INDEX="${GPU_INDEX:-0}"
MAX_GPU_USED_MIB="${MAX_GPU_USED_MIB:-3000}" # leaves room for desktop services
RUN_ID="${RUN_ID:-scheduled_$(date +%Y%m%d_%H%M%S)}"
OUTPUT_DIR="${OUTPUT_DIR:-/home/xlb/data/models/marvin_zadai_eef_rot6d_chunk100_seed1000/${RUN_ID}}"

mkdir -p "$OUTPUT_DIR"
exec > >(tee -a "$OUTPUT_DIR/launcher.log") 2>&1

echo "[$(date '+%F %T')] scheduled EEF training: wait=${WAIT_SECONDS}s, GPU=${GPU_INDEX}"
sleep "$WAIT_SECONDS"

while true; do
    USED_MIB="$(nvidia-smi --id="$GPU_INDEX" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d '[:space:]')"
    if (( USED_MIB <= MAX_GPU_USED_MIB )); then
        echo "[$(date '+%F %T')] GPU ${GPU_INDEX} is ready: ${USED_MIB} MiB used"
        break
    fi
    echo "[$(date '+%F %T')] GPU ${GPU_INDEX} still busy: ${USED_MIB} MiB used; retry in ${POLL_SECONDS}s"
    sleep "$POLL_SECONDS"
done

cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"
exec "$PYTHON_BIN" train_real.py \
    --config-name=rl100_2d_zadai_eef_rot6d_480 \
    "hydra.run.dir=$OUTPUT_DIR"
