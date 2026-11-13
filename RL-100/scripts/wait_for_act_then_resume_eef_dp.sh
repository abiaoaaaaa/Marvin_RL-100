#!/usr/bin/env bash
# Resume EEF DP only after the current ACT training process has exited.
set -Eeuo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/xlb/miniconda3/envs/rl100/bin/python}"
ACT_OUTPUT_DIR="${ACT_OUTPUT_DIR:-/home/xlb/data/models/act_zadai_eef_rot6d_277}"
DP_OUTPUT_DIR="${DP_OUTPUT_DIR:-/home/xlb/data/models/marvin_zadai_eef_rot6d_chunk100_seed1000/scheduled_20260913_231308}"
WAIT_SECONDS="${WAIT_SECONDS:-18000}" # 5 hours
POLL_SECONDS="${POLL_SECONDS:-300}"
GPU_INDEX="${GPU_INDEX:-0}"
MAX_GPU_USED_MIB="${MAX_GPU_USED_MIB:-3000}"

act_running() {
    pgrep -f "python -m lerobot.scripts.lerobot_train.*--output_dir=${ACT_OUTPUT_DIR}" >/dev/null
}

validate() {
    [[ -x "$PYTHON_BIN" ]] || { echo "Missing RL100 Python: $PYTHON_BIN" >&2; return 1; }
    [[ -f "$REPO_DIR/train_real.py" ]] || { echo "Missing train_real.py" >&2; return 1; }
    [[ -f "$DP_OUTPUT_DIR/checkpoints/latest.ckpt" ]] || {
        echo "Missing DP checkpoint: $DP_OUTPUT_DIR/checkpoints/latest.ckpt" >&2; return 1;
    }
}

if [[ "${1:-}" == "--check" ]]; then
    validate
    act_running && state="running" || state="not running"
    echo "Preflight passed; ACT is $state."
    exit 0
fi

validate
LOG_FILE="$DP_OUTPUT_DIR/resume_after_act.log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "[$(date '+%F %T')] waiting ${WAIT_SECONDS}s before checking ACT"
sleep "$WAIT_SECONDS"
while act_running; do
    echo "[$(date '+%F %T')] ACT is still running; retry in ${POLL_SECONDS}s"
    sleep "$POLL_SECONDS"
done

while true; do
    USED_MIB="$(nvidia-smi --id="$GPU_INDEX" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d '[:space:]')"
    if (( USED_MIB <= MAX_GPU_USED_MIB )); then
        break
    fi
    echo "[$(date '+%F %T')] ACT exited but GPU uses ${USED_MIB} MiB; retry in ${POLL_SECONDS}s"
    sleep "$POLL_SECONDS"
done

echo "[$(date '+%F %T')] ACT finished and GPU is ready; resuming EEF DP for 50 epochs"
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"
exec "$PYTHON_BIN" train_real.py \
    --config-name=rl100_2d_zadai_eef_rot6d_480 \
    "hydra.run.dir=$DP_OUTPUT_DIR" \
    training.resume=true \
    training.num_epochs=50
