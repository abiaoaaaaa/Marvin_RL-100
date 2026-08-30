#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
INNER_ROOT="${REPO_ROOT}/RL-100"

DATASET_PATH="${DATASET_PATH:-${INNER_ROOT}/data/marvin_usb_bc.zarr}"
OUTPUT_DIR="${OUTPUT_DIR:-${INNER_ROOT}/data/outputs/marvin_usb_bc_seed1000}"
EPOCHS="${EPOCHS:-200}"
BATCH_SIZE="${BATCH_SIZE:-8}"
NUM_WORKERS="${NUM_WORKERS:-4}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-null}"
MAX_VAL_STEPS="${MAX_VAL_STEPS:-null}"
SAMPLE_EVERY="${SAMPLE_EVERY:-5}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-10}"

if [[ ! -d "${DATASET_PATH}" ]]; then
  echo "Dataset not found: ${DATASET_PATH}" >&2
  exit 1
fi

cd "${INNER_ROOT}"
export PYTHONPATH="${INNER_ROOT}:${PYTHONPATH:-}"
export HYDRA_FULL_ERROR=1
export WANDB_MODE="${WANDB_MODE:-offline}"
export TORCH_HOME="${TORCH_HOME:-/home/xlb/code/强化微调ACT/.cache/torch}"

python train_real.py --config-name=rl100_2d_epsilon.yaml \
  task=marvin_usb \
  hydra.run.dir="${OUTPUT_DIR}" \
  task.dataset.zarr_path="${DATASET_PATH}" \
  training.device=cuda:0 \
  training.seed=1000 \
  training.resume=false \
  training.num_epochs="${EPOCHS}" \
  training.rollout_every=1000000 \
  training.checkpoint_every="${CHECKPOINT_EVERY}" \
  training.val_every=1 \
  training.sample_every="${SAMPLE_EVERY}" \
  training.max_train_steps="${MAX_TRAIN_STEPS}" \
  training.max_val_steps="${MAX_VAL_STEPS}" \
  checkpoint.save_ckpt=true \
  checkpoint.save_last_ckpt=true \
  checkpoint.topk.monitor_key=val_loss \
  checkpoint.topk.mode=min \
  use_wandb=true \
  logging.mode=offline \
  logging.project=marvin-rl100-dp-bc \
  logging.name=marvin_usb_dense_gripper_seed1000 \
  env_num=1 \
  only_bc=true \
  offline=false \
  online=false \
  distill_phase=null \
  feature_type=2D \
  with_pointcloud=false \
  use_agent_pos=true \
  use_action_embed=false \
  action_norm=true \
  chunk_as_single_action=false \
  horizon=17 \
  n_obs_steps=2 \
  n_action_steps=16 \
  num_inference_steps=10 \
  policy._target_=rl_100.policy.rl100_2d.RL1002D \
  policy.scheduler_type=ddim \
  policy.model=dp3 \
  policy.w_pc=false \
  policy.use_visual=true \
  policy.use_aug=true \
  policy.img_shape='[3,128,128]' \
  policy.down_dims='[128,256,512]' \
  encoder_type=resnet \
  encoders.resnet.resize_shape='[128,128]' \
  encoders.resnet.crop_shape=null \
  encoders.resnet.random_crop=false \
  encoders.resnet.share_rgb_model=true \
  encoders.resnet.rgb_model.weights=IMAGENET1K_V1 \
  encoders.resnet.imagenet_norm=true \
  use_vib=false \
  use_recon=false \
  kl_annealing=false \
  dataloader.batch_size="${BATCH_SIZE}" \
  dataloader.num_workers="${NUM_WORKERS}" \
  dataloader.persistent_workers=false \
  val_dataloader.batch_size="${BATCH_SIZE}" \
  val_dataloader.num_workers="${NUM_WORKERS}" \
  val_dataloader.persistent_workers=false
