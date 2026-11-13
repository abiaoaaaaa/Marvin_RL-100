# RL-100 本机工作指南（给新对话 AI）

远程任务先读 [`../../../REMOTE_SERVER.md`](../../../REMOTE_SERVER.md)。服务器入口
为 `ssh zkrh-56`，数据、日志和 checkpoint 必须放在 `/ssd/xlb`；远端尚未确认
本项目副本，运行前先只读定位，不能凭路径猜测覆盖其他副本。

本文件是本项目的首要上下文。开始工作前先读本文件，再按任务读取相关源码或配置；不要仅凭历史路径启动训练或真机动作。

## 1. 用户当前主要用途

用户用 RL-100 的 `RL1002D` Diffusion Policy 对 Marvin 双臂扎带任务做纯 BC：

- 输入：`top`、`wrist_L`、`wrist_R` 三路 RGB，以及机器人状态。
- 图片保持原始 `480x640`，用户明确要求不缩放。
- 不使用点云：`with_pointcloud: false`、`policy.w_pc: false`。
- 两种动作空间：
  - joint：16 维 = 左臂 7 + 右臂 7 + 左右夹爪各 1。
  - EEF rot6d：20 维 = 每侧 `xyz(3) + rot6d(6) + gripper(1)`。
- 两种模型都使用 `n_obs_steps: 2`、预测 100 个动作：`horizon: 101`、`n_action_steps: 100`。
- DP 使用 DDIM 10 步：`num_inference_steps: 10`。
- 常用 seed 为 1000，batch size 为 16。

注意：Zarr 的 image/numeric chunk length 只是磁盘 I/O 分块，不决定动作 chunk 长度。动作长度由训练 YAML 的 `horizon` 和 `n_action_steps` 决定。

## 2. 重要路径

```text
当前工作副本：/home/xlb/data/code/code_new/code_xlb/RL-100/RL-100
Python：       /home/xlb/miniconda3/envs/rl100/bin/python
转换器：       /home/xlb/data/code/code_new/code_xlb/RL-100/tools/convert_lerobot_to_rl100_zarr.py
模型目录：     /home/xlb/data/models
LeRobot 数据： /home/xlb/data/Data/lerobot
真机部署仓库： /home/xlb/data/code/code_new/lerobot_vlahost
HTTP 机器人：  http://127.0.0.1:8010
```

另有 `/home/xlb/code/RL-100/RL-100` 工作副本。两个目录不是同一个 inode。除非用户明确指定，否则在本文件所在的当前工作副本工作；先比较配置或 Git 状态，不要跨副本盲目同步或覆盖。

## 3. 当前训练配置

- joint：`rl_100/config/rl100_2d_zadai_480.yaml`
- EEF：`rl_100/config/rl100_2d_zadai_eef_rot6d_480.yaml`
- 数据适配器：`rl_100/dataset/marvin_dataset.py`

这两份配置是用户实际使用的 chunk100、三相机、480x640、RGB-only 配置。`image_size: null` 和 `crop_shape: null` 必须保留，除非用户明确要求缩放或裁剪。

截至 2026-09-26，只读检查发现上述 YAML 中历史 Zarr 路径当前不存在：

```text
/home/xlb/data/Data/lerobot/zadai_joint_merged_rl100.zarr
/home/xlb/data/Data/lerobot/zadai_joint_merged_eef_rot6d_rl100.zarr
```

因此启动新训练前必须重新检查实际数据位置，并显式更新 YAML 或用 Hydra override；不要假定历史路径仍然有效，也不要自动从回收站恢复数据。

## 4. LeRobot 转 RL-100 Zarr

推荐使用仓库旁的流式转换器。它把视频解码为 uint8 RGB，不做图像缩放，也不做 state/action normalization；RL-100 训练时自行拟合 numeric normalizer。

先用 2 个 episode 冒烟测试，再做全量转换。输出已存在时脚本会拒绝覆盖，并使用临时目录后原子重命名，适合安全转换。

```bash
PY=/home/xlb/miniconda3/envs/rl100/bin/python
SCRIPT=/home/xlb/data/code/code_new/code_xlb/RL-100/tools/convert_lerobot_to_rl100_zarr.py
SOURCE=/absolute/path/to/lerobot_dataset
SMOKE=/absolute/path/to/output_smoke.zarr
OUTPUT=/absolute/path/to/output.zarr

"$PY" "$SCRIPT" \
  --source-root "$SOURCE" \
  --output-zarr "$SMOKE" \
  --camera-keys top wrist_L wrist_R \
  --max-episodes 2 \
  --image-chunk-length 64 \
  --numeric-chunk-length 2048

"$PY" "$SCRIPT" \
  --source-root "$SOURCE" \
  --output-zarr "$OUTPUT" \
  --camera-keys top wrist_L wrist_R \
  --image-chunk-length 64 \
  --numeric-chunk-length 2048
```

历史 joint 转换成功记录：277 episodes、296386 frames、三路相机帧数一致。新数据不能套用这些数字，应该验证：

- `data/state`、`data/action` 和三路 RGB 第一维相等。
- `meta/episode_ends[-1]` 等于总帧数。
- joint 的 state/action 最后一维为 16；EEF 为 20。
- 所有 numeric 数据有限，RGB 为 uint8，空间尺寸为 480x640。
- episode ends 单调递增。

## 5. 训练命令

在仓库根目录运行，并显式设置 `PYTHONPATH`：

```bash
cd /home/xlb/data/code/code_new/code_xlb/RL-100/RL-100
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
PY=/home/xlb/miniconda3/envs/rl100/bin/python
```

joint：

```bash
"$PY" train_real.py \
  --config-name=rl100_2d_zadai_480 \
  hydra.run.dir=/home/xlb/data/models/<unique_joint_run_name>
```

EEF：

```bash
"$PY" train_real.py \
  --config-name=rl100_2d_zadai_eef_rot6d_480 \
  hydra.run.dir=/home/xlb/data/models/<unique_eef_run_name>
```

必须给新 run 使用唯一输出目录，避免覆盖已有 `.hydra`、日志和 checkpoint。启动前检查 `nvidia-smi`、数据路径、磁盘空间和是否已有 `train_real.py` 进程。

默认配置：150 epochs，每 10 epochs 保存 checkpoint，每个 epoch 验证，W&B online project 为 `marvin-rl100-zadai-bc`。

## 6. 续训与停止

续训必须使用原来的 `hydra.run.dir`：

```bash
"$PY" train_real.py \
  --config-name=rl100_2d_zadai_eef_rot6d_480 \
  hydra.run.dir=/home/xlb/data/models/<existing_run> \
  training.resume=true \
  training.num_epochs=50
```

这里的 `training.num_epochs=50` 表示再训练 50 epochs，不是训练到总 epoch 50。先确认 `<existing_run>/checkpoints/latest.ckpt` 存在。

用户曾用以下脚本等待 GPU/ACT 后启动或续训 EEF：

- `scripts/wait_for_gpu_then_train_eef.sh`
- `scripts/wait_for_act_then_resume_eef_dp.sh`

停止训练时优先给主训练进程发送 SIGINT，等待 checkpoint/清理；无响应再 SIGTERM 整个训练 process group。只终止目标 run，不影响其他训练。停止后核对 `latest.ckpt` 时间、日志和残留 DataLoader 子进程。

## 7. 已有历史模型

joint 成功 run：

```text
/home/xlb/data/models/marvin_zadai_bc_chunk100_current_zarr_seed1000
checkpoint: checkpoints/latest.ckpt
```

EEF 成功并续训到约 epoch 130 后手动停止的 run：

```text
/home/xlb/data/models/marvin_zadai_eef_rot6d_chunk100_seed1000/scheduled_20260913_231308
checkpoint: checkpoints/latest.ckpt
```

这些是历史事实，不代表 checkpoint 当前一定存在或仍是最佳模型。回答“是不是同一个模型”时同时比较：checkpoint 绝对路径、`state_dicts` 分支（`model`/`ema_model`）、checkpoint 内 cfg、action dim 和推理参数。

## 8. 离线评估与真机推理差异

用户观察到离线 `tool/eval_policy` 效果好，但真机随机推理会抖。已验证相同输入在 `deterministic: false` 时两次 DP 输出不同，`deterministic: true` 时完全一致。

用户当前真机偏好：

- 必须配置 `checkpoint_weights: model`，不要使用 `ema_model`；用户实测 EMA 效果不好。
- `deterministic: true`，避免每个 chunk 重新随机采样造成跳变。
- DP 预测 100 步，真机执行前 30 步。
- `fps: 30`、`n_action_steps: 30`、`chunk_interval_s: 1.0`。

离线好、真机抖时按顺序检查：权重分支、deterministic、图像通道/尺寸、两帧观测历史、state/action 顺序、归一化、chunk 边界、控制频率和相机延迟。不要先归咎于网络结构。

## 9. 真机部署

部署逻辑不在本仓库，在：

```text
/home/xlb/data/code/code_new/lerobot_vlahost
```

对应配置：

```text
workflows/robot_interaction/deploy_config_zadai_joint_277_rl100.yaml
workflows/robot_interaction/deploy_config_zadai_eef_rot6d_277_rl100.yaml
```

先 dry-run（不连接、不运动）：

```bash
cd /home/xlb/data/code/code_new/lerobot_vlahost
source .venv/bin/activate
python workflows/robot_interaction/deploy.py \
  --model rl100 \
  --config workflows/robot_interaction/deploy_config_zadai_joint_277_rl100.yaml \
  --dry-run
```

joint 真机：

```bash
python workflows/robot_interaction/deploy.py \
  --model rl100 \
  --config workflows/robot_interaction/deploy_config_zadai_joint_277_rl100.yaml \
  --http-base-url http://127.0.0.1:8010
```

EEF 真机：

```bash
python workflows/robot_interaction/deploy.py \
  --model rl100 \
  --config workflows/robot_interaction/deploy_config_zadai_eef_rot6d_277_rl100.yaml \
  --http-base-url http://127.0.0.1:8010
```

真机前只读检查：

```bash
curl -fsS http://127.0.0.1:8010/health
curl -fsS http://127.0.0.1:8010/state
```

期望 `/state` 含 14 个 `joint_states.positions`；EEF 还需要 `eef_left`、`eef_right`，各有 position 和 xyzw quaternion/orientation。`POST /action_chunk` 支持 joint (`jointcmd_left/right`) 或 EEF (`eef_left/right`)；两种 arm command 不能混用。

除非用户明确要求执行真机动作，否则 AI 只做 dry-run、状态读取、schema 检查和离线推理。不要自行发送非空 `/action_chunk`。

## 10. 新对话 AI 的工作顺序

1. 确认用户指的是哪个 RL-100 工作副本。
2. 阅读目标 YAML、`.hydra/config.yaml` 和相关日志，不用记忆替代事实。
3. 用 `rg`/`find`/`ps`/`nvidia-smi` 做只读核验。
4. 修改前看 `git status`；仓库已有用户未提交改动，禁止覆盖或清理。
5. 数据转换先 smoke，再全量；训练先检查 Zarr 完整性；部署先 dry-run。
6. 任何输出目录、checkpoint、进程 PID 和数据路径都使用绝对路径。
7. 结论明确区分：代码支持、离线冒烟通过、接口检查通过、真机实际成功；不能把前三者说成真机任务成功。
