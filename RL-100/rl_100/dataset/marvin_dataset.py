"""RL-100 dataset adapter for Marvin four-camera LeRobot conversions."""

from __future__ import annotations

import copy
from typing import Dict

import numpy as np
import torch

from rl_100.common.pytorch_util import dict_apply
from rl_100.common.replay_buffer import ReplayBuffer
from rl_100.common.sampler import SequenceSampler, downsample_mask, get_val_mask
from rl_100.dataset.base_dataset import BaseDataset
from rl_100.model.common.normalizer import LinearNormalizer


CAMERA_KEYS = (
    "rgb_side_policy",
    "rgb_wrist_1",
    "rgb_wrist_1buchong",
    "rgb_wrist_2",
)


class MarvinDataset(BaseDataset):
    """On-disk Zarr dataset for Marvin RGB behavior cloning."""

    def __init__(
        self,
        zarr_path,
        horizon=17,
        n_obs_steps=2,
        pad_before=1,
        pad_after=15,
        seed=1000,
        val_ratio=0.1,
        max_train_episodes=None,
        sequence_stride=1,
    ):
        super().__init__()
        self.replay_buffer = ReplayBuffer.create_from_path(zarr_path, mode="r")
        required = {"state", "action", *CAMERA_KEYS}
        missing = required.difference(self.replay_buffer.keys())
        if missing:
            raise KeyError(f"Marvin Zarr is missing keys: {sorted(missing)}")

        val_mask = get_val_mask(self.replay_buffer.n_episodes, val_ratio, seed)
        train_mask = downsample_mask(~val_mask, max_train_episodes, seed)
        self.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer,
            sequence_length=horizon,
            pad_before=pad_before,
            pad_after=pad_after,
            keys=["state", "action", *CAMERA_KEYS],
            episode_mask=train_mask,
            sequence_stride=sequence_stride,
        )
        self.train_mask = train_mask
        self.horizon = horizon
        self.n_obs_steps = n_obs_steps
        self.pad_before = pad_before
        self.pad_after = pad_after
        self.sequence_stride = sequence_stride

    def get_validation_dataset(self):
        dataset = copy.copy(self)
        dataset.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer,
            sequence_length=self.horizon,
            pad_before=self.pad_before,
            pad_after=self.pad_after,
            keys=["state", "action", *CAMERA_KEYS],
            episode_mask=~self.train_mask,
            sequence_stride=self.sequence_stride,
        )
        dataset.train_mask = ~self.train_mask
        return dataset

    def get_normalizer(self, mode="limits", **kwargs):
        normalizer = LinearNormalizer()
        normalizer.fit(
            data={
                "action": self.replay_buffer["action"],
                "agent_pos": self.replay_buffer["state"],
            },
            last_n_dims=1,
            mode=mode,
            **kwargs,
        )
        return normalizer

    def __len__(self):
        return len(self.sampler)

    def _sample_to_data(self, sample: dict) -> dict:
        obs = {
            "agent_pos": sample["state"][: self.n_obs_steps].astype(np.float32),
        }
        for key in CAMERA_KEYS:
            # Zarr stores compact uint8 THWC frames. RL-100's RandomShiftsAug runs
            # before MultiImageObsEncoder, so expose uint8 TCHW to the policy.
            obs[key] = np.ascontiguousarray(
                sample[key][: self.n_obs_steps].transpose(0, 3, 1, 2),
                dtype=np.uint8,
            )
        return {
            "obs": obs,
            "action": sample["action"].astype(np.float32),
        }

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        sample = self.sampler.sample_sequence(index)
        return dict_apply(self._sample_to_data(sample), torch.from_numpy)

    def get_shape_info(self, n_action_steps, n_obs_steps):
        if n_obs_steps != self.n_obs_steps:
            raise ValueError(
                f"Config n_obs_steps={n_obs_steps} differs from dataset n_obs_steps={self.n_obs_steps}"
            )
        return {
            "obs": {
                "agent_pos": (n_obs_steps, self.replay_buffer["state"].shape[-1]),
                **{
                    key: (
                        n_obs_steps,
                        self.replay_buffer[key].shape[-1],
                        self.replay_buffer[key].shape[1],
                        self.replay_buffer[key].shape[2],
                    )
                    for key in CAMERA_KEYS
                },
            },
            "action": (n_action_steps, self.replay_buffer["action"].shape[-1]),
        }
