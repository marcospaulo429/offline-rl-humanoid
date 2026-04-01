"""
BCDataset — Behaviour cloning samples from a LeRobot **v2.1** Hub dataset.

Loads slim parquet columns (no images in table), decodes RGB from per-episode
MP4 lazily via ``lerobot.datasets.video_utils.decode_video_frames``.

State vector = concat(arm_joints, leg_joints, hand_joints) as recorded in parquet.

This path avoids ``LeRobotDataset``, which (in lerobot >=0.5) targets dataset
format v3.0 and does not load v2.1 hubs such as ``humanoid-everyday``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from lerobot.datasets.video_utils import decode_video_frames

from src.hub_v21 import download_meta_json, episode_data_rel_path, video_rel_path

STATE_COLS = (
    "observation.arm_joints",
    "observation.leg_joints",
    "observation.hand_joints",
)
ACTION_COL = "action"


def _state_vec(row: pd.Series) -> np.ndarray:
    parts = []
    for c in STATE_COLS:
        v = row[c]
        if hasattr(v, "tolist"):
            v = v.tolist()
        parts.append(np.asarray(v, dtype=np.float32).reshape(-1))
    return np.concatenate(parts)


class BCDataset(Dataset):
    """
    Args:
        repo_id: HuggingFace dataset id.
        episode_indices: Episodes to load (parquet + video paths).
        image_key: Ignored (single egocentric stream); kept for API compatibility.
    """

    def __init__(
        self,
        repo_id: str,
        episode_indices: list[int],
        image_key: Optional[str] = None,
        state_key: str = "concat_joints",
        action_key: str = ACTION_COL,
        image_transforms=None,
    ) -> None:
        from huggingface_hub import hf_hub_download  # local import

        self.repo_id = repo_id
        self.image_transforms = image_transforms

        info = download_meta_json(repo_id)
        self._fps: float = float(info["fps"])
        self._info = info
        # PyAV keyframe seek can drift vs parquet timestamps; use ~1 frame duration.
        self._tolerance_s = max(1.0 / self._fps, 0.02)

        dfs: list[pd.DataFrame] = []
        cols = list(STATE_COLS) + [ACTION_COL, "timestamp", "episode_index", "frame_index"]

        for ep in episode_indices:
            rel = episode_data_rel_path(info, ep)
            p = hf_hub_download(repo_id=repo_id, filename=rel, repo_type="dataset")
            dfs.append(pd.read_parquet(p, columns=cols))

        self._df = pd.concat(dfs, ignore_index=True)

        # Proprio & action arrays for normalisation
        states = np.stack([_state_vec(self._df.iloc[i]) for i in range(len(self._df))])
        actions = np.stack(
            [np.asarray(self._df.iloc[i][ACTION_COL], dtype=np.float32).reshape(-1) for i in range(len(self._df))]
        )

        self._state_mean = torch.from_numpy(states.mean(axis=0))
        self._state_std = torch.from_numpy(np.clip(states.std(axis=0), 1e-8, None))
        self._action_mean = torch.from_numpy(actions.mean(axis=0))
        self._action_std = torch.from_numpy(np.clip(actions.std(axis=0), 1e-8, None))

        self.obs_dim = states.shape[1]
        self.action_dim = actions.shape[1]

        # Pre-download all episode videos (paths cached on disk by Hub)
        self._video_paths: dict[int, Path] = {}
        for ep in set(int(x) for x in self._df["episode_index"]):
            vrel = video_rel_path(info, ep)
            lp = hf_hub_download(repo_id=repo_id, filename=vrel, repo_type="dataset")
            self._video_paths[int(ep)] = Path(lp)

        # image_key compatibility: report egocentric label
        self.image_key = image_key or "observation.images.egocentric"
        self.state_key = state_key
        self.action_key = action_key

    @classmethod
    def from_json(cls, episodes_json: str | Path, **kwargs) -> "BCDataset":
        data = json.loads(Path(episodes_json).read_text())
        return cls(repo_id=data["repo_id"], episode_indices=data["episode_indices"], **kwargs)

    def __len__(self) -> int:
        return len(self._df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        row = self._df.iloc[idx]
        ep = int(row["episode_index"])
        ts = float(row["timestamp"])
        vid = self._video_paths[ep]

        # Prefer PyAV (``av`` wheel) over torchcodec — torchcodec needs system FFmpeg libs.
        frames = decode_video_frames(
            vid,
            [ts],
            tolerance_s=self._tolerance_s,
            backend="pyav",
        )
        # (1, C, H, W) float [0,1]
        image = frames[0].float()
        if self.image_transforms is not None:
            image = self.image_transforms(image)

        state = torch.from_numpy(_state_vec(row).copy())
        state = (state - self._state_mean) / self._state_std

        action = torch.from_numpy(
            np.asarray(row[ACTION_COL], dtype=np.float32).reshape(-1).copy()
        )
        action = (action - self._action_mean) / self._action_std

        return image, state, action

    @property
    def image_shape(self) -> tuple[int, int, int]:
        """Single sample (C, H, W) — from first frame decode."""
        img, _, _ = self[0]
        return tuple(int(x) for x in img.shape)

    @property
    def norm_stats(self) -> dict[str, torch.Tensor]:
        return {
            "state_mean": self._state_mean,
            "state_std": self._state_std,
            "action_mean": self._action_mean,
            "action_std": self._action_std,
        }
