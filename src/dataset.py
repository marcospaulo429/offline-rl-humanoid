"""
BCDataset — thin wrapper over LeRobotDataset for Behavior Cloning.

Key design decisions:
- Video frames are decoded lazily on demand (LeRobot's native __getitem__ behaviour).
  No frames are pre-loaded into RAM; only the parquet metadata is held in memory.
- Normalisation statistics are computed once from the filtered episodes and stored as
  tensor buffers so that the same values can be embedded in InferenceWrapper at export.
- Returns (image, state, action) as float32 tensors ready for the training loop.
"""
import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

STATE_KEY = "observation.state"
ACTION_KEY = "action"


class BCDataset(Dataset):
    """
    Wraps LeRobotDataset and exposes (image, state, action) tuples.

    Images are float32 tensors in [0, 1] range (LeRobot decodes them that way).
    State and action are z-score normalised using per-episode aggregated statistics.

    Args:
        repo_id:          HuggingFace dataset repo id.
        episode_indices:  List of episode indices to load (only their files are downloaded).
        image_key:        Feature key for the camera to use. Defaults to the first video key.
        state_key:        Feature key for proprioceptive state. Default: "observation.state".
        action_key:       Feature key for action labels. Default: "action".
        image_transforms: Optional torchvision v2 transforms applied to each frame.
    """

    def __init__(
        self,
        repo_id: str,
        episode_indices: list[int],
        image_key: Optional[str] = None,
        state_key: str = STATE_KEY,
        action_key: str = ACTION_KEY,
        image_transforms=None,
    ) -> None:
        self._ds = LeRobotDataset(
            repo_id,
            episodes=episode_indices,
            image_transforms=image_transforms,
        )

        if image_key is not None:
            self.image_key = image_key
        elif self._ds.meta.video_keys:
            self.image_key = self._ds.meta.video_keys[0]
        else:
            raise ValueError(
                "No video keys found in dataset features. "
                "Pass an explicit image_key or verify the dataset."
            )

        self.state_key = state_key
        self.action_key = action_key

        # Use stats aggregated over the filtered episodes (v2.1 computes them on init)
        stats = getattr(self._ds, "stats", None) or self._ds.meta.stats

        self._state_mean = _to_tensor(stats[state_key]["mean"])
        self._state_std = _to_tensor(stats[state_key]["std"]).clamp(min=1e-8)
        self._action_mean = _to_tensor(stats[action_key]["mean"])
        self._action_std = _to_tensor(stats[action_key]["std"]).clamp(min=1e-8)

    # ------------------------------------------------------------------
    # Class methods
    # ------------------------------------------------------------------

    @classmethod
    def from_json(
        cls,
        episodes_json: str | Path,
        **kwargs,
    ) -> "BCDataset":
        """Build a BCDataset from the JSON file produced by filter_episodes.py."""
        data = json.loads(Path(episodes_json).read_text())
        return cls(
            repo_id=data["repo_id"],
            episode_indices=data["episode_indices"],
            **kwargs,
        )

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._ds)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            image:  (C, H, W) float32 in [0, 1]
            state:  (obs_dim,) float32, z-score normalised
            action: (action_dim,) float32, z-score normalised
        """
        item = self._ds[idx]
        image = item[self.image_key].float()
        state = (item[self.state_key].float() - self._state_mean) / self._state_std
        action = (item[self.action_key].float() - self._action_mean) / self._action_std
        return image, state, action

    # ------------------------------------------------------------------
    # Shape / dimension helpers (used by model factory and export)
    # ------------------------------------------------------------------

    @property
    def obs_dim(self) -> int:
        return int(self._state_mean.numel())

    @property
    def action_dim(self) -> int:
        return int(self._action_mean.numel())

    @property
    def image_shape(self) -> tuple[int, ...]:
        """(C, H, W) shape of a single frame."""
        feat = self._ds.meta.features[self.image_key]
        return tuple(int(d) for d in feat["shape"])

    @property
    def norm_stats(self) -> dict[str, torch.Tensor]:
        """Normalisation parameters needed to build InferenceWrapper at export time."""
        return {
            "state_mean": self._state_mean,
            "state_std": self._state_std,
            "action_mean": self._action_mean,
            "action_std": self._action_std,
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_tensor(value) -> torch.Tensor:
    """Convert list / numpy array / tensor to float32 1-D tensor."""
    if isinstance(value, torch.Tensor):
        return value.float()
    return torch.tensor(np.asarray(value), dtype=torch.float32)
