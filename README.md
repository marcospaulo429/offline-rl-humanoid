# Offline RL Humanoid — Behaviour Cloning for Pick and Place

End-to-end **Behaviour Cloning (BC)** pipeline for the Unitree G1 humanoid
robot, trained on pick-and-place demonstrations from the
[USC-PSI-Lab/humanoid-everyday](https://huggingface.co/datasets/USC-PSI-Lab/humanoid-everyday)
dataset (LeRobot v2.1 format).

The exported policy is compatible with **Isaac Lab** (TorchScript) and
**MuJoCo** (ONNX / onnxruntime).

---

## Table of Contents

1. [Project structure](#1-project-structure)
2. [Prerequisites](#2-prerequisites)
3. [Installation](#3-installation)
   - [Dependency groups (`viz` vs `train`)](#dependency-groups-viz-vs-train)
4. [Step 1 — Filter episodes](#4-step-1--filter-episodes)
5. [Step 2 — Visualize episodes](#5-step-2--visualize-episodes)
6. [Step 3 — Train](#6-step-3--train)
7. [Step 4 — Export policy](#7-step-4--export-policy)
8. [Output directory layout](#8-output-directory-layout)
9. [Isaac Lab integration](#9-isaac-lab-integration)
10. [MuJoCo integration](#10-mujoco-integration)
11. [Architecture overview](#11-architecture-overview)

---

## 1. Project Structure

```
offline-rl-humanoid/
├── pyproject.toml              # uv project config — all dependencies declared here
├── README.md
│
├── scripts/
│   ├── filter_episodes.py      # Step 1 — discover pick-and-place episode indices
│   ├── visualize_episodes.py   # Step 2 — copy episode videos for inspection
│   └── export_policy.py        # Step 4 — produce deployment artefacts
│
└── src/
    ├── dataset.py              # BCDataset  (lazy-loading wrapper over LeRobotDataset)
    ├── model.py                # BCPolicy + InferenceWrapper
    └── train.py                # Step 3 — BC training loop + W&B logging
```

The **outputs/** directory is created automatically at runtime:

```
outputs/
├── pick_and_place_episodes.json   ← produced by Step 1
├── videos/                        ← produced by Step 2
│   └── ep0001_observation_images_*.mp4
├── checkpoints/                   ← produced by Step 3
│   ├── best.pt                    (lowest validation loss — fed into Step 4)
│   └── last.pt                    (most recent epoch)
└── exports/                       ← produced by Step 4
    ├── policy_weights.pt          (raw state-dict for fine-tuning)
    ├── policy_jit.pt              (TorchScript — Isaac Lab)
    └── policy.onnx                (ONNX — MuJoCo / onnxruntime)
```

---

## 2. Prerequisites

| Requirement | Version | Notes |
|-------------|---------|-------|
| Python | ≥ 3.12 | Required by LeRobot ≥ 0.5 |
| [uv](https://github.com/astral-sh/uv) | latest | `pip install uv` or `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| CUDA | 12.4 (optional) | CPU training works but is slow; see [CUDA note](#cuda-note) |
| W&B account | — | Only needed for logging; pass `--no-wandb` to skip |
| HuggingFace account | — | Dataset is public; no token required |

### CUDA note

`pyproject.toml` is pre-configured to pull CUDA 12.4 wheels from the PyTorch
index on Linux. To change the CUDA version, edit the `[[tool.uv.index]]`
section and the index name:

```toml
# e.g. for CUDA 12.1
[[tool.uv.index]]
name = "pytorch-cu121"
url  = "https://download.pytorch.org/whl/cu121"
```

For CPU-only or macOS, remove the `[tool.uv.sources]` block entirely and
`uv sync` will install the standard PyPI CPU wheels.

---

## 3. Installation

```bash
# Clone the repository
git clone https://github.com/<your-org>/offline-rl-humanoid.git
cd offline-rl-humanoid

# Pick ONE of the following (see [Dependency groups](#dependency-groups-viz-vs-train) below)
uv sync --extra train          # full pipeline: train + export (recommended for BC)
# or
uv sync --extra viz            # dataset only: filter + visualize (lighter install)
# or
uv sync --extra viz --extra train   # same resolution as `train` alone if you use both tools
```

`uv sync` creates `.venv/` in the project root, installs the selected optional
dependencies, and registers the four CLI entry points (`bc-filter`,
`bc-visualize`, `bc-train`, `bc-export`).

You can then either:
- Prefix every command with `uv run` (recommended — no activation needed), or
- Activate the environment: `source .venv/bin/activate`

### Dependency groups (`viz` vs `train`)

Runtime dependencies are split into **optional extras** in `pyproject.toml` so you
do not pull training-only packages when you only want to explore the dataset.

| Extra | Purpose | Packages (summary) |
|-------|---------|-------------------|
| **`viz`** | Steps 1–2 — `bc-filter`, `bc-visualize` | `huggingface-hub` only |
| **`train`** | Steps 3–4 — `bc-train`, `bc-export`, plus `src/` dataset/model code at runtime | `lerobot` (git, for `decode_video_frames`), `torch`, `torchvision`, `wandb`, `onnx`, `onnxruntime`, `numpy`, `pandas`, `pyarrow`, `tqdm`, `huggingface-hub` |

The Hub dataset is **LeRobot v2.1** (`codebase_version` 2.1). `lerobot` ≥0.5 ships a v3.0 dataset stack, so this project reads `meta/*.jsonl`, parquet, and videos via the Hub API and `BCDataset` instead of `LeRobotDataset`.

**Choose what to install:**

- **Dataset exploration only** (metadata + copy `.mp4` files, no training):
  ```bash
  uv sync --extra viz --python 3.12
  uv run bc-filter
  uv run bc-visualize
  ```

- **Full behaviour-cloning pipeline** (training + W&B + ONNX/TorchScript export):
  ```bash
  uv sync --extra train --python 3.12
  uv run bc-train
  uv run bc-export
  ```

The `train` extra is a **superset** for running the policy code: it already
includes `lerobot`, so you do **not** need `--extra viz` when you only plan to
train and export. Use `viz` alone when you want a smaller environment on a
machine that will never run `bc-train` or `bc-export`.

> **Note:** Plain `uv sync` (no `--extra`) installs the project editable with
> **no** optional dependencies — imports will fail until you add at least one
> extra.

---

## 4. Step 1 — Filter Episodes

Downloads **only** the `meta/` folder (~few KB) from the HuggingFace Hub to
inspect task labels and episode counts — no video or parquet files are fetched.

```bash
uv run bc-filter
```

This produces `outputs/pick_and_place_episodes.json` with content like:

```json
{
  "repo_id": "USC-PSI-Lab/humanoid-everyday",
  "task_query": "Basic/pick",
  "matched_tasks": { "Basic/pick_a_hammer_and_place_on_table": 42 },
  "num_episodes": 932,
  "episode_indices": [2040, 2041, ...]
}
```

Task names on the Hub look like `Basic/pick_a_...` or `HRI/pick_up_...`; there is no single literal `"pick and place"` label. The default `--task` matches the **`Basic/pick`** prefix so you get tabletop pick-and-place style episodes.

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--repo-id` | `USC-PSI-Lab/humanoid-everyday` | HuggingFace dataset repo id |
| `--task` | `Basic/pick` | Substring to match against task labels (case-insensitive) |
| `--output` | `outputs/pick_and_place_episodes.json` | Output path for the episode index list |

```bash
# Example: match a different task substring
uv run bc-filter --task "place" --output outputs/place_episodes.json
```

---

## 5. Step 2 — Visualize Episodes

Downloads and copies the `.mp4` files for the filtered episodes so you can
inspect the demonstrations before committing to a long training run.

```bash
uv run bc-visualize
```

Videos appear in `outputs/videos/` with filenames like:
`ep0014_observation_images_front.mp4`

Use `--max-episodes` to preview only a handful of demos:

```bash
uv run bc-visualize --max-episodes 10
```

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--episodes-file` | `outputs/pick_and_place_episodes.json` | JSON from Step 1 |
| `--output-dir` | `outputs/videos` | Destination folder |
| `--max-episodes` | `None` (all) | Limit number of episodes to copy |

> **Tip:** Videos are standard `.mp4` files — open them with any player (VLC,
> mpv, etc.) or browse them in the file manager.

---

## 6. Step 3 — Train

Loads the filtered episodes, builds the BC policy, and trains with MSE loss.
Every batch is logged to Weights & Biases. Two checkpoints are saved:

- `outputs/checkpoints/best.pt` — lowest validation loss (**used by Step 4**)
- `outputs/checkpoints/last.pt` — most recent epoch

```bash
uv run bc-train
```

### Common invocations

```bash
# Default training (50 epochs, lr=1e-4, batch=32)
uv run bc-train

# Longer run with a larger batch size
uv run bc-train --epochs 100 --batch-size 64 --lr 3e-4

# Skip W&B logging (no internet or no account)
uv run bc-train --no-wandb

# Custom W&B project name
uv run bc-train --wandb-project my-humanoid-bc --wandb-run-name run-01
```

### All training flags

| Flag | Default | Description |
|------|---------|-------------|
| `--episodes-file` | `outputs/pick_and_place_episodes.json` | JSON from Step 1 |
| `--checkpoint-dir` | `outputs/checkpoints` | Where to write `best.pt` / `last.pt` |
| `--image-key` | *(first video key)* | Which camera to use (e.g. `observation.images.front`) |
| `--img-latent-dim` | `256` | CNN encoder output size |
| `--obs-latent-dim` | `128` | Proprioception MLP output size |
| `--lr` | `1e-4` | Adam learning rate |
| `--batch-size` | `32` | Batch size |
| `--epochs` | `50` | Number of training epochs |
| `--val-split` | `0.1` | Fraction of frames held out for validation |
| `--num-workers` | `4` | DataLoader worker processes |
| `--wandb-project` | `bc-humanoid` | W&B project name |
| `--wandb-run-name` | *(auto)* | W&B run name |
| `--no-wandb` | `False` | Disable W&B entirely |

### Checkpoint format

Both `best.pt` and `last.pt` are plain Python dicts saved with `torch.save`:

```python
{
    "epoch": 47,
    "val_loss": 0.0132,
    "model_state_dict": { ... },          # BCPolicy weights
    "optimizer_state_dict": { ... },
    "config": {
        "obs_dim": 37,
        "action_dim": 37,
        "img_latent_dim": 256,
        "obs_latent_dim": 128,
        "image_key": "observation.images.front",
        "image_shape": [3, 480, 640],
    },
    "norm_stats": {
        "state_mean":  [...],             # shape (obs_dim,)
        "state_std":   [...],
        "action_mean": [...],             # shape (action_dim,)
        "action_std":  [...],
    },
}
```

To resume training from a checkpoint, reload with:

```python
ckpt = torch.load("outputs/checkpoints/last.pt", weights_only=False)
policy.load_state_dict(ckpt["model_state_dict"])
optimizer.load_state_dict(ckpt["optimizer_state_dict"])
```

---

## 7. Step 4 — Export Policy

Reads `outputs/checkpoints/best.pt` and writes three deployment artefacts:

```bash
uv run bc-export
```

### Produced files

| File | Format | Use case |
|------|--------|----------|
| `outputs/exports/policy_weights.pt` | Raw PyTorch state-dict | Fine-tuning, model inspection |
| `outputs/exports/policy_jit.pt` | TorchScript (traced) | **Isaac Lab** — load with `torch.jit.load()` |
| `outputs/exports/policy.onnx` | ONNX opset 17 | **MuJoCo**, onnxruntime, C++ inference |

The TorchScript and ONNX models wrap `InferenceWrapper`, which **embeds the
normalisation statistics** as registered buffers. No external pre-processing
is needed: pass raw observations and receive un-normalised actions.

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--checkpoint` | `outputs/checkpoints/best.pt` | Source checkpoint |
| `--output-dir` | `outputs/exports` | Destination folder |
| `--image-h` | *(from checkpoint)* | Override image height for trace |
| `--image-w` | *(from checkpoint)* | Override image width for trace |
| `--opset` | `17` | ONNX opset version |

```bash
# Export from a specific checkpoint to a custom location
uv run bc-export --checkpoint outputs/checkpoints/last.pt \
                 --output-dir outputs/exports/experiment-01
```

---

## 8. Output Directory Layout

```
outputs/
│
├── pick_and_place_episodes.json       # Step 1
│   └── { "episode_indices": [14, 15, ...] }
│
├── videos/                            # Step 2
│   ├── ep0014_observation_images_front.mp4
│   ├── ep0014_observation_images_wrist.mp4
│   └── ...
│
├── checkpoints/                       # Step 3
│   ├── best.pt     ← lowest val_loss  (INPUT for bc-export)
│   └── last.pt     ← most recent epoch
│
└── exports/                           # Step 4
    ├── policy_weights.pt   ← raw state-dict
    ├── policy_jit.pt       ← TorchScript  → Isaac Lab
    └── policy.onnx         ← ONNX graph   → MuJoCo / C++
```

> **Placing a custom checkpoint:** Drop any `best.pt`-compatible file
> (same dict structure — see [Checkpoint format](#checkpoint-format))
> into `outputs/checkpoints/` and run `uv run bc-export --checkpoint <path>`.

---

## 9. Isaac Lab Integration

Load the TorchScript policy in your Isaac Lab environment wrapper:

```python
import torch

# Load once, outside the step loop
device = torch.device("cuda")
policy = torch.jit.load("outputs/exports/policy_jit.pt").to(device).eval()

# Inside the environment step loop
def get_action(obs: dict) -> torch.Tensor:
    """
    obs["image"]: (B, 3, H, W) float32 in [0, 1]
    obs["state"]: (B, obs_dim) float32 — raw joint positions/velocities
    """
    with torch.no_grad():
        return policy(obs["image"].to(device), obs["state"].to(device))
```

> **Image format:** The `InferenceWrapper` expects images in `[0, 1]` float32
> range (the same range used during training). If your Isaac Lab camera sensor
> returns `[0, 255]` uint8 tensors, divide by `255.0` before calling `policy`.

---

## 10. MuJoCo Integration

Use `onnxruntime` to run the policy from Python (or any other ONNX-compatible
runtime / language):

```python
import numpy as np
import onnxruntime as ort

sess = ort.InferenceSession(
    "outputs/exports/policy.onnx",
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
)

def get_action(image_np: np.ndarray, state_np: np.ndarray) -> np.ndarray:
    """
    image_np: (1, 3, H, W) float32, values in [0, 1]
    state_np: (1, obs_dim) float32, raw joint values
    Returns:
    action_np: (1, action_dim) float32, un-normalised
    """
    return sess.run(
        output_names=["action"],
        input_feed={"image": image_np, "state": state_np},
    )[0]
```

---

## 11. Architecture Overview

```
                 ┌─────────────────────────────┐
  image (B,3,H,W)│       ImageEncoder (CNN)      │→ img_feat (B, img_latent_dim)
                 │  Conv+ReLU+Pool × 3           │
                 │  AdaptiveAvgPool(4,4)         │
                 │  Linear(128×16, latent_dim)   │
                 └─────────────────────────────┘
                              │
                              ▼
                    cat([img_feat, obs_feat])
                              │
                              ▼
                 ┌─────────────────────────────┐
                 │       PolicyHead (MLP)        │→ action (B, action_dim)
                 │  Linear → ReLU → Linear       │
                 └─────────────────────────────┘
                              ▲
                 ┌─────────────────────────────┐
  state (B, obs) │       ObsEncoder (MLP)        │→ obs_feat (B, obs_latent_dim)
                 │  Linear(obs_dim, 256)         │
                 │  ReLU                         │
                 │  Linear(256, latent_dim)      │
                 └─────────────────────────────┘
```

| Component | Default size | Purpose |
|-----------|-------------|---------|
| `ImageEncoder` | `img_latent_dim=256` | Visual perception |
| `ObsEncoder` | `obs_latent_dim=128` | Proprioception (joints/gripper) |
| `PolicyHead` | `256+128 → 256 → action_dim` | Action prediction |

Change `--img-latent-dim` and `--obs-latent-dim` in `bc-train` to scale the
model capacity.
