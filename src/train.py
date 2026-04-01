"""
Step 3 — Behaviour Cloning training loop.

Reads the episode-index JSON produced by bc-filter, builds BCDataset and
BCPolicy, trains with MSE loss, logs every batch to Weights & Biases, and
saves two checkpoints:
    outputs/checkpoints/best.pt   — lowest validation loss (used by bc-export)
    outputs/checkpoints/last.pt   — most recent epoch

The checkpoint format is a plain dict that stores everything needed to
reconstruct the model and InferenceWrapper at export time without re-loading
the dataset.

Usage:
    uv run bc-train
    uv run bc-train --epochs 100 --lr 3e-4 --batch-size 64
    uv run bc-train --no-wandb   # skip W&B logging
"""
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import wandb
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from src.dataset import BCDataset
from src.model import BCPolicy

DEFAULT_EPISODES_FILE = "outputs/pick_and_place_episodes.json"
DEFAULT_CHECKPOINT_DIR = "outputs/checkpoints"


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Train BC policy on filtered pick-and-place episodes."
    )
    p.add_argument("--episodes-file", default=DEFAULT_EPISODES_FILE)
    p.add_argument("--checkpoint-dir", default=DEFAULT_CHECKPOINT_DIR)
    p.add_argument("--image-key", default=None,
                   help="Camera key to use. Defaults to first video key in dataset.")
    # Architecture
    p.add_argument("--img-latent-dim", type=int, default=256)
    p.add_argument("--obs-latent-dim", type=int, default=128)
    # Optimisation
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--val-split", type=float, default=0.1,
                   help="Fraction of frames held out for validation.")
    p.add_argument("--num-workers", type=int, default=4)
    # W&B
    p.add_argument("--wandb-project", default="bc-humanoid")
    p.add_argument("--wandb-run-name", default=None)
    p.add_argument("--no-wandb", action="store_true",
                   help="Disable Weights & Biases logging.")
    return p


def train_epoch(
    policy: BCPolicy,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    desc: str,
) -> float:
    policy.train()
    total_loss = 0.0
    for image, state, action in tqdm(loader, desc=desc, leave=False):
        image = image.to(device, non_blocking=True)
        state = state.to(device, non_blocking=True)
        action = action.to(device, non_blocking=True)

        pred = policy(image, state)
        loss = criterion(pred, action)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def eval_epoch(
    policy: BCPolicy,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    policy.eval()
    total_loss = 0.0
    for image, state, action in loader:
        image = image.to(device, non_blocking=True)
        state = state.to(device, non_blocking=True)
        action = action.to(device, non_blocking=True)
        total_loss += criterion(policy(image, state), action).item()
    return total_loss / len(loader)


def build_checkpoint(
    policy: BCPolicy,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_loss: float,
    args: argparse.Namespace,
    dataset: BCDataset,
) -> dict:
    """Build the checkpoint dict that export_policy.py will consume."""
    stats = dataset.norm_stats
    return {
        "epoch": epoch,
        "val_loss": val_loss,
        "model_state_dict": policy.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": {
            "obs_dim": dataset.obs_dim,
            "action_dim": dataset.action_dim,
            "img_latent_dim": args.img_latent_dim,
            "obs_latent_dim": args.obs_latent_dim,
            "image_key": dataset.image_key,
            "image_shape": list(dataset.image_shape),
        },
        "norm_stats": {k: v.tolist() for k, v in stats.items()},
    }


def main() -> None:
    args = build_arg_parser().parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ------------------------------------------------------------------ #
    # Dataset
    # ------------------------------------------------------------------ #
    print(f"Loading dataset from {args.episodes_file}…")
    dataset = BCDataset.from_json(args.episodes_file, image_key=args.image_key)
    print(
        f"  Frames       : {len(dataset)}\n"
        f"  obs_dim      : {dataset.obs_dim}\n"
        f"  action_dim   : {dataset.action_dim}\n"
        f"  image_shape  : {dataset.image_shape}\n"
        f"  image_key    : {dataset.image_key}"
    )

    val_size = max(1, int(len(dataset) * args.val_split))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    loader_kwargs = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)

    # ------------------------------------------------------------------ #
    # Model
    # ------------------------------------------------------------------ #
    policy = BCPolicy(
        obs_dim=dataset.obs_dim,
        action_dim=dataset.action_dim,
        img_latent_dim=args.img_latent_dim,
        obs_latent_dim=args.obs_latent_dim,
    ).to(device)

    total_params = sum(p.numel() for p in policy.parameters())
    print(f"  Model params : {total_params:,}")

    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)
    criterion = nn.MSELoss()

    # ------------------------------------------------------------------ #
    # W&B
    # ------------------------------------------------------------------ #
    use_wandb = not args.no_wandb
    if use_wandb:
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name,
            config=vars(args),
        )
        wandb.watch(policy, log_freq=100)

    # ------------------------------------------------------------------ #
    # Training loop
    # ------------------------------------------------------------------ #
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(
            policy, train_loader, optimizer, criterion, device,
            desc=f"Epoch {epoch}/{args.epochs} [train]",
        )
        val_loss = eval_epoch(policy, val_loader, criterion, device)

        print(f"Epoch {epoch:03d} | train={train_loss:.4f}  val={val_loss:.4f}")

        if use_wandb:
            wandb.log({"train/loss": train_loss, "val/loss": val_loss, "epoch": epoch})

        ckpt = build_checkpoint(policy, optimizer, epoch, val_loss, args, dataset)
        torch.save(ckpt, ckpt_dir / "last.pt")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(ckpt, ckpt_dir / "best.pt")
            marker = "  ← best"
        else:
            marker = ""
        print(f"           | best_val={best_val_loss:.4f}{marker}")

    if use_wandb:
        wandb.finish()

    print(f"\nTraining complete.")
    print(f"  Best val loss : {best_val_loss:.4f}")
    print(f"  Checkpoints   : {ckpt_dir.resolve()}/best.pt  (use with bc-export)")


if __name__ == "__main__":
    main()
