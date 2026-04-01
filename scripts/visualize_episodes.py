"""
Step 2 — Visual verification of filtered pick-and-place episodes.

Reads the JSON produced by filter_episodes.py, downloads only the video files
for those episodes, and copies them into outputs/videos/ for easy inspection.

Usage:
    uv run bc-visualize
    uv run bc-visualize --episodes-file outputs/pick_and_place_episodes.json \\
                        --output-dir outputs/videos \\
                        --max-episodes 20
"""
import argparse
import json
import shutil
from pathlib import Path

from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

DEFAULT_EPISODES_FILE = "outputs/pick_and_place_episodes.json"
DEFAULT_OUTPUT_DIR = "outputs/videos"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Copy episode videos to outputs/videos/ for visual inspection."
    )
    parser.add_argument(
        "--episodes-file",
        default=DEFAULT_EPISODES_FILE,
        help="JSON produced by bc-filter",
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help="Destination folder for copied .mp4 files",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help="Limit number of episodes copied (useful for a quick sanity check)",
    )
    args = parser.parse_args()

    episodes_file = Path(args.episodes_file)
    if not episodes_file.exists():
        raise FileNotFoundError(
            f"{episodes_file} not found. Run `uv run bc-filter` first."
        )

    data = json.loads(episodes_file.read_text())
    repo_id: str = data["repo_id"]
    episode_indices: list[int] = data["episode_indices"]

    if args.max_episodes is not None:
        episode_indices = episode_indices[: args.max_episodes]

    print(f"Loading {len(episode_indices)} episode(s) from '{repo_id}'…")
    print("  (Only the corresponding .mp4 files will be downloaded)")
    ds = LeRobotDataset(repo_id, episodes=episode_indices)

    if not ds.meta.video_keys:
        print("WARNING: dataset has no video keys — nothing to copy.")
        return

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    for ep_idx in episode_indices:
        for vid_key in ds.meta.video_keys:
            src: Path = ds.root / ds.meta.get_video_file_path(ep_idx, vid_key)
            if not src.exists():
                print(f"  MISSING: {src}")
                continue
            # Flatten key path separators to underscores for a clean filename
            safe_key = vid_key.replace("/", "_").replace(".", "_")
            dst = output_dir / f"ep{ep_idx:04d}_{safe_key}.mp4"
            shutil.copy2(src, dst)
            print(f"  [{ep_idx:04d}] {vid_key} → {dst.name}")
            copied += 1

    print(
        f"\nDone. Copied {copied} video(s) "
        f"({len(episode_indices)} episode(s) × {len(ds.meta.video_keys)} camera(s))"
    )
    print(f"Videos are in: {output_dir.resolve()}/")


if __name__ == "__main__":
    main()
