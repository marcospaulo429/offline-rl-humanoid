"""
Step 2 — Visual verification of filtered episodes (LeRobot v2.1 on Hub).

Downloads only the ``.mp4`` files for the requested episodes via ``hf_hub_download``.

Usage:
    uv run bc-visualize
    uv run bc-visualize --max-episodes 20
"""
import argparse
import json
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

from src.hub_v21 import download_meta_json, video_rel_path

DEFAULT_EPISODES_FILE = "outputs/pick_and_place_episodes.json"
DEFAULT_OUTPUT_DIR = "outputs/videos"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download episode videos to outputs/videos/ for visual inspection."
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
        help="Limit number of episodes downloaded",
    )
    args = parser.parse_args()

    episodes_file = Path(args.episodes_file)
    if not episodes_file.exists():
        raise FileNotFoundError(f"{episodes_file} not found. Run `uv run bc-filter` first.")

    data = json.loads(episodes_file.read_text())
    repo_id: str = data["repo_id"]
    episode_indices: list[int] = data["episode_indices"]

    if args.max_episodes is not None:
        episode_indices = episode_indices[: args.max_episodes]

    info = download_meta_json(repo_id)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {len(episode_indices)} video(s) from '{repo_id}'…")

    copied = 0
    for ep_idx in episode_indices:
        rel = video_rel_path(info, ep_idx)
        local = hf_hub_download(repo_id=repo_id, filename=rel, repo_type="dataset")
        dst = output_dir / f"ep{ep_idx:04d}_egocentric.mp4"
        shutil.copy2(local, dst)
        print(f"  [{ep_idx:04d}] {rel} → {dst.name}")
        copied += 1

    print(f"\nDone. Saved {copied} file(s) under {output_dir.resolve()}/")


if __name__ == "__main__":
    main()
