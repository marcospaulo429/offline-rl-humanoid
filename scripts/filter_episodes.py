"""
Step 1 — Filter pick-and-place episodes from the dataset metadata (LeRobot v2.1 on Hub).

Uses only ``huggingface_hub`` + ``meta/*.jsonl`` — no ``lerobot`` runtime required.
Modern ``lerobot`` wheels target dataset format v3.0 and do not load v2.1 hubs.

Usage:
    uv run bc-filter
    uv run bc-filter --task "pick and place" --output outputs/pick_and_place_episodes.json
"""
import argparse
import json
from pathlib import Path

from src.hub_v21 import filter_episode_indices_by_task_substring

REPO_ID = "USC-PSI-Lab/humanoid-everyday"
# Task labels on Hub look like ``Basic/pick_a_...`` / ``HRI/pick_up_...`` — there is no literal "pick and place" string.
DEFAULT_TASK = "Basic/pick"
DEFAULT_OUTPUT = "outputs/pick_and_place_episodes.json"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Filter pick-and-place episodes from LeRobot v2.1 metadata on the Hub."
    )
    parser.add_argument("--repo-id", default=REPO_ID, help="HuggingFace dataset repo id")
    parser.add_argument("--task", default=DEFAULT_TASK, help="Task substring to match")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output JSON path")
    args = parser.parse_args()

    print(f"Fetching metadata from '{args.repo_id}' (meta/*.jsonl via Hub API)…")
    episode_indices, matched_tasks = filter_episode_indices_by_task_substring(
        args.repo_id, args.task
    )

    print(f"  Matched task labels: {len(matched_tasks)}")
    print(f"\n  Found {len(episode_indices)} matching episodes")
    if episode_indices:
        print(f"  Index range       : {episode_indices[0]} – {episode_indices[-1]}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "repo_id": args.repo_id,
        "task_query": args.task,
        "matched_tasks": matched_tasks,
        "num_episodes": len(episode_indices),
        "episode_indices": episode_indices,
    }
    output_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved episode index list → {output_path}")


if __name__ == "__main__":
    main()
