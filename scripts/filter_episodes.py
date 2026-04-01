"""
Step 1 — Filter pick-and-place episodes from the dataset metadata.

Downloads ONLY the meta/ folder (~few KB) to discover episode indices before
pulling any heavy video or parquet files.

Usage:
    uv run bc-filter
    uv run bc-filter --task "pick and place" --output outputs/pick_and_place_episodes.json
"""
import argparse
import json
from pathlib import Path

from lerobot.common.datasets.lerobot_dataset import LeRobotDatasetMetadata

REPO_ID = "USC-PSI-Lab/humanoid-everyday"
DEFAULT_TASK = "pick and place"
DEFAULT_OUTPUT = "outputs/pick_and_place_episodes.json"


def filter_episodes(
    repo_id: str,
    task_query: str,
) -> tuple[list[int], dict[str, int]]:
    """
    Load only the meta/ directory and return episode indices whose task label
    contains *task_query* (case-insensitive substring match).

    Returns:
        episode_indices: sorted list of matching episode indices
        matched_tasks: {task_string: task_index} for every matched task label
    """
    print(f"Fetching metadata from '{repo_id}' (meta/ only)…")
    meta = LeRobotDatasetMetadata(repo_id)

    print(f"  Total episodes : {meta.total_episodes}")
    print(f"  Total tasks    : {meta.total_tasks}")

    # Find all task labels that contain the query (case-insensitive)
    query_lower = task_query.lower()
    matched_tasks = {
        task_str: task_idx
        for task_str, task_idx in meta.task_to_task_index.items()
        if query_lower in task_str.lower()
    }

    if not matched_tasks:
        available = list(meta.tasks.values())
        raise ValueError(
            f"No task matching '{task_query}' found.\n"
            f"Available tasks (sample): {available[:20]}"
        )

    matched_task_indices = set(matched_tasks.values())
    print(f"  Matched tasks  : {matched_tasks}")

    episode_indices: list[int] = []
    for ep_idx, ep in meta.episodes.items():
        ep_task_indices = {
            meta.task_to_task_index[t]
            for t in ep["tasks"]
            if t in meta.task_to_task_index
        }
        if ep_task_indices & matched_task_indices:
            episode_indices.append(ep_idx)

    return sorted(episode_indices), matched_tasks


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Filter pick-and-place episodes from LeRobot dataset metadata."
    )
    parser.add_argument("--repo-id", default=REPO_ID, help="HuggingFace dataset repo id")
    parser.add_argument("--task", default=DEFAULT_TASK, help="Task substring to match")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output JSON path")
    args = parser.parse_args()

    episode_indices, matched_tasks = filter_episodes(args.repo_id, args.task)

    print(f"\n  Found {len(episode_indices)} matching episodes")
    if episode_indices:
        print(f"  Index range    : {episode_indices[0]} – {episode_indices[-1]}")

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
