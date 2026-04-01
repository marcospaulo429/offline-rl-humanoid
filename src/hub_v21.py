"""
Helpers for LeRobot *v2.1* datasets on the Hugging Face Hub (e.g. humanoid-everyday).

Modern ``lerobot`` (>=0.5) targets dataset format v3.0 and cannot load v2.1 hubs
without conversion. Steps 1–2 and our BC loader therefore use the Hub API and
parquet/video files directly.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

# ---------------------------------------------------------------------------
# Paths & downloads
# ---------------------------------------------------------------------------


def download_meta_json(repo_id: str, filename: str = "meta/info.json") -> dict[str, Any]:
    path = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset")
    return json.loads(Path(path).read_text())


def download_meta_text_lines(repo_id: str, filename: str) -> list[str]:
    path = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset")
    return Path(path).read_text().splitlines()


def episode_data_rel_path(info: dict[str, Any], episode_index: int) -> str:
    """Relative path to the episode parquet file inside the dataset repo."""
    chunk_size: int = int(info["chunks_size"])
    chunk = episode_index // chunk_size
    return info["data_path"].format(episode_chunk=chunk, episode_index=episode_index)


def video_rel_path(info: dict[str, Any], episode_index: int) -> str:
    """Relative path to the egocentric RGB video (v2.1 humanoid-everyday layout)."""
    chunk_size: int = int(info["chunks_size"])
    chunk = episode_index // chunk_size
    return info["video_path"].format(episode_chunk=chunk, episode_index=episode_index)


# ---------------------------------------------------------------------------
# Filter (tasks.jsonl + episodes.jsonl)
# ---------------------------------------------------------------------------


def load_tasks_mapping(repo_id: str) -> dict[int, str]:
    """task_index -> task string"""
    lines = download_meta_text_lines(repo_id, "meta/tasks.jsonl")
    out: dict[int, str] = {}
    for line in lines:
        if not line.strip():
            continue
        row = json.loads(line)
        out[int(row["task_index"])] = str(row["task"])
    return out


def filter_episode_indices_by_task_substring(
    repo_id: str,
    task_query: str,
) -> tuple[list[int], dict[str, int]]:
    """
    Return episode indices whose task label (from tasks.jsonl) matches *task_query*
    (case-insensitive substring), using episode rows from meta/episodes.jsonl.

    Episodes store ``tasks`` as a list of *task indices* (ints), not strings.
    """
    query_lower = task_query.lower()
    tasks_map = load_tasks_mapping(repo_id)

    matched_labels: dict[str, int] = {}
    matched_indices: set[int] = set()
    for ti, label in tasks_map.items():
        if query_lower in label.lower():
            matched_labels[label] = ti
            matched_indices.add(ti)

    if not matched_indices:
        sample = list(tasks_map.values())[:30]
        raise ValueError(
            f"No task matching '{task_query}' found.\n" f"Example task strings: {sample}"
        )

    lines = download_meta_text_lines(repo_id, "meta/episodes.jsonl")
    episode_indices: list[int] = []
    for line in lines:
        if not line.strip():
            continue
        ep = json.loads(line)
        ep_task_ids = set(int(x) for x in ep.get("tasks", []))
        if ep_task_ids & matched_indices:
            episode_indices.append(int(ep["episode_index"]))

    return sorted(episode_indices), matched_labels
