"""Paths and reproducible episode selection for Ethernet insertion."""

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DATA_HOME = Path("/iris/u/jasonyan/ethernet-vla-2026-12-10/lerobot")
REPO_ID = "jasonyan/droid_ethernet_20261210_jointpos"
DATASET = DATA_HOME / REPO_ID
LABELS = DATA_HOME.parent / "ethernet_labels.csv"
RAW_ROOT = Path("/iris/u/jasonyan/droid_uncalibrated/ethernet-2026-12-10")
PROMPT = "Insert the Ethernet cable into the port"
CONFIG_PREFIX = "pi05_base_droid_ethernet_20261210_jointpos_franka_stats"
FILTERS = HERE / "lerobot_filtering_keys"
MANIFEST = FILTERS / "ethernet_20261210_filters_manifest.json"
VALIDATION = HERE / "validation.json"
SUBSETS = (
    "observabilitypct80",
    "observabilitypct60",
    "observabilitypct40",
    "full",
    "randompct80",
    "randompct60",
    "randompct40",
)
SEED = 42


def config_name(subset):
    if subset not in SUBSETS:
        raise ValueError(f"Unknown subset: {subset}")
    return f"{CONFIG_PREFIX}_{subset}_low_mem_finetune"


def filter_path(subset):
    return FILTERS / f"ethernet_20261210_{subset}_episode_indices.json"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def provenance():
    paths = [
        LABELS,
        DATASET / "source_manifest.json",
        DATASET / "source_steps.jsonl",
        DATASET / "meta/info.json",
        DATASET / "meta/tasks.jsonl",
    ]
    return {str(path): sha256(path) for path in paths}


def build_selection():
    source = json.loads((DATASET / "source_manifest.json").read_text())
    info = json.loads((DATASET / "meta/info.json").read_text())
    episodes = source["episodes"]
    with LABELS.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    by_name = {}
    for row in rows:
        name = Path(row["episode_id"].strip()).name
        if name in by_name:
            raise ValueError(f"Duplicate source episode basename: {name}")
        by_name[name] = row
    if [e["episode_index"] for e in episodes] != list(range(85)):
        raise ValueError("Expected 85 contiguous LeRobot episode indices")
    if info["total_episodes"] != 85 or info["total_frames"] != 17593 or info["fps"] != 15:
        raise ValueError("Unexpected dataset size or frame rate")
    if source["repo_id"] != REPO_ID or Path(source["source"]["raw_root"]) != RAW_ROOT:
        raise ValueError("Unexpected dataset provenance")
    matched = []
    for episode in episodes:
        name = Path(episode["raw_episode"]).name
        row = by_name[name]
        if (
            row["episode_id"].strip() != episode["raw_episode"]
            or row["outcome"].strip() != "success"
            or row["observability"].strip() != episode["observability"]
        ):
            raise ValueError(f"Label/source mismatch: {name}")
        matched.append(
            {
                **episode,
                "episode_name": name,
                "trajectory_path": str(RAW_ROOT / episode["raw_episode"] / "trajectory.h5"),
            }
        )
    if len({e["episode_name"] for e in matched}) != 85:
        raise ValueError("Duplicate source names in converted data")
    if Counter(e["observability"] for e in matched) != {"full": 42, "partial": 43}:
        raise ValueError("Expected 42 full and 43 partial demonstrations")
    selected_names = {e["episode_name"] for e in matched}
    excluded = [row for name, row in by_name.items() if name not in selected_names]
    if any(row["outcome"].strip() != "failure" for row in excluded):
        raise ValueError("A successful labeled trajectory is absent from the dataset")

    order = list(range(85))
    random.Random(SEED).shuffle(order)
    rng = random.Random(SEED)
    ranked = []
    for label in ("full", "partial"):
        tied = [e["episode_index"] for e in matched if e["observability"] == label]
        rng.shuffle(tied)
        ranked.extend(tied)
    filters = {}
    for subset in SUBSETS:
        if subset == "full":
            indices = list(range(85))
        else:
            kind, pct = subset.split("pct")
            count = int(85 * int(pct) / 100 + 0.5)
            indices = sorted((ranked if kind == "observability" else order)[:count])
        filters[subset] = {
            "config": config_name(subset),
            "episode_indices": indices,
            "episodes": len(indices),
            "frames": sum(matched[i]["frames"] for i in indices),
            "label_counts": dict(Counter(matched[i]["observability"] for i in indices)),
        }
    return {
        "format_version": 1,
        "dataset": REPO_ID,
        "data_home": str(DATA_HOME),
        "prompt": PROMPT,
        "stored_prompt": source["prompt"],
        "provenance_sha256": provenance(),
        "seed": SEED,
        "percentage_denominator": 85,
        "rounding": "nearest integer, half up",
        "join": "label episode_id basename == manifest raw_episode basename; full relative path cross-checked",
        "observability_order": "full before partial; seed-42 shuffle within each tier",
        "random_order": "prefixes of one seed-42 permutation",
        "episode_labels": matched,
        "excluded_failure_labels": excluded,
        "filters": filters,
    }


def write_once(path, value):
    payload = json.dumps(value, indent=2) + "\n"
    if path.exists():
        if path.read_text() != payload:
            raise FileExistsError(f"Refusing to change existing artifact: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload)
