"""Validate raw targets, labels, camera mapping, prompts, and actual OpenPI inputs."""

import argparse
import copy
import dataclasses
import datetime
import io
import json
import os
from pathlib import Path

from experiment import DATA_HOME
from experiment import DATASET
from experiment import MANIFEST
from experiment import PROMPT
from experiment import REPO_ID
from experiment import SUBSETS
from experiment import VALIDATION
from experiment import build_selection
from experiment import config_name
from experiment import filter_path
from experiment import provenance
from experiment import sha256


def snapshot(cfg):
    return {
        "name": cfg.name,
        "model": dataclasses.asdict(cfg.model),
        "data": dataclasses.asdict(cfg.data),
        "initializer": cfg.weight_loader.params_path,
        "optimizer": dataclasses.asdict(cfg.optimizer),
        "lr_schedule": dataclasses.asdict(cfg.lr_schedule),
        "batch_size": cfg.batch_size,
        "num_train_steps": cfg.num_train_steps,
        "seed": cfg.seed,
        "ema_decay": cfg.ema_decay,
        "save_interval": cfg.save_interval,
        "keep_period": cfg.keep_period,
        "num_workers": cfg.num_workers,
        "policy_metadata": cfg.policy_metadata,
    }


def validate_sources(manifest):
    import h5py
    import numpy as np
    from PIL import Image
    import pyarrow.parquet as pq

    steps = [json.loads(line) for line in (DATASET / "source_steps.jsonl").read_text().splitlines()]
    assert len(steps) == 85
    image_examples = {0, 10, 42, 84}
    numeric_columns = ["actions", "joint_position", "gripper_position", "episode_index", "frame_index", "task_index"]
    raw_count = idle_count = frames = 0
    for episode in manifest["episode_labels"]:
        index = episode["episode_index"]
        entry = steps[index]
        assert entry["episode_index"] == index
        assert entry["raw_episode"] == episode["raw_episode"]
        retained = np.asarray(entry["source_steps"], dtype=np.int64)
        parquet = DATASET / f"data/chunk-000/episode_{index:06d}.parquet"
        rows = pq.read_table(parquet, columns=numeric_columns).to_pydict()
        assert len(rows["actions"]) == episode["frames"] == len(retained)
        assert set(rows["episode_index"]) == {index}
        assert set(rows["task_index"]) == {0}
        assert rows["frame_index"] == list(range(episode["frames"]))
        with h5py.File(episode["trajectory_path"], "r") as raw:
            obs = raw["observation"]
            enabled = obs["controller_info/movement_enabled"][:].astype(bool)
            skip_key = (
                "controller_info/skip_action" if "skip_action" in obs["controller_info"] else "timestamp/skip_action"
            )
            skipped = obs[skip_key][:].astype(bool)
            np.testing.assert_array_equal(retained, np.flatnonzero(enabled & ~skipped))
            expected_actions = np.column_stack(
                (raw["action/joint_position"][:][retained], raw["action/gripper_position"][:][retained])
            )
            np.testing.assert_allclose(rows["actions"], expected_actions, rtol=0, atol=1e-6)
            np.testing.assert_allclose(
                rows["joint_position"], obs["robot_state/joint_positions"][:][retained], rtol=0, atol=1e-6
            )
            np.testing.assert_allclose(
                np.asarray(rows["gripper_position"]).reshape(-1),
                obs["robot_state/gripper_position"][:][retained].reshape(-1),
                rtol=0,
                atol=1e-6,
            )
            assert len(enabled) == episode["raw_steps"]
            raw_count += len(enabled)
            idle_count += int((~(enabled & ~skipped)).sum())
        for key in ("actions", "joint_position", "gripper_position"):
            assert np.isfinite(rows[key]).all()
        assert episode["unmatched_active_steps"] == 0
        if index in image_examples:
            cameras = ["exterior_image_1_left", "exterior_image_2_left", "wrist_image_left"]
            images = pq.read_table(parquet, columns=cameras)
            with np.load(DATA_HOME.parent / f"staged/episode_{index:06d}.npz", allow_pickle=False) as stage:
                for key in cameras:
                    offsets = stage[f"{key}_offsets"]
                    png = stage[f"{key}_png"]
                    for frame in (0, episode["frames"] // 2, episode["frames"] - 1):
                        stored = images[key][frame].as_py()
                        a = np.asarray(Image.open(io.BytesIO(stored["bytes"])))
                        b = np.asarray(Image.open(io.BytesIO(png[offsets[frame] : offsets[frame + 1]].tobytes())))
                        np.testing.assert_array_equal(a, b)
        frames += episode["frames"]
        if (index + 1) % 10 == 0:
            print(f"Validated raw actions/state: {index + 1}/85 episodes", flush=True)
    assert (raw_count, idle_count, frames) == (19369, 1776, 17593)
    return {
        "episodes": 85,
        "raw_steps": raw_count,
        "idle_steps": idle_count,
        "frames": frames,
        "unmatched_active_steps": 0,
        "camera_parity_episodes": sorted(image_examples),
    }


def validate_configs(manifest, subsets):
    import numpy as np

    from openpi import transforms
    from openpi.policies.droid_policy import _parse_image
    from openpi.training import config
    from openpi.training import data_loader

    results = {}
    for subset in subsets:
        cfg = config.get_config(config_name(subset))
        assert isinstance(cfg.data, config.LeRobotDROIDJointPositionDataConfig)
        assert cfg.data.repo_id == REPO_ID
        assert cfg.data.default_prompt == PROMPT
        assert cfg.data.base_config.prompt_from_task is False
        assert cfg.policy_metadata["exterior_camera_id"] == "23404442"
        assert cfg.policy_metadata["wrist_camera_id"] == "17471093"
        assert cfg.model.pi05
        assert cfg.model.action_horizon == 16
        assert cfg.model.action_dim == 32
        assert (cfg.model.paligemma_variant, cfg.model.action_expert_variant) == ("gemma_2b_lora", "gemma_300m_lora")
        assert (cfg.num_train_steps, cfg.batch_size, cfg.seed, cfg.ema_decay) == (20000, 32, 42, None)
        assert cfg.save_interval == cfg.num_train_steps == 20000
        assert cfg.keep_period is None
        weights = Path(cfg.weight_loader.params_path)
        assert weights.is_dir()
        assert (weights / "_METADATA").is_file()
        assert (weights / "manifest.ocdbt").is_file()
        data = cfg.data.create(cfg.assets_dirs, cfg.model)
        assert data.asset_id == "franka"
        assert data.use_quantile_norm
        assert data.norm_stats is not None
        dataset = data_loader.create_torch_dataset(data, cfg.model.action_horizon, cfg.model)
        expected = manifest["filters"][subset]
        assert len(dataset) == expected["frames"]
        sample = dataset[0]
        assert int(sample["episode_index"]) == expected["episode_indices"][0]
        # Deliberately supply the old task text: the training repack must discard it.
        sample["prompt"] = "Plug the Ethernet cable into the port"
        prepared = transforms.compose((*data.repack_transforms.inputs, *data.data_transforms.inputs))(
            copy.deepcopy(sample)
        )
        assert str(prepared["prompt"]) == PROMPT
        state = np.concatenate((np.asarray(sample["joint_position"]), np.asarray(sample["gripper_position"]).reshape(1)))
        actions = np.asarray(sample["actions"])
        expected_delta = actions.copy()
        expected_delta[:, :7] -= state[None, :7]
        np.testing.assert_allclose(prepared["actions"], expected_delta, rtol=0, atol=1e-6)
        np.testing.assert_array_equal(prepared["image"]["base_0_rgb"], _parse_image(sample["exterior_image_1_left"]))
        np.testing.assert_array_equal(prepared["image"]["left_wrist_0_rgb"], _parse_image(sample["wrist_image_left"]))
        assert not prepared["image_mask"]["right_wrist_0_rgb"]
        assert not prepared["image"]["right_wrist_0_rgb"].any()
        restored = transforms.compose(data.data_transforms.outputs)({"state": state, "actions": expected_delta.copy()})
        np.testing.assert_allclose(restored["actions"], actions, rtol=0, atol=1e-6)
        normalized = transforms.Normalize(data.norm_stats, use_quantiles=True)(copy.deepcopy(prepared))
        unnormalized = transforms.Unnormalize(data.norm_stats, use_quantiles=True)(copy.deepcopy(normalized))
        np.testing.assert_allclose(unnormalized["actions"], expected_delta, rtol=0, atol=2e-5)
        token_transform = next(t for t in data.model_transforms.inputs if isinstance(t, transforms.TokenizePrompt))
        expected_tokens, expected_mask = token_transform.tokenizer.tokenize(PROMPT, normalized["state"].copy())
        final = transforms.compose(data.model_transforms.inputs)(normalized)
        assert final["actions"].shape == (16, 32)
        assert final["state"].shape == (32,)
        assert np.isfinite(final["actions"]).all()
        assert final["image"]["base_0_rgb"].shape == (224, 224, 3)
        np.testing.assert_array_equal(final["tokenized_prompt"], expected_tokens)
        np.testing.assert_array_equal(final["tokenized_prompt_mask"], expected_mask)
        assert final["tokenized_prompt_mask"].any()
        # Existing joint-position tasks must still receive their task-derived prompt.
        if subset == subsets[0]:
            legacy = dataclasses.replace(cfg.data, default_prompt=None).create(cfg.assets_dirs, cfg.model)
            old = transforms.compose((*legacy.repack_transforms.inputs, *legacy.data_transforms.inputs))(
                copy.deepcopy(sample)
            )
            assert old["prompt"] == sample["prompt"]
        results[subset] = {
            "config": snapshot(cfg),
            "frames": len(dataset),
            "action_shape": [16, 32],
            "normalization_sha256": sha256(Path(cfg.data.assets.assets_dir) / "franka/norm_stats.json"),
            "pretrained_metadata_sha256": sha256(weights / "_METADATA"),
        }
        print(f"Validated {cfg.name}: {len(dataset)} frames, prompt={PROMPT!r}, actions=(16, 32)", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset", choices=SUBSETS)
    parser.add_argument(
        "--preflight", action="store_true", help="Recheck provenance and model inputs using the saved full audit"
    )
    args = parser.parse_args()
    assert Path(os.environ["HF_LEROBOT_HOME"]) == DATA_HOME
    assert os.environ.get("JAX_PLATFORMS") == "cpu"
    manifest = build_selection()
    assert json.loads(MANIFEST.read_text()) == manifest
    assert manifest["provenance_sha256"] == provenance()
    for subset in SUBSETS:
        if subset != "full":
            assert json.loads(filter_path(subset).read_text()) == manifest["filters"][subset]["episode_indices"]
    for family in ("observability", "random"):
        sets = [set(manifest["filters"][f"{family}pct{pct}"]["episode_indices"]) for pct in (40, 60, 80)]
        assert sets[0] < sets[1] < sets[2]
    assert json.loads((DATASET / "source_manifest.json").read_text())["camera_ids"] == {
        "exterior_image_1_left": "23404442",
        "exterior_image_2_left": "31078156",
        "wrist_image_left": "17471093",
    }
    selected = [args.subset] if args.subset else list(SUBSETS)
    if args.preflight:
        saved = json.loads(VALIDATION.read_text())
        assert saved["status"] == "passed"
        assert saved["provenance_sha256"] == provenance()
        assert saved["selection_manifest_sha256"] == sha256(MANIFEST)
        results = validate_configs(manifest, selected)
        for subset in selected:
            # Dataclass tuples are JSON lists in the persisted validation record.
            assert json.loads(json.dumps(results[subset])) == saved["configs"][subset]
        print("Ethernet preflight passed", flush=True)
        return
    assert args.subset is None, "The full audit must validate all seven configs"
    sources = validate_sources(manifest)
    results = validate_configs(manifest, selected)
    report = {
        "status": "passed",
        "validated_at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "provenance_sha256": provenance(),
        "selection_manifest_sha256": sha256(MANIFEST),
        "camera_selection": "User confirmed exterior 23404442 with wrist 17471093",
        "raw_data": sources,
        "configs": results,
    }
    VALIDATION.write_text(json.dumps(report, indent=2) + "\n")
    print("All seven Ethernet configs and all 85 raw trajectories validated", flush=True)


if __name__ == "__main__":
    main()
