# Ethernet insertion, 2026-12-10

Fine-tune seven separate `pi05_base` policies using the existing Tool Holder
joint-position LoRA recipe. The user confirmed exterior camera **23404442**
(dataset `exterior_image_1_left`) with wrist **17471093**. The additional exterior
31078156 is stored in the dataset but is not a policy input.

The exact policy instruction, without trailing punctuation, is:

```text
Insert the Ethernet cable into the port
```

The shared dataset stores `Plug the Ethernet cable into the port`. These configs
override the text during training using `LeRobotDROIDJointPositionDataConfig.default_prompt`;
the same instruction is the fallback at inference. The source dataset is not modified.

## Data and selections

- Raw: `/iris/u/jasonyan/droid_uncalibrated/ethernet-2026-12-10/`
- `HF_LEROBOT_HOME=/iris/u/jasonyan/ethernet-vla-2026-12-10/lerobot`
- Repo ID: `jasonyan/droid_ethernet_20261210_jointpos`
- Labels: `/iris/u/jasonyan/ethernet-vla-2026-12-10/ethernet_labels.csv`
- Converted data: 85 successes, 42 full and 43 partial, 17,593 frames at 15 FPS.
- The relabeled failure `Thu_Dec_10_19:44:51_2026` is excluded.

The conversion retained the existing movement-enabled/not-skip-action mask:
19,369 raw steps minus 1,776 idle steps, with no extra action threshold and no
active steps lost to camera alignment. Actions store seven absolute joint targets
and one absolute gripper target. The training transform subtracts the same current
joint state from every arm target in a 16-step chunk. Serving restores absolute
joint targets; do not apply another delta conversion.

| Subset / submission order | Episodes | Full | Partial | Frames |
| --- | ---: | ---: | ---: | ---: |
| `observabilitypct80` | 68 | 42 | 26 | 14,169 |
| `observabilitypct60` | 51 | 42 | 9 | 10,925 |
| `observabilitypct40` | 34 | 34 | 0 | 7,446 |
| `full` | 85 | 42 | 43 | 17,593 |
| `randompct80` | 68 | 34 | 34 | 13,910 |
| `randompct60` | 51 | 24 | 27 | 10,424 |
| `randompct40` | 34 | 17 | 17 | 7,041 |

Labels join to source episode basenames with a full relative-path cross-check.
Human selection ranks full before partial, shuffling ties with seed 42. Random
selection takes prefixes of one seed-42 permutation. Both families are nested.
All percentages use 85 as denominator. Excluded episodes are not a validation set.
`lerobot_filtering_keys/ethernet_20261210_filters_manifest.json` records hashes,
source identities, exclusions, and exact selections.

## Training

Config pattern:
`pi05_base_droid_ethernet_20261210_jointpos_franka_stats_{subset}_low_mem_finetune`.

- `gemma_2b_lora` / `gemma_300m_lora`, horizon 16, padded action width 32.
- Batch 32, 20,000 optimizer updates, training seed 42, no EMA.
- AdamW; default 1,000-step warmup, peak 2.5e-5, cosine endpoint 2.5e-6 at 30,000.
- Training uses the [pretrained Franka quantile statistics](https://storage.googleapis.com/openpi-assets/checkpoints/pi05_base/assets/franka/norm_stats.json)
  at `assets/pi05_base_pretrained/franka/norm_stats.json`. The assets directory is outside Git.
  The expected SHA-256 is `ddb8b0dcb9d869b7a152310ded9848c27857471d2999f70fd145ce7017b8d84f`.
- Base parameters: `/iliad/u/tiangao/projects/openpi/data/openpi_cache/openpi-assets/checkpoints/pi05_base/params`.
- Save only the final checkpoint at step 19999 (`save_interval=20000`, `keep_period=None`),
  as requested. There are no intermediate recovery checkpoints.
- Each job: one H100/H200, 16 CPUs, 128 GiB RAM, 24-hour limit, `--resume` and an experiment lock.

From a fresh checkout on the cluster, run these commands from the OpenPI root to
rebuild the local selection manifest and validation report before submitting jobs.

```bash
export HF_LEROBOT_HOME=/iris/u/jasonyan/ethernet-vla-2026-12-10/lerobot
export OPENPI_DATA_HOME=/iliad/u/tiangao/projects/openpi/data/openpi_cache
.venv/bin/python examples/droid/ethernet_1210/build_filters.py
JAX_PLATFORMS=cpu .venv/bin/python examples/droid/ethernet_1210/validate_data.py
```

`build_filters.py` verifies the six committed index lists. `validate_data.py` checks all raw numeric
targets/states and frame masks, sampled staged/converted camera pixels, exact prompt
tokens, source/label hashes, pretrained statistics, delta round-trips, and all seven
actual `(16, 32)` model inputs. `validation.json` is written only after success.

`submit_jobs.py` submits human-label 80/60/40 first, then all-data and random 80/60/40.
Before each submission it compares equivalent `sbatch --test-only` estimates on:

- iris-hgx-1 / iris-hi / iris / H100
- iris-hgx-2 / iris-hi / iris / H200
- iliad-hgx-1 / iliad / iliad / H200

Each job is pinned to the selected allowed node. Human-label jobs are submitted
first. With final-only checkpoint saving, no completion dependency is needed for
the full/random jobs; actual start order is controlled by Slurm. Every job repeats
input/asset checks on its allocated node before training. `submitted_jobs.json`
records intent before submission, actual job IDs, commands, resource requests,
selection hashes, and scheduler probes. Do not rerun it blindly if this file exists.

Logs: `examples/droid/ethernet_1210/logs/train-<job_id>.log`.
Checkpoints: `checkpoints/<config>/<config>/<step>/`.

## Inference and robot evaluation

The robot client is `main_ethernet_joint_position.py`, also installed at
`/iris/u/tiangao/projects/droid/scripts/main_ethernet_joint_position.py`.
It follows `main_tool_in_holder_joint_position.py`: 15 Hz joint-position control,
eight actions executed per policy query, a 600-step rollout limit, Panda joint
limits, maximum per-step joint-target change of 0.2 radians, and binary gripper
commands with threshold 0.5. The policy predicts 16 actions; the client executes
the first eight before requesting another chunk.

Defaults are exterior `23404442`, wrist `17471093`, port `8123`, and the exact
instruction above. Camera `31078156` is ignored. Websocket actions are already
absolute joint targets after the server's inverse transform; the client does not
add the joint state again.

The client connects to the policy server, creates `RobotEnv` with `do_reset=False`,
and sets `env.reset_joints` to the recorded Ethernet arm pose. Before each rollout,
DROID's standard `env.reset()` opens the gripper and then moves the arm to that pose.
The policy controls the gripper from the first inference step onward.

All 85 demonstrations start with an **open gripper**. Both raw and first retained
frames have `observation/robot_state/gripper_position = 1.0` and
`action/gripper_position = 0.0`. Sending the observation value as a command would
close the gripper. The client passes the live observation to the policy unchanged.

The previous combined reset command triggered a Tensor serialization error in
panda4's remote Franky server. The standard DROID reset calls `update_joints`
directly. The remote server is outside this repository and still needs hardware verification.

The arm pose comes from raw frame 0 of fully observable
episode 20 (`Thu_Dec_10_19:17:36_2026`), the full-demo start closest to the median
joint vector across all 85 starts. The recorded joint angles in radians are:

```text
[-0.032995, -0.061594, -0.005814, -2.557581, 0.017018, 2.573849, 1.557736]
```

`initial_state.json` records the exact values, source trajectory, selection rule,
and collection-wide ranges. The robot script embeds these values, so evaluation
does not require access to the dataset. Match the cable and scene setup from
collection as well as the robot pose.

Once the selected final checkpoint has finished saving, start its policy server
from this OpenPI checkout on a GPU machine. For example, human-label 60%:

```bash
cd /iris/u/tiangao/projects/openpi
export OPENPI_DATA_HOME=/iliad/u/tiangao/projects/openpi/data/openpi_cache
export JAX_PLATFORMS=cuda
CONFIG=pi05_base_droid_ethernet_20261210_jointpos_franka_stats_observabilitypct60_low_mem_finetune
.venv/bin/python scripts/serve_policy.py --port 8123 \
  policy:checkpoint \
  --policy.config="$CONFIG" \
  --policy.dir="checkpoints/$CONFIG/$CONFIG/19999"
```

Replace `observabilitypct60` with `observabilitypct80`, `observabilitypct40`,
`full`, `randompct80`, `randompct60`, or `randompct40` to evaluate another run.
The config and checkpoint must refer to the same subset. Serving loads the saved
Franka normalization from the checkpoint.

On the robot machine, use the DROID Python environment and run:

```bash
cd /iris/u/tiangao/projects/droid
python scripts/main_ethernet_joint_position.py \
  --remote-host <POLICY_SERVER_IP> \
  --remote-port 8123 \
  --video-out-dir results/ethernet_1210/observabilitypct60
```

The client uses `RobotEnv(action_space="joint_position", gripper_action_space="position", do_reset=False)`.
It keeps Tool Holder's Ctrl+C handling, interactive success entry, and repeat-rollout
behavior. Videos are saved as `ethernet_joint_position_video_<timestamp>.mp4`
under the selected video directory's `success/` or `fail/` subdirectory. Evaluation
CSVs are saved under `results/eval_ethernet_joint_position_<timestamp>.csv`.

The shared OpenPI WebSocket client supports the older `websockets` versions used
by DROID: it passes `ping_interval=None` only when the installed synchronous
`connect()` API supports it. Older clients have no automatic keepalive; newer
clients have it disabled so the initial model compilation can finish. No package
upgrade is required for this compatibility fix.
