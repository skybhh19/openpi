"""See _CONFIGS for the list of available configs."""

import abc
from collections.abc import Sequence
import dataclasses
import difflib
import logging
import pathlib
from typing import Any, Literal, Protocol, TypeAlias

import etils.epath as epath
import flax.nnx as nnx
from typing_extensions import override
import tyro

import openpi.models.model as _model
import openpi.models.pi0_config as pi0_config
import openpi.models.pi0_fast as pi0_fast
import openpi.models.tokenizer as _tokenizer
import openpi.policies.aloha_policy as aloha_policy
import openpi.policies.droid_policy as droid_policy
import openpi.policies.libero_policy as libero_policy
import openpi.policies.robomimic_policy as robomimic_policy
import openpi.shared.download as _download
import openpi.shared.normalize as _normalize
import openpi.training.droid_rlds_dataset as droid_rlds_dataset
import openpi.training.misc.polaris_config as polaris_config
import openpi.training.misc.roboarena_config as roboarena_config
import openpi.training.optimizer as _optimizer
import openpi.training.weight_loaders as weight_loaders
import openpi.transforms as _transforms

ModelType: TypeAlias = _model.ModelType
# Work around a tyro issue with using nnx.filterlib.Filter directly.
Filter: TypeAlias = nnx.filterlib.Filter


@dataclasses.dataclass(frozen=True)
class AssetsConfig:
    """Determines the location of assets (e.g., norm stats) that will be used to set up the data pipeline.

    These assets will be replicated inside the checkpoint under the `assets/asset_id` directory.

    This can be used to load assets from a different checkpoint (e.g., base model checkpoint) or some other
    centralized location. For example, to load the norm stats for the Trossen robot from the base model checkpoint
    during fine-tuning, use:

    ```
    AssetsConfig(
        assets_dir="gs://openpi-assets/checkpoints/pi0_base/assets",
        asset_id="trossen",
    )
    ```
    """

    # Assets directory. If not provided, the config assets_dirs will be used. This is useful to load assets from
    # a different checkpoint (e.g., base model checkpoint) or some other centralized location.
    assets_dir: str | None = None

    # Asset id. If not provided, the repo id will be used. This allows users to reference assets that describe
    # different robot platforms.
    asset_id: str | None = None


@dataclasses.dataclass(frozen=True)
class DataConfig:
    # LeRobot repo id. If None, fake data will be created.
    repo_id: str | None = None
    # Directory within the assets directory containing the data assets.
    asset_id: str | None = None
    # Contains precomputed normalization stats. If None, normalization will not be performed.
    norm_stats: dict[str, _transforms.NormStats] | None = None

    # Used to adopt the inputs from a dataset specific format to a common format
    # which is expected by the data transforms.
    repack_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # Data transforms, typically include robot specific transformations. Will be applied
    # before the data is normalized. See `model.Observation` and `model.Actions` to learn about the
    # normalized data.
    data_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # Model specific transforms. Will be applied after the data is normalized.
    model_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # If true, will use quantile normalization. Otherwise, normal z-score normalization will be used.
    use_quantile_norm: bool = False

    # Names of keys that will be used by the data loader to generate the action sequence. The length of the
    # sequence is defined by the `action_horizon` field in the model config. This should be adjusted if your
    # LeRobot dataset is using different keys to represent the action.
    action_sequence_keys: Sequence[str] = ("actions",)

    # If true, will use the LeRobot dataset task to define the prompt.
    prompt_from_task: bool = False
    # Optional JSON file containing LeRobot episode indices to load, e.g. [0, 3, 7].
    lerobot_episode_indices_path: str | None = None

    # Only used for RLDS data loader (ie currently only used for DROID).
    rlds_data_dir: str | None = None
    # Action space for DROID dataset.
    action_space: droid_rlds_dataset.DroidActionSpace | None = None
    # Shuffle buffer size for RLDS data loading. The full DROID recipe uses a large buffer; small local subsets can
    # use a smaller value to reduce startup time and memory.
    rlds_shuffle_buffer_size: int = 250_000
    # List of datasets to sample from: name, version, weight, and optionally filter_dict_path
    datasets: Sequence[droid_rlds_dataset.RLDSDataset] = ()


class GroupFactory(Protocol):
    def __call__(self, model_config: _model.BaseModelConfig) -> _transforms.Group:
        """Create a group."""


@dataclasses.dataclass(frozen=True)
class ModelTransformFactory(GroupFactory):
    """Creates model transforms for standard pi0 models."""

    # If provided, will determine the default prompt that be used by the model.
    default_prompt: str | None = None

    def __call__(self, model_config: _model.BaseModelConfig) -> _transforms.Group:
        match model_config.model_type:
            case _model.ModelType.PI0:
                return _transforms.Group(
                    inputs=[
                        _transforms.InjectDefaultPrompt(self.default_prompt),
                        _transforms.ResizeImages(224, 224),
                        _transforms.TokenizePrompt(
                            _tokenizer.PaligemmaTokenizer(model_config.max_token_len),
                        ),
                        _transforms.PadStatesAndActions(model_config.action_dim),
                    ],
                )
            case _model.ModelType.PI05:
                assert isinstance(model_config, pi0_config.Pi0Config)
                return _transforms.Group(
                    inputs=[
                        _transforms.InjectDefaultPrompt(self.default_prompt),
                        _transforms.ResizeImages(224, 224),
                        _transforms.TokenizePrompt(
                            _tokenizer.PaligemmaTokenizer(model_config.max_token_len),
                            discrete_state_input=model_config.discrete_state_input,
                        ),
                        _transforms.PadStatesAndActions(model_config.action_dim),
                    ],
                )
            case _model.ModelType.PI0_FAST:
                tokenizer_cls = (
                    _tokenizer.FASTTokenizer
                    if model_config.fast_model_tokenizer is None
                    else model_config.fast_model_tokenizer
                )
                tokenizer_kwargs = (
                    {} if model_config.fast_model_tokenizer_kwargs is None else model_config.fast_model_tokenizer_kwargs
                )
                return _transforms.Group(
                    inputs=[
                        _transforms.InjectDefaultPrompt(self.default_prompt),
                        _transforms.ResizeImages(224, 224),
                        _transforms.TokenizeFASTInputs(
                            tokenizer_cls(model_config.max_token_len, **tokenizer_kwargs),
                        ),
                    ],
                    outputs=[
                        _transforms.ExtractFASTActions(
                            tokenizer_cls(model_config.max_token_len, **tokenizer_kwargs),
                            action_horizon=model_config.action_horizon,
                            action_dim=model_config.action_dim,
                        )
                    ],
                )


@dataclasses.dataclass(frozen=True)
class DataConfigFactory(abc.ABC):
    # The LeRobot repo id.
    repo_id: str = tyro.MISSING
    # Determines how the assets will be loaded.
    assets: AssetsConfig = dataclasses.field(default_factory=AssetsConfig)
    # Base config that will be updated by the factory.
    base_config: tyro.conf.Suppress[DataConfig | None] = None

    @abc.abstractmethod
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        """Create a data config."""

    def create_base_config(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repo_id = self.repo_id if self.repo_id is not tyro.MISSING else None
        asset_id = self.assets.asset_id or repo_id
        return dataclasses.replace(
            self.base_config or DataConfig(),
            repo_id=repo_id,
            asset_id=asset_id,
            norm_stats=self._load_norm_stats(epath.Path(self.assets.assets_dir or assets_dirs), asset_id),
            use_quantile_norm=model_config.model_type != ModelType.PI0,
        )

    def _load_norm_stats(self, assets_dir: epath.Path, asset_id: str | None) -> dict[str, _transforms.NormStats] | None:
        if asset_id is None:
            return None
        try:
            data_assets_dir = str(assets_dir / asset_id)
            norm_stats = _normalize.load(_download.maybe_download(data_assets_dir))
            logging.info(f"Loaded norm stats from {data_assets_dir}")
            return norm_stats
        except FileNotFoundError:
            logging.info(f"Norm stats not found in {data_assets_dir}, skipping.")
        return None


@dataclasses.dataclass(frozen=True)
class FakeDataConfig(DataConfigFactory):
    repo_id: str = "fake"

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        return DataConfig(repo_id=self.repo_id)


@dataclasses.dataclass(frozen=True)
class SimpleDataConfig(DataConfigFactory):
    # Factory for the data transforms.
    data_transforms: tyro.conf.Suppress[GroupFactory] = dataclasses.field(default_factory=GroupFactory)
    # Factory for the model transforms.
    model_transforms: tyro.conf.Suppress[GroupFactory] = dataclasses.field(default_factory=ModelTransformFactory)

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            data_transforms=self.data_transforms(model_config),
            model_transforms=self.model_transforms(model_config),
        )


@dataclasses.dataclass(frozen=True)
class LeRobotAlohaDataConfig(DataConfigFactory):
    # If true, will convert joint dimensions to deltas with respect to the current state before passing to the model.
    # Gripper dimensions will remain in absolute values.
    use_delta_joint_actions: bool = True
    # If provided, will be injected into the input data if the "prompt" key is not present.
    default_prompt: str | None = None
    # If true, this will convert the joint and gripper values from the standard Aloha space to
    # the space used by the pi internal runtime which was used to train the base model. People who
    # use standard Aloha data should set this to true.
    adapt_to_pi: bool = True

    # Repack transforms.
    repack_transforms: tyro.conf.Suppress[_transforms.Group] = dataclasses.field(
        default=_transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "images": {"cam_high": "observation.images.top"},
                        "state": "observation.state",
                        "actions": "action",
                    }
                )
            ]
        )
    )
    # Action keys that will be used to read the action sequence from the dataset.
    action_sequence_keys: Sequence[str] = ("action",)

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        data_transforms = _transforms.Group(
            inputs=[aloha_policy.AlohaInputs(adapt_to_pi=self.adapt_to_pi)],
            outputs=[aloha_policy.AlohaOutputs(adapt_to_pi=self.adapt_to_pi)],
        )
        if self.use_delta_joint_actions:
            delta_action_mask = _transforms.make_bool_mask(6, -1, 6, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        model_transforms = ModelTransformFactory(default_prompt=self.default_prompt)(model_config)

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=self.repack_transforms,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=self.action_sequence_keys,
        )


@dataclasses.dataclass(frozen=True)
class LeRobotLiberoDataConfig(DataConfigFactory):
    """
    This config is used to configure transforms that are applied at various parts of the data pipeline.
    For your own dataset, you can copy this class and modify the transforms to match your dataset based on the
    comments below.
    """

    extra_delta_transform: bool = False

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        # The repack transform is *only* applied to the data coming from the dataset,
        # and *not* during inference. We can use it to make inputs from the dataset look
        # as close as possible to those coming from the inference environment (e.g. match the keys).
        # Below, we match the keys in the dataset (which we defined in the data conversion script) to
        # the keys we use in our inference pipeline (defined in the inference script for libero).
        # For your own dataset, first figure out what keys your environment passes to the policy server
        # and then modify the mappings below so your dataset's keys get matched to those target keys.
        # The repack transform simply remaps key names here.
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/image": "image",
                        "observation/wrist_image": "wrist_image",
                        "observation/state": "state",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )

        # The data transforms are applied to the data coming from the dataset *and* during inference.
        # Below, we define the transforms for data going into the model (``inputs``) and the transforms
        # for data coming out of the model (``outputs``) (the latter is only used during inference).
        # We defined these transforms in `libero_policy.py`. You can check the detailed comments there for
        # how to modify the transforms to match your dataset. Once you created your own transforms, you can
        # replace the transforms below with your own.
        data_transforms = _transforms.Group(
            inputs=[libero_policy.LiberoInputs(model_type=model_config.model_type)],
            outputs=[libero_policy.LiberoOutputs()],
        )

        # One additional data transform: pi0 models are trained on delta actions (relative to the first
        # state in each action chunk). IF your data has ``absolute`` actions (e.g. target joint angles)
        # you can uncomment the following line to convert the actions to delta actions. The only exception
        # is for the gripper actions which are always absolute.
        # In the example below, we would apply the delta conversion to the first 6 actions (joints) and
        # leave the 7th action (gripper) unchanged, i.e. absolute.
        # In Libero, the raw actions in the dataset are already delta actions, so we *do not* need to
        # apply a separate delta conversion (that's why it's commented out). Choose whether to apply this
        # transform based on whether your dataset uses ``absolute`` or ``delta`` actions out of the box.

        # LIBERO already represents actions as deltas, but we have some old Pi0 checkpoints that are trained with this
        # extra delta transform.
        if self.extra_delta_transform:
            delta_action_mask = _transforms.make_bool_mask(6, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        # Model transforms include things like tokenizing the prompt and action targets
        # You do not need to change anything here for your own dataset.
        model_transforms = ModelTransformFactory()(model_config)

        # We return all data transforms for training and inference. No need to change anything here.
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )


@dataclasses.dataclass(frozen=True)
class LeRobotRobomimicDataConfig(DataConfigFactory):
    """Data pipeline for a task described by a Robomimic policy configuration."""

    task_config: tyro.conf.Suppress[robomimic_policy.RobomimicTaskConfig] = tyro.MISSING

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/agentview_image": "agentview_image",
                        "observation/eye_in_hand_image": "eye_in_hand_image",
                        "observation/state": "state",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )
        data_transforms = _transforms.Group(
            inputs=[
                robomimic_policy.RobomimicInputs(
                    model_type=model_config.model_type,
                    task_config=self.task_config,
                ),
            ],
            outputs=[robomimic_policy.RobomimicOutputs(task_config=self.task_config)],
        )
        if self.task_config.delta_action_mask is not None:
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(self.task_config.delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(self.task_config.delta_action_mask)],
            )
        model_transforms = ModelTransformFactory(default_prompt=self.task_config.default_prompt)(model_config)
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )


@dataclasses.dataclass(frozen=True)
class RLDSDroidDataConfig(DataConfigFactory):
    """
    Config for training on DROID, using RLDS data format (for efficient training on larger datasets).
    """

    rlds_data_dir: str | None = None
    action_space: droid_rlds_dataset.DroidActionSpace | None = None
    shuffle_buffer_size: int = 250_000

    # Filtering options. Can pass a path to a dictionary that maps episodes to timestep ranges
    # to tuples denoting ranges of time steps to keep (start, end). Episodes are uniquely identified with
    # f"{recording_folderpath}--{file_path}", both of which are present in the RLDS episode metadata.

    # List of datasets to sample from: name, version, weight, and optionally filter_dict_path
    datasets: Sequence[droid_rlds_dataset.RLDSDataset] = (
        droid_rlds_dataset.RLDSDataset(
            name="droid",
            version="1.0.1",
            weight=1.0,
            filter_dict_path="gs://openpi-assets/droid/droid_sample_ranges_v1_0_1.json",
        ),
    )

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/exterior_image_1_left": "observation/image",
                        "observation/wrist_image_left": "observation/wrist_image",
                        "observation/joint_position": "observation/joint_position",
                        "observation/gripper_position": "observation/gripper_position",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )

        data_transforms = _transforms.Group(
            inputs=[droid_policy.DroidInputs(model_type=model_config.model_type)],
            outputs=[droid_policy.DroidOutputs()],
        )

        if self.action_space == droid_rlds_dataset.DroidActionSpace.JOINT_POSITION:
            # Data loader returns absolute joint position actions -- convert to delta actions for training.
            delta_action_mask = _transforms.make_bool_mask(7, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        model_transforms = ModelTransformFactory()(model_config)

        assert self.rlds_data_dir is not None, "Need to set rlds data dir for RLDS data loader."

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            rlds_data_dir=self.rlds_data_dir,
            action_space=self.action_space,
            rlds_shuffle_buffer_size=self.shuffle_buffer_size,
            datasets=self.datasets,
        )


@dataclasses.dataclass(frozen=True)
class LeRobotDROIDDataConfig(DataConfigFactory):
    """
    Example data config for custom DROID dataset in LeRobot format.
    To convert your custom DROID dataset (<10s of hours) to LeRobot format, see examples/droid/convert_droid_data_to_lerobot.py
    """

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/exterior_image_1_left": "exterior_image_1_left",
                        "observation/exterior_image_2_left": "exterior_image_2_left",
                        "observation/wrist_image_left": "wrist_image_left",
                        "observation/joint_position": "joint_position",
                        "observation/gripper_position": "gripper_position",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )
        # We assume joint *velocity* actions, so we should *not* apply an additional delta transform.
        data_transforms = _transforms.Group(
            inputs=[droid_policy.DroidInputs(model_type=model_config.model_type)],
            outputs=[droid_policy.DroidOutputs()],
        )
        model_transforms = ModelTransformFactory()(model_config)

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )


@dataclasses.dataclass(frozen=True)
class LeRobotDROIDJointPositionDataConfig(DataConfigFactory):
    """
    Data config for custom DROID/Panda datasets in LeRobot format with absolute joint-position actions.

    The raw dataset should provide actions as [target_joint_position[7], gripper_position[1]]. This config converts
    the joint-position targets to deltas against the current joint-position state before normalization/training, and
    converts model outputs back to absolute joint positions for inference.
    """

    # Override the dataset task text; also supplies a fallback prompt when serving.
    default_prompt: str | None = None

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/exterior_image_1_left": "exterior_image_1_left",
                        "observation/exterior_image_2_left": "exterior_image_2_left",
                        "observation/wrist_image_left": "wrist_image_left",
                        "observation/joint_position": "joint_position",
                        "observation/gripper_position": "gripper_position",
                        "actions": "actions",
                        **({"prompt": "prompt"} if self.default_prompt is None else {}),
                    }
                )
            ]
        )

        data_transforms = _transforms.Group(
            inputs=[
                _transforms.InjectDefaultPrompt(self.default_prompt),
                droid_policy.DroidInputs(model_type=model_config.model_type),
            ],
            outputs=[droid_policy.DroidOutputs()],
        )

        # Raw joint-position actions are absolute targets. Train the joint dimensions as deltas and leave the
        # gripper absolute, matching the Pi joint-angle action convention.
        delta_action_mask = _transforms.make_bool_mask(7, -1)
        data_transforms = data_transforms.push(
            inputs=[_transforms.DeltaActions(delta_action_mask)],
            outputs=[_transforms.AbsoluteActions(delta_action_mask)],
        )

        model_transforms = ModelTransformFactory()(model_config)

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )


@dataclasses.dataclass(frozen=True)
class TrainConfig:
    # Name of the config. Must be unique. Will be used to reference this config.
    name: tyro.conf.Suppress[str]
    # Project name.
    project_name: str = "openpi"
    # Experiment name. Will be used to name the metadata and checkpoint directories.
    exp_name: str = tyro.MISSING

    # Defines the model config. Some attributes (action_dim, action_horizon, and max_token_len) are shared by all models
    # -- see BaseModelConfig. Specific model implementations (e.g., Pi0Config) inherit from BaseModelConfig and may
    # define additional attributes.
    model: _model.BaseModelConfig = dataclasses.field(default_factory=pi0_config.Pi0Config)

    # A weight loader can optionally load (possibly partial) weights from disk after the model is initialized.
    weight_loader: weight_loaders.WeightLoader = dataclasses.field(default_factory=weight_loaders.NoOpWeightLoader)

    # Optional path to a PyTorch checkpoint to load weights from.
    pytorch_weight_path: str | None = None

    # Precision for PyTorch training.
    pytorch_training_precision: Literal["bfloat16", "float32"] = "bfloat16"

    lr_schedule: _optimizer.LRScheduleConfig = dataclasses.field(default_factory=_optimizer.CosineDecaySchedule)
    optimizer: _optimizer.OptimizerConfig = dataclasses.field(default_factory=_optimizer.AdamW)
    ema_decay: float | None = 0.99

    # Specifies which weights should be frozen.
    freeze_filter: tyro.conf.Suppress[Filter] = dataclasses.field(default_factory=nnx.Nothing)

    # Determines the data to be trained on.
    data: DataConfigFactory = dataclasses.field(default_factory=FakeDataConfig)

    # Base directory for config assets (e.g., norm stats).
    assets_base_dir: str = "./assets"
    # Base directory for checkpoints.
    checkpoint_base_dir: str = "./checkpoints"

    # Random seed that will be used by random generators during training.
    seed: int = 42
    # Global batch size.
    batch_size: int = 32
    # Number of workers to use for the data loader. Increasing this number will speed up data loading but
    # will increase memory and CPU usage.
    num_workers: int = 2
    # Number of train steps (batches) to run.
    num_train_steps: int = 30_000

    # How often (in steps) to log training metrics.
    log_interval: int = 100
    # How often (in steps) to save checkpoints.
    save_interval: int = 1000
    # If set, any existing checkpoints matching step % keep_period == 0 will not be deleted.
    keep_period: int | None = 5000

    # If true, will overwrite the checkpoint directory if it already exists.
    overwrite: bool = False
    # If true, will resume training from the last checkpoint.
    resume: bool = False

    # If true, will enable wandb logging.
    wandb_enabled: bool = True

    # Used to pass metadata to the policy server.
    policy_metadata: dict[str, Any] | None = None

    # If the value is greater than 1, FSDP will be enabled and shard across number of specified devices; overall
    # device memory will be reduced but training could potentially be slower.
    # eg. if total device is 4 and fsdp devices is 2; then the model will shard to 2 devices and run
    # data parallel between 2 groups of devices.
    fsdp_devices: int = 1

    @property
    def assets_dirs(self) -> pathlib.Path:
        """Get the assets directory for this config."""
        return (pathlib.Path(self.assets_base_dir) / self.name).resolve()

    @property
    def checkpoint_dir(self) -> pathlib.Path:
        """Get the checkpoint directory for this config."""
        if not self.exp_name:
            raise ValueError("--exp_name must be set")
        return (pathlib.Path(self.checkpoint_base_dir) / self.name / self.exp_name).resolve()

    @property
    def trainable_filter(self) -> nnx.filterlib.Filter:
        """Get the filter for the trainable parameters."""
        return nnx.All(nnx.Param, nnx.Not(self.freeze_filter))

    def __post_init__(self) -> None:
        if self.resume and self.overwrite:
            raise ValueError("Cannot resume and overwrite at the same time.")


_PEN_IN_BLUE_CUP_EPISODE_FILTER_CONFIGS = (
    ("randompct25", "pen_in_blue_cup_randompct25_episode_indices.json"),
    ("randompct50", "pen_in_blue_cup_randompct50_episode_indices.json"),
    ("randompct75", "pen_in_blue_cup_randompct75_episode_indices.json"),
    ("observabilitypct25", "pen_in_blue_cup_observabilitypct25_episode_indices.json"),
    ("observabilitypct50", "pen_in_blue_cup_observabilitypct50_episode_indices.json"),
    ("observabilitypct75", "pen_in_blue_cup_observabilitypct75_episode_indices.json"),
    ("optimalitypct25", "pen_in_blue_cup_optimalitypct25_episode_indices.json"),
    ("optimalitypct50", "pen_in_blue_cup_optimalitypct50_episode_indices.json"),
    ("optimalitypct75", "pen_in_blue_cup_optimalitypct75_episode_indices.json"),
)


_PEN_IN_BLUE_CUP_SCORE_FILTER_CONFIGS = (
    (
        "rank_h_wrist_ext_instant_abspct25",
        "pen_in_blue_cup_rank_h_wrist_ext_instant_abspct25_episode_indices.json",
    ),
    (
        "rank_h_wrist_ext_instant_abspct50",
        "pen_in_blue_cup_rank_h_wrist_ext_instant_abspct50_episode_indices.json",
    ),
    (
        "rank_h_wrist_ext_instant_abspct75",
        "pen_in_blue_cup_rank_h_wrist_ext_instant_abspct75_episode_indices.json",
    ),
    (
        "rank_h_robot_wrist_ext_instant_abspct25",
        "pen_in_blue_cup_rank_h_robot_wrist_ext_instant_abspct25_episode_indices.json",
    ),
    (
        "rank_h_robot_wrist_ext_instant_abspct50",
        "pen_in_blue_cup_rank_h_robot_wrist_ext_instant_abspct50_episode_indices.json",
    ),
    (
        "rank_h_robot_wrist_ext_instant_abspct75",
        "pen_in_blue_cup_rank_h_robot_wrist_ext_instant_abspct75_episode_indices.json",
    ),
    (
        "rank_nll_robot_wrist_ext_minus_robot_instant_abspct25",
        "pen_in_blue_cup_rank_nll_robot_wrist_ext_minus_robot_instant_abspct25_episode_indices.json",
    ),
    (
        "rank_nll_robot_wrist_ext_minus_robot_instant_abspct50",
        "pen_in_blue_cup_rank_nll_robot_wrist_ext_minus_robot_instant_abspct50_episode_indices.json",
    ),
    (
        "rank_nll_robot_wrist_ext_minus_robot_instant_abspct75",
        "pen_in_blue_cup_rank_nll_robot_wrist_ext_minus_robot_instant_abspct75_episode_indices.json",
    ),
    (
        "rank_nll_robot_wrist_ext_minus_action_prior_instant_abspct25",
        "pen_in_blue_cup_rank_nll_robot_wrist_ext_minus_action_prior_instant_abspct25_episode_indices.json",
    ),
    (
        "rank_nll_robot_wrist_ext_minus_action_prior_instant_abspct50",
        "pen_in_blue_cup_rank_nll_robot_wrist_ext_minus_action_prior_instant_abspct50_episode_indices.json",
    ),
    (
        "rank_nll_robot_wrist_ext_minus_action_prior_instant_abspct75",
        "pen_in_blue_cup_rank_nll_robot_wrist_ext_minus_action_prior_instant_abspct75_episode_indices.json",
    ),
)


_PEN_IN_BLUE_CUP_07272026_EPISODE_FILTER_CONFIGS = (
    ("randompct25", "pen_in_blue_cup_07272026_randompct25_episode_indices.json"),
    ("randompct50", "pen_in_blue_cup_07272026_randompct50_episode_indices.json"),
    ("randompct75", "pen_in_blue_cup_07272026_randompct75_episode_indices.json"),
    ("observabilitypct25", "pen_in_blue_cup_07272026_observabilitypct25_episode_indices.json"),
    ("observabilitypct50", "pen_in_blue_cup_07272026_observabilitypct50_episode_indices.json"),
    ("observabilitypct75", "pen_in_blue_cup_07272026_observabilitypct75_episode_indices.json"),
)


_PEN_IN_BLUE_CUP_09062026_EPISODE_FILTER_CONFIGS = (
    ("randompct80", "pen_in_blue_cup_09062026_randompct80_episode_indices.json"),
    ("randompct60", "pen_in_blue_cup_09062026_randompct60_episode_indices.json"),
    ("randompct40", "pen_in_blue_cup_09062026_randompct40_episode_indices.json"),
    ("observabilitypct80", "pen_in_blue_cup_09062026_observabilitypct80_episode_indices.json"),
    ("observabilitypct60", "pen_in_blue_cup_09062026_observabilitypct60_episode_indices.json"),
    ("observabilitypct40", "pen_in_blue_cup_09062026_observabilitypct40_episode_indices.json"),
)


_PEN_IN_CUP_09122026_EPISODE_FILTER_CONFIGS = (
    ("randompct80", "pen_in_cup_09122026_randompct80_episode_indices.json"),
    ("randompct60", "pen_in_cup_09122026_randompct60_episode_indices.json"),
    ("randompct40", "pen_in_cup_09122026_randompct40_episode_indices.json"),
    ("observabilitypct80", "pen_in_cup_09122026_observabilitypct80_episode_indices.json"),
    ("observabilitypct60", "pen_in_cup_09122026_observabilitypct60_episode_indices.json"),
    ("observabilitypct40", "pen_in_cup_09122026_observabilitypct40_episode_indices.json"),
    ("cmi_extrapct80", "pen_in_cup_09122026_cmi_extrapct80_episode_indices.json"),
    ("cmi_extrapct60", "pen_in_cup_09122026_cmi_extrapct60_episode_indices.json"),
    ("cmi_extrapct40", "pen_in_cup_09122026_cmi_extrapct40_episode_indices.json"),
)


_PEN_IN_BLUE_CUP_07272026_SCORE_FILTER_CONFIGS = (
    (
        "gmm_k5_std1em02_cross_fit_score5pct25",
        "pen_in_blue_cup_07272026_gmm_k5_std1em02_cross_fit_score5pct25_episode_indices.json",
    ),
    (
        "gmm_k5_std1em02_cross_fit_score5pct50",
        "pen_in_blue_cup_07272026_gmm_k5_std1em02_cross_fit_score5pct50_episode_indices.json",
    ),
    (
        "gmm_k5_std1em02_cross_fit_score5pct75",
        "pen_in_blue_cup_07272026_gmm_k5_std1em02_cross_fit_score5pct75_episode_indices.json",
    ),
)


_WRENCH_ON_HOOK_EPISODE_FILTER_CONFIGS = (
    ("randompct25", "wrench_on_hook_randompct25_episode_indices.json"),
    ("randompct50", "wrench_on_hook_randompct50_episode_indices.json"),
    ("randompct75", "wrench_on_hook_randompct75_episode_indices.json"),
    ("observabilitypct25", "wrench_on_hook_observabilitypct25_episode_indices.json"),
    ("observabilitypct50", "wrench_on_hook_observabilitypct50_episode_indices.json"),
    ("observabilitypct75", "wrench_on_hook_observabilitypct75_episode_indices.json"),
)


_WRENCH_ON_HOOK_06152026_EPISODE_FILTER_CONFIGS = (
    ("randompct25", "wrench_on_hook_06152026_randompct25_episode_indices.json"),
    ("randompct50", "wrench_on_hook_06152026_randompct50_episode_indices.json"),
    ("randompct75", "wrench_on_hook_06152026_randompct75_episode_indices.json"),
    ("observabilitypct25", "wrench_on_hook_06152026_observabilitypct25_episode_indices.json"),
    ("observabilitypct50", "wrench_on_hook_06152026_observabilitypct50_episode_indices.json"),
    ("observabilitypct75", "wrench_on_hook_06152026_observabilitypct75_episode_indices.json"),
)


_WRENCH_ON_HOOK_06202026_EPISODE_FILTER_CONFIGS = (
    ("randompct25", "wrench_on_hook_06202026_randompct25_episode_indices.json"),
    ("randompct50", "wrench_on_hook_06202026_randompct50_episode_indices.json"),
    ("randompct75", "wrench_on_hook_06202026_randompct75_episode_indices.json"),
    ("observabilitypct25", "wrench_on_hook_06202026_observabilitypct25_episode_indices.json"),
    ("observabilitypct50", "wrench_on_hook_06202026_observabilitypct50_episode_indices.json"),
    ("observabilitypct75", "wrench_on_hook_06202026_observabilitypct75_episode_indices.json"),
)


_WRENCH_ON_HOOK_06222026_EPISODE_FILTER_CONFIGS = (
    ("randompct60", "wrench_on_hook_06222026_randompct60_episode_indices.json"),
    ("randompct70", "wrench_on_hook_06222026_randompct70_episode_indices.json"),
    ("randompct80", "wrench_on_hook_06222026_randompct80_episode_indices.json"),
    ("observabilitypct60", "wrench_on_hook_06222026_observabilitypct60_episode_indices.json"),
    ("observabilitypct70", "wrench_on_hook_06222026_observabilitypct70_episode_indices.json"),
    ("observabilitypct80", "wrench_on_hook_06222026_observabilitypct80_episode_indices.json"),
)


_WRENCH_ON_HOOK_06282026_EPISODE_FILTER_CONFIGS = (
    ("randompct60", "wrench_on_hook_06282026_randompct60_episode_indices.json"),
    ("randompct70", "wrench_on_hook_06282026_randompct70_episode_indices.json"),
    ("randompct80", "wrench_on_hook_06282026_randompct80_episode_indices.json"),
    ("observabilitypct60", "wrench_on_hook_06282026_observabilitypct60_episode_indices.json"),
    ("observabilitypct70", "wrench_on_hook_06282026_observabilitypct70_episode_indices.json"),
    ("observabilitypct80", "wrench_on_hook_06282026_observabilitypct80_episode_indices.json"),
)


_WRENCH_ON_HOOK_06292026_EPISODE_FILTER_CONFIGS = (
    ("randompct25", "wrench_on_hook_06292026_randompct25_episode_indices.json"),
    ("randompct40", "wrench_on_hook_06292026_randompct40_episode_indices.json"),
    ("randompct50", "wrench_on_hook_06292026_randompct50_episode_indices.json"),
    ("randompct60", "wrench_on_hook_06292026_randompct60_episode_indices.json"),
    ("randompct75", "wrench_on_hook_06292026_randompct75_episode_indices.json"),
    ("randompct80", "wrench_on_hook_06292026_randompct80_episode_indices.json"),
    ("observabilitypct25", "wrench_on_hook_06292026_observabilitypct25_episode_indices.json"),
    ("observabilitypct40", "wrench_on_hook_06292026_observabilitypct40_episode_indices.json"),
    ("observabilitypct50", "wrench_on_hook_06292026_observabilitypct50_episode_indices.json"),
    ("observabilitypct60", "wrench_on_hook_06292026_observabilitypct60_episode_indices.json"),
    ("observabilitypct75", "wrench_on_hook_06292026_observabilitypct75_episode_indices.json"),
    ("observabilitypct80", "wrench_on_hook_06292026_observabilitypct80_episode_indices.json"),
)


_WRENCH_ON_HOOK_07222026_EPISODE_FILTER_CONFIGS = (
    ("randompct25", "wrench_on_hook_07222026_randompct25_episode_indices.json"),
    ("randompct40", "wrench_on_hook_07222026_randompct40_episode_indices.json"),
    ("randompct50", "wrench_on_hook_07222026_randompct50_episode_indices.json"),
    ("randompct60", "wrench_on_hook_07222026_randompct60_episode_indices.json"),
    ("randompct75", "wrench_on_hook_07222026_randompct75_episode_indices.json"),
    ("randompct80", "wrench_on_hook_07222026_randompct80_episode_indices.json"),
    ("observabilitypct25", "wrench_on_hook_07222026_observabilitypct25_episode_indices.json"),
    ("observabilitypct40", "wrench_on_hook_07222026_observabilitypct40_episode_indices.json"),
    ("observabilitypct50", "wrench_on_hook_07222026_observabilitypct50_episode_indices.json"),
    ("observabilitypct60", "wrench_on_hook_07222026_observabilitypct60_episode_indices.json"),
    ("observabilitypct75", "wrench_on_hook_07222026_observabilitypct75_episode_indices.json"),
    ("observabilitypct80", "wrench_on_hook_07222026_observabilitypct80_episode_indices.json"),
)


_WRENCH_ON_HOOK_07242026_COMBINED_EPISODE_FILTER_CONFIGS = (
    ("randompct25", "wrench_on_hook_07242026_combined_randompct25_episode_indices.json"),
    ("randompct50", "wrench_on_hook_07242026_combined_randompct50_episode_indices.json"),
    ("randompct75", "wrench_on_hook_07242026_combined_randompct75_episode_indices.json"),
    ("observabilitypct25", "wrench_on_hook_07242026_combined_observabilitypct25_episode_indices.json"),
    ("observabilitypct50", "wrench_on_hook_07242026_combined_observabilitypct50_episode_indices.json"),
    ("observabilitypct75", "wrench_on_hook_07242026_combined_observabilitypct75_episode_indices.json"),
)


_WRENCH_ON_HOOK_07292026_EPISODE_FILTER_CONFIGS = (
    ("randompct25", "wrench_on_hook_07292026_randompct25_episode_indices.json"),
    ("randompct50", "wrench_on_hook_07292026_randompct50_episode_indices.json"),
    ("randompct75", "wrench_on_hook_07292026_randompct75_episode_indices.json"),
    ("observabilitypct25", "wrench_on_hook_07292026_observabilitypct25_episode_indices.json"),
    ("observabilitypct50", "wrench_on_hook_07292026_observabilitypct50_episode_indices.json"),
    ("observabilitypct75", "wrench_on_hook_07292026_observabilitypct75_episode_indices.json"),
)


_WRENCH_ON_HOOK_08012026_JOINTPOS_EPISODE_FILTER_CONFIGS = (
    ("randompct25", "wrench_on_hook_08012026_jointpos_randompct25_episode_indices.json"),
    ("randompct50", "wrench_on_hook_08012026_jointpos_randompct50_episode_indices.json"),
    ("randompct75", "wrench_on_hook_08012026_jointpos_randompct75_episode_indices.json"),
    ("observabilitypct25", "wrench_on_hook_08012026_jointpos_observabilitypct25_episode_indices.json"),
    ("observabilitypct50", "wrench_on_hook_08012026_jointpos_observabilitypct50_episode_indices.json"),
    ("observabilitypct75", "wrench_on_hook_08012026_jointpos_observabilitypct75_episode_indices.json"),
)


_WRENCH_ON_HOOK_08242026_JOINTPOS_EPISODE_FILTER_CONFIGS = (
    ("randompct25", "wrench_on_hook_08242026_jointpos_randompct25_episode_indices.json"),
    ("randompct50", "wrench_on_hook_08242026_jointpos_randompct50_episode_indices.json"),
    ("randompct75", "wrench_on_hook_08242026_jointpos_randompct75_episode_indices.json"),
    ("observabilitypct25", "wrench_on_hook_08242026_jointpos_observabilitypct25_episode_indices.json"),
    ("observabilitypct50", "wrench_on_hook_08242026_jointpos_observabilitypct50_episode_indices.json"),
    ("observabilitypct75", "wrench_on_hook_08242026_jointpos_observabilitypct75_episode_indices.json"),
)


_WRENCH_ON_HOOK_08252026_JOINTPOS_EPISODE_FILTER_CONFIGS = (
    ("randompct25", "wrench_on_hook_08252026_jointpos_randompct25_episode_indices.json"),
    ("randompct50", "wrench_on_hook_08252026_jointpos_randompct50_episode_indices.json"),
    ("randompct75", "wrench_on_hook_08252026_jointpos_randompct75_episode_indices.json"),
    ("observabilitypct25", "wrench_on_hook_08252026_jointpos_observabilitypct25_episode_indices.json"),
    ("observabilitypct50", "wrench_on_hook_08252026_jointpos_observabilitypct50_episode_indices.json"),
    ("observabilitypct75", "wrench_on_hook_08252026_jointpos_observabilitypct75_episode_indices.json"),
)


_WRENCH_ON_HOOK_09072026_JOINTPOS_EPISODE_FILTER_CONFIGS = (
    ("randompct80", "wrench_on_hook_09072026_jointpos_randompct80_episode_indices.json"),
    ("randompct60", "wrench_on_hook_09072026_jointpos_randompct60_episode_indices.json"),
    ("randompct40", "wrench_on_hook_09072026_jointpos_randompct40_episode_indices.json"),
    ("observabilitypct80", "wrench_on_hook_09072026_jointpos_observabilitypct80_episode_indices.json"),
    ("observabilitypct60", "wrench_on_hook_09072026_jointpos_observabilitypct60_episode_indices.json"),
    ("observabilitypct40", "wrench_on_hook_09072026_jointpos_observabilitypct40_episode_indices.json"),
)


_WRENCH_ON_HOOK_09082026_ROUND2_JOINTPOS_EPISODE_FILTER_CONFIGS = (
    ("randompct80", "wrench_on_hook_09082026_round2_jointpos_randompct80_episode_indices.json"),
    ("randompct60", "wrench_on_hook_09082026_round2_jointpos_randompct60_episode_indices.json"),
    ("randompct40", "wrench_on_hook_09082026_round2_jointpos_randompct40_episode_indices.json"),
    ("observabilitypct80", "wrench_on_hook_09082026_round2_jointpos_observabilitypct80_episode_indices.json"),
    ("observabilitypct60", "wrench_on_hook_09082026_round2_jointpos_observabilitypct60_episode_indices.json"),
    ("observabilitypct40", "wrench_on_hook_09082026_round2_jointpos_observabilitypct40_episode_indices.json"),
)


_WRENCH_ON_HOOK_09112026_JOINTPOS_EPISODE_FILTER_CONFIGS = (
    ("randompct80", "wrench_on_hook_09112026_jointpos_randompct80_episode_indices.json"),
    ("randompct60", "wrench_on_hook_09112026_jointpos_randompct60_episode_indices.json"),
    ("randompct40", "wrench_on_hook_09112026_jointpos_randompct40_episode_indices.json"),
    ("observabilitypct80", "wrench_on_hook_09112026_jointpos_observabilitypct80_episode_indices.json"),
    ("observabilitypct60", "wrench_on_hook_09112026_jointpos_observabilitypct60_episode_indices.json"),
    ("observabilitypct40", "wrench_on_hook_09112026_jointpos_observabilitypct40_episode_indices.json"),
)


_SPATULA_ON_HOOK_09112026_JOINTPOS_EPISODE_FILTER_CONFIGS = (
    ("randompct80", "spatula_on_hook_09112026_jointpos_randompct80_episode_indices.json"),
    ("randompct60", "spatula_on_hook_09112026_jointpos_randompct60_episode_indices.json"),
    ("randompct40", "spatula_on_hook_09112026_jointpos_randompct40_episode_indices.json"),
    ("observabilitypct80", "spatula_on_hook_09112026_jointpos_observabilitypct80_episode_indices.json"),
    ("observabilitypct60", "spatula_on_hook_09112026_jointpos_observabilitypct60_episode_indices.json"),
    ("observabilitypct40", "spatula_on_hook_09112026_jointpos_observabilitypct40_episode_indices.json"),
)


_TOOL_IN_HOLDER_08272026_JOINTPOS_EPISODE_FILTER_CONFIGS = (
    ("deminfpct80", "tool_in_holder_08272026_jointpos_deminfpct80_episode_indices.json"),
    ("deminfpct60", "tool_in_holder_08272026_jointpos_deminfpct60_episode_indices.json"),
    ("deminfpct40", "tool_in_holder_08272026_jointpos_deminfpct40_episode_indices.json"),
    ("randompct80", "tool_in_holder_08272026_jointpos_randompct80_episode_indices.json"),
    ("randompct60", "tool_in_holder_08272026_jointpos_randompct60_episode_indices.json"),
    ("randompct40", "tool_in_holder_08272026_jointpos_randompct40_episode_indices.json"),
    ("observabilitypct80", "tool_in_holder_08272026_jointpos_observabilitypct80_episode_indices.json"),
    ("observabilitypct60", "tool_in_holder_08272026_jointpos_observabilitypct60_episode_indices.json"),
    ("observabilitypct50", "tool_in_holder_08272026_jointpos_observabilitypct50_episode_indices.json"),
    ("observabilitypct40", "tool_in_holder_08272026_jointpos_observabilitypct40_episode_indices.json"),
)


_WRENCH_TO_HOOK_FILTERED_COMBINED_0617_EPISODE_FILTER_CONFIGS = (
    ("randompct25", "wrench_to_hook_filtered_combined_0617_randompct25_episode_indices.json"),
    ("randompct50", "wrench_to_hook_filtered_combined_0617_randompct50_episode_indices.json"),
    ("randompct75", "wrench_to_hook_filtered_combined_0617_randompct75_episode_indices.json"),
    (
        "observabilitypct25",
        "wrench_to_hook_filtered_combined_0617_observabilitypct25_episode_indices.json",
    ),
    (
        "observabilitypct50",
        "wrench_to_hook_filtered_combined_0617_observabilitypct50_episode_indices.json",
    ),
    (
        "observabilitypct75",
        "wrench_to_hook_filtered_combined_0617_observabilitypct75_episode_indices.json",
    ),
)


def _make_pi05_droid_pen_in_blue_cup_filter_low_mem_config(suffix: str, filter_filename: str) -> TrainConfig:
    return TrainConfig(
        name=f"pi05_droid_pen_in_blue_cup_{suffix}_low_mem_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,
            action_horizon=16,
        ),
        data=LeRobotDROIDDataConfig(
            repo_id="skybhh19/droid_pen_in_blue_cup",
            base_config=DataConfig(
                prompt_from_task=True,
                lerobot_episode_indices_path=(
                    "examples/droid/pen_in_blue_cup/lerobot_filtering_keys/" + filter_filename
                ),
            ),
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=20_000,
        batch_size=32,
        freeze_filter=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,
            action_horizon=16,
        ).get_freeze_filter(),
        ema_decay=None,
        save_interval=4_000,
        keep_period=4_000,
    )


def _make_pi05_droid_pen_in_blue_cup_07272026_filter_low_mem_config(suffix: str, filter_filename: str) -> TrainConfig:
    return TrainConfig(
        name=f"pi05_droid_pen_in_blue_cup_07272026_{suffix}_low_mem_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,
            action_horizon=16,
        ),
        data=LeRobotDROIDDataConfig(
            repo_id="skybhh19/droid_pen_in_blue_cup_07272026",
            base_config=DataConfig(
                prompt_from_task=True,
                lerobot_episode_indices_path=(
                    "examples/droid/pen_in_blue_cup/lerobot_filtering_keys/" + filter_filename
                ),
            ),
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=20_000,
        batch_size=32,
        freeze_filter=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,
            action_horizon=16,
        ).get_freeze_filter(),
        ema_decay=None,
        save_interval=4_000,
        keep_period=4_000,
    )


def _make_pi05_droid_pen_in_blue_cup_09062026_low_mem_config(
    suffix: str | None = None, filter_filename: str | None = None
) -> TrainConfig:
    if (suffix is None) != (filter_filename is None):
        raise ValueError("suffix and filter_filename must either both be set or both be omitted")
    name_suffix = "" if suffix is None else f"_{suffix}"
    episode_indices_path = (
        None if filter_filename is None else "examples/droid/pen_in_blue_cup/lerobot_filtering_keys/" + filter_filename
    )
    model = pi0_config.Pi0Config(
        pi05=True,
        paligemma_variant="gemma_2b_lora",
        action_expert_variant="gemma_300m_lora",
        action_dim=32,
        action_horizon=16,
    )
    return TrainConfig(
        name=f"pi05_droid_pen_in_blue_cup_09062026{name_suffix}_low_mem_finetune",
        model=model,
        data=LeRobotDROIDDataConfig(
            repo_id="skybhh19/droid_pen_in_blue_cup_09062026",
            base_config=DataConfig(
                prompt_from_task=True,
                lerobot_episode_indices_path=episode_indices_path,
            ),
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=20_000,
        batch_size=32,
        freeze_filter=model.get_freeze_filter(),
        ema_decay=None,
        save_interval=4_000,
        keep_period=4_000,
    )


def _make_pi05_droid_pen_in_cup_09122026_low_mem_config(
    suffix: str | None = None, filter_filename: str | None = None
) -> TrainConfig:
    if (suffix is None) != (filter_filename is None):
        raise ValueError("suffix and filter_filename must either both be set or both be omitted")
    name_suffix = "" if suffix is None else f"_{suffix}"
    episode_indices_path = (
        None if filter_filename is None else "examples/droid/pen_in_blue_cup/lerobot_filtering_keys/" + filter_filename
    )
    model = pi0_config.Pi0Config(
        pi05=True,
        paligemma_variant="gemma_2b_lora",
        action_expert_variant="gemma_300m_lora",
        action_dim=32,
        action_horizon=16,
    )
    return TrainConfig(
        name=f"pi05_droid_pen_in_cup_09122026{name_suffix}_low_mem_finetune",
        model=model,
        data=LeRobotDROIDDataConfig(
            repo_id="skybhh19/droid_pen_in_cup_09122026",
            base_config=DataConfig(
                prompt_from_task=True,
                lerobot_episode_indices_path=episode_indices_path,
            ),
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=20_000,
        batch_size=32,
        freeze_filter=model.get_freeze_filter(),
        ema_decay=None,
        save_interval=4_000,
        keep_period=4_000,
    )


def _make_pi05_droid_pen_in_cup_09212026_low_mem_config(subset: str) -> TrainConfig:
    # Preserve the established pi05_droid velocity recipe and pretrained DROID stats.
    base = _make_pi05_droid_pen_in_cup_09122026_low_mem_config()
    indices_path = (
        None
        if subset == "full"
        else f"examples/droid/pen_in_cup_0921/lerobot_filtering_keys/pen_in_cup_09212026_{subset}_episode_indices.json"
    )
    return dataclasses.replace(
        base,
        name=f"pi05_droid_pen_in_cup_09212026_{subset}_low_mem_finetune",
        data=dataclasses.replace(
            base.data,
            repo_id="skybhh19/droid_pen_in_cup_09212026",
            base_config=dataclasses.replace(base.data.base_config, lerobot_episode_indices_path=indices_path),
        ),
        save_interval=20_000,
        keep_period=None,
    )


def _make_pi05_droid_wrench_on_hook_filter_low_mem_config(suffix: str, filter_filename: str) -> TrainConfig:
    return TrainConfig(
        name=f"pi05_droid_wrench_on_hook_{suffix}_low_mem_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,
            action_horizon=16,
        ),
        data=LeRobotDROIDDataConfig(
            repo_id="skybhh19/droid_wrench_on_hook",
            base_config=DataConfig(
                prompt_from_task=True,
                lerobot_episode_indices_path=(
                    "examples/droid/wrench_on_hook/lerobot_filtering_keys/" + filter_filename
                ),
            ),
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=20_000,
        batch_size=32,
        freeze_filter=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,
            action_horizon=16,
        ).get_freeze_filter(),
        ema_decay=None,
        save_interval=4_000,
        keep_period=4_000,
    )


def _make_pi05_droid_wrench_on_hook_06152026_filter_low_mem_config(suffix: str, filter_filename: str) -> TrainConfig:
    return TrainConfig(
        name=f"pi05_droid_wrench_on_hook_06152026_{suffix}_low_mem_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,
            action_horizon=16,
        ),
        data=LeRobotDROIDDataConfig(
            repo_id="skybhh19/droid_wrench_on_hook_06152026",
            base_config=DataConfig(
                prompt_from_task=True,
                lerobot_episode_indices_path=(
                    "examples/droid/wrench_on_hook/lerobot_filtering_keys/" + filter_filename
                ),
            ),
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=20_000,
        batch_size=32,
        freeze_filter=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,
            action_horizon=16,
        ).get_freeze_filter(),
        ema_decay=None,
        save_interval=4_000,
        keep_period=4_000,
    )


def _make_pi05_droid_wrench_on_hook_06202026_filter_low_mem_config(suffix: str, filter_filename: str) -> TrainConfig:
    return TrainConfig(
        name=f"pi05_droid_wrench_on_hook_06202026_{suffix}_low_mem_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,
            action_horizon=16,
        ),
        data=LeRobotDROIDDataConfig(
            repo_id="skybhh19/droid_wrench_on_hook_06202026",
            base_config=DataConfig(
                prompt_from_task=True,
                lerobot_episode_indices_path=(
                    "examples/droid/wrench_on_hook/lerobot_filtering_keys/" + filter_filename
                ),
            ),
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=20_000,
        batch_size=32,
        freeze_filter=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,
            action_horizon=16,
        ).get_freeze_filter(),
        ema_decay=None,
        save_interval=4_000,
        keep_period=4_000,
    )


def _make_pi05_droid_wrench_on_hook_06222026_filter_low_mem_config(
    suffix: str,
    filter_filename: str,
    num_train_steps: int = 20_000,
    save_interval: int = 4_000,
    keep_period: int = 4_000,
) -> TrainConfig:
    return TrainConfig(
        name=f"pi05_droid_wrench_on_hook_06222026_{suffix}_low_mem_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,
            action_horizon=16,
        ),
        data=LeRobotDROIDDataConfig(
            repo_id="skybhh19/droid_wrench_on_hook_06222026",
            base_config=DataConfig(
                prompt_from_task=True,
                lerobot_episode_indices_path=(
                    "examples/droid/wrench_on_hook/lerobot_filtering_keys/" + filter_filename
                ),
            ),
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=num_train_steps,
        batch_size=32,
        freeze_filter=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,
            action_horizon=16,
        ).get_freeze_filter(),
        ema_decay=None,
        save_interval=save_interval,
        keep_period=keep_period,
    )


def _make_pi05_droid_wrench_on_hook_06282026_filter_low_mem_config(suffix: str, filter_filename: str) -> TrainConfig:
    return TrainConfig(
        name=f"pi05_droid_wrench_on_hook_06282026_{suffix}_low_mem_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,
            action_horizon=16,
        ),
        data=LeRobotDROIDDataConfig(
            repo_id="skybhh19/droid_wrench_on_hook_06282026",
            base_config=DataConfig(
                prompt_from_task=True,
                lerobot_episode_indices_path=(
                    "examples/droid/wrench_on_hook/lerobot_filtering_keys/" + filter_filename
                ),
            ),
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=20_000,
        batch_size=32,
        freeze_filter=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,
            action_horizon=16,
        ).get_freeze_filter(),
        ema_decay=None,
        save_interval=4_000,
        keep_period=4_000,
    )


def _make_pi05_droid_wrench_on_hook_06292026_filter_low_mem_config(suffix: str, filter_filename: str) -> TrainConfig:
    return TrainConfig(
        name=f"pi05_droid_wrench_on_hook_06292026_{suffix}_low_mem_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,
            action_horizon=16,
        ),
        data=LeRobotDROIDDataConfig(
            repo_id="skybhh19/droid_wrench_on_hook_06292026",
            base_config=DataConfig(
                prompt_from_task=True,
                lerobot_episode_indices_path=(
                    "examples/droid/wrench_on_hook/lerobot_filtering_keys/" + filter_filename
                ),
            ),
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=20_000,
        batch_size=32,
        freeze_filter=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,
            action_horizon=16,
        ).get_freeze_filter(),
        ema_decay=None,
        save_interval=4_000,
        keep_period=4_000,
    )


def _make_pi05_droid_wrench_on_hook_07222026_filter_low_mem_config(suffix: str, filter_filename: str) -> TrainConfig:
    return TrainConfig(
        name=f"pi05_droid_wrench_on_hook_07222026_{suffix}_low_mem_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,
            action_horizon=16,
        ),
        data=LeRobotDROIDDataConfig(
            repo_id="skybhh19/droid_wrench_on_hook_07222026",
            base_config=DataConfig(
                prompt_from_task=True,
                lerobot_episode_indices_path=(
                    "examples/droid/wrench_on_hook/lerobot_filtering_keys/" + filter_filename
                ),
            ),
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=20_000,
        batch_size=32,
        freeze_filter=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,
            action_horizon=16,
        ).get_freeze_filter(),
        ema_decay=None,
        save_interval=4_000,
        keep_period=4_000,
    )


def _make_pi05_droid_wrench_on_hook_07242026_combined_filter_low_mem_config(
    suffix: str, filter_filename: str
) -> TrainConfig:
    return TrainConfig(
        name=f"pi05_droid_wrench_on_hook_07242026_combined_{suffix}_low_mem_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,
            action_horizon=16,
        ),
        data=LeRobotDROIDDataConfig(
            repo_id="skybhh19/droid_wrench_on_hook_07242026_combined",
            base_config=DataConfig(
                prompt_from_task=True,
                lerobot_episode_indices_path=(
                    "examples/droid/wrench_on_hook/lerobot_filtering_keys/" + filter_filename
                ),
            ),
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=20_000,
        batch_size=32,
        freeze_filter=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,
            action_horizon=16,
        ).get_freeze_filter(),
        ema_decay=None,
        save_interval=4_000,
        keep_period=4_000,
    )


def _make_pi05_droid_wrench_on_hook_07292026_filter_low_mem_config(suffix: str, filter_filename: str) -> TrainConfig:
    return TrainConfig(
        name=f"pi05_droid_wrench_on_hook_07292026_{suffix}_low_mem_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,
            action_horizon=16,
        ),
        data=LeRobotDROIDDataConfig(
            repo_id="skybhh19/droid_wrench_on_hook_07292026",
            base_config=DataConfig(
                prompt_from_task=True,
                lerobot_episode_indices_path=(
                    "examples/droid/wrench_on_hook/lerobot_filtering_keys/" + filter_filename
                ),
            ),
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=20_000,
        batch_size=32,
        freeze_filter=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,
            action_horizon=16,
        ).get_freeze_filter(),
        ema_decay=None,
        save_interval=4_000,
        keep_period=4_000,
    )


def _make_pi05_droid_wrench_to_hook_filtered_combined_0617_filter_low_mem_config(
    suffix: str, filter_filename: str
) -> TrainConfig:
    return TrainConfig(
        name=f"pi05_droid_wrench_to_hook_filtered_combined_0617_{suffix}_low_mem_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,
            action_horizon=16,
        ),
        data=LeRobotDROIDDataConfig(
            repo_id="skybhh19/droid_wrench_to_hook_filtered_combined_0617",
            base_config=DataConfig(
                prompt_from_task=True,
                lerobot_episode_indices_path=(
                    "examples/droid/wrench_on_hook/lerobot_filtering_keys/" + filter_filename
                ),
            ),
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=20_000,
        batch_size=32,
        freeze_filter=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,
            action_horizon=16,
        ).get_freeze_filter(),
        ema_decay=None,
        save_interval=4_000,
        keep_period=4_000,
    )


_PI05_BASE_DROID_JOINTPOS_LORA_MODEL = pi0_config.Pi0Config(
    pi05=True,
    paligemma_variant="gemma_2b_lora",
    action_expert_variant="gemma_300m_lora",
    action_dim=32,
    action_horizon=16,
)


_PI05_BASE_FRANKA_ASSETS = AssetsConfig(
    assets_dir="gs://openpi-assets/checkpoints/pi05_base/assets",
    asset_id="franka",
)


_PI05_ROBOMIMIC_THREADING_OSC_ALL_DATA_ASSETS = AssetsConfig(
    assets_dir="assets/pi05_robomimic_threading_d0_osc_low_mem_finetune",
    asset_id="local/robomimic_threading_d0_osc_v3_256",
)


_PI05_ROBOMIMIC_THREADING_JOINT_ALL_DATA_ASSETS = AssetsConfig(
    assets_dir="assets/pi05_robomimic_threading_d0_joint_low_mem_finetune",
    asset_id="local/robomimic_threading_d0_joint_v3_256",
)


_PI05_ROBOMIMIC_THREADING_D05_JOINT_ALL_DATA_ASSETS = AssetsConfig(
    assets_dir="assets/pi05_robomimic_threading_d05_joint_low_mem_finetune",
    asset_id="local/robomimic_threading_d05_joint_v2_256",
)


_PI05_ROBOMIMIC_THREADING_D05_JOINT_V3_ALL_DATA_ASSETS = AssetsConfig(
    assets_dir="assets/pi05_robomimic_threading_d05_joint_v3_low_mem_finetune",
    asset_id="local/robomimic_threading_d05_joint_v3_256",
)


_PI05_ROBOMIMIC_THREADING_D07_JOINT_ALL_DATA_ASSETS = AssetsConfig(
    assets_dir="assets/pi05_robomimic_threading_d07_joint_low_mem_finetune",
    asset_id="local/robomimic_threading_d07_joint_256",
)


_PI05_ROBOMIMIC_THREADING_D08_JOINT_ALL_DATA_ASSETS = AssetsConfig(
    assets_dir="assets/pi05_robomimic_threading_d08_joint_low_mem_finetune",
    asset_id="local/robomimic_threading_d08_joint_256",
)


_PI05_ROBOMIMIC_THREADING_D06_HARD_JOINT_ALL_DATA_ASSETS = AssetsConfig(
    assets_dir="assets/pi05_robomimic_threading_d06_hard_joint_low_mem_finetune",
    asset_id="local/robomimic_threading_d06_hard_joint_256",
)


_PI05_ROBOMIMIC_THREADING_D06_HARD_JOINT_ABSOLUTE_ALL_DATA_ASSETS = AssetsConfig(
    assets_dir="assets/pi05_robomimic_threading_d06_hard_joint_absolute_low_mem_finetune",
    asset_id="local/robomimic_threading_d06_hard_joint_256",
)


_PI05_ROBOMIMIC_THREADING_D06_HARD_JOINT_1000_ALL_DATA_ASSETS = AssetsConfig(
    assets_dir="assets/pi05_robomimic_threading_d06_hard_joint_1000_low_mem_finetune",
    asset_id="local/robomimic_threading_d06_hard_joint_1000_256",
)


_PI05_ROBOMIMIC_THREADING_D06_HARD_JOINT_1000_ABSOLUTE_ALL_DATA_ASSETS = AssetsConfig(
    assets_dir="assets/pi05_robomimic_threading_d06_hard_joint_1000_absolute_low_mem_finetune",
    asset_id="local/robomimic_threading_d06_hard_joint_1000_256",
)


_PI05_ROBOMIMIC_THREADING_D06_HARDER_JOINT_600_ALL_DATA_ASSETS = AssetsConfig(
    assets_dir="assets/pi05_robomimic_threading_d06_harder_joint_600_low_mem_finetune",
    asset_id="local/robomimic_threading_d06_harder_joint_600_256",
)


_PI05_ROBOMIMIC_THREADING_D06_HARD_WRISTUP_JOINT_300_ALL_DATA_ASSETS = AssetsConfig(
    assets_dir="assets/pi05_robomimic_threading_d06_hard_wristup_joint_300_low_mem_finetune",
    asset_id="local/robomimic_threading_d06_hard_wristup_joint_300_256",
)


_PI05_ROBOMIMIC_THREADING_D06_HARD_WRISTUP_JOINT_200_ALL_DATA_ASSETS = AssetsConfig(
    assets_dir="assets/pi05_robomimic_threading_d06_hard_wristup_joint_200_low_mem_finetune",
    asset_id="local/robomimic_threading_d06_hard_wristup_joint_200_256",
)


_PI05_ROBOMIMIC_THREADING_D06_HARD_WRISTUP_JOINT_400_ALL_DATA_ASSETS = AssetsConfig(
    assets_dir="assets/pi05_robomimic_threading_d06_hard_wristup_joint_400_low_mem_finetune",
    asset_id="local/robomimic_threading_d06_hard_wristup_joint_400_256",
)


_PI05_ROBOMIMIC_THREADING_D06_HARD_WRISTUP_JOINT_600_ALL_DATA_ASSETS = AssetsConfig(
    assets_dir="assets/pi05_robomimic_threading_d06_hard_wristup_joint_600_low_mem_finetune",
    asset_id="local/robomimic_threading_d06_hard_wristup_joint_600_256",
)


_PI05_ROBOMIMIC_THREADING_D09_HARDER_WRISTUP_GRIPPERFRICTION1P5_JOINT_ALL_DATA_ASSETS = AssetsConfig(
    assets_dir="assets/pi05_robomimic_threading_d09_harder_wristup_gripperfriction1p5_joint_low_mem_finetune",
    asset_id="local/robomimic_threading_d09_harder_wristup_gripperfriction1p5_joint_256",
)


_PI05_ROBOMIMIC_THREADING_OSC_LORA_MODEL = pi0_config.Pi0Config(
    pi05=True,
    paligemma_variant="gemma_2b_lora",
    action_expert_variant="gemma_300m_lora",
    action_dim=32,
    action_horizon=16,
    discrete_state_input=True,
)


_PI05_ROBOMIMIC_THREADING_JOINT_FULL_MODEL = pi0_config.Pi0Config(
    pi05=True,
    action_dim=32,
    action_horizon=16,
    discrete_state_input=True,
)


_PI05_ROBOMIMIC_THREADING_JOINT_LORA_MODEL = pi0_config.Pi0Config(
    pi05=True,
    paligemma_variant="gemma_2b_lora",
    action_expert_variant="gemma_300m_lora",
    action_dim=32,
    action_horizon=16,
    discrete_state_input=True,
)


def _make_pi05_robomimic_threading_osc_low_mem_config(
    *,
    name: str,
    episode_indices_path: str | None = None,
    assets: AssetsConfig | None = None,
) -> TrainConfig:
    return TrainConfig(
        name=name,
        model=_PI05_ROBOMIMIC_THREADING_OSC_LORA_MODEL,
        data=LeRobotRobomimicDataConfig(
            repo_id="local/robomimic_threading_d0_osc_v3_256",
            task_config=robomimic_policy.THREADING_OSC,
            base_config=DataConfig(
                prompt_from_task=True,
                lerobot_episode_indices_path=episode_indices_path,
            ),
            assets=assets or AssetsConfig(),
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=1_000,
            peak_lr=5e-5,
            decay_steps=20_000,
            decay_lr=5e-6,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        num_train_steps=20_000,
        freeze_filter=_PI05_ROBOMIMIC_THREADING_OSC_LORA_MODEL.get_freeze_filter(),
        ema_decay=None,
        save_interval=5_000,
        keep_period=5_000,
    )


def _make_pi05_robomimic_threading_joint_config(
    *,
    name: str,
    low_mem: bool,
    repo_id: str = "local/robomimic_threading_d0_joint_v3_256",
    task_config: robomimic_policy.RobomimicTaskConfig = robomimic_policy.THREADING_JOINT,
    assets: AssetsConfig | None = None,
    episode_indices_path: str | None = None,
    num_train_steps: int = 20_000,
) -> TrainConfig:
    model = _PI05_ROBOMIMIC_THREADING_JOINT_LORA_MODEL if low_mem else _PI05_ROBOMIMIC_THREADING_JOINT_FULL_MODEL
    return TrainConfig(
        name=name,
        model=model,
        data=LeRobotRobomimicDataConfig(
            repo_id=repo_id,
            task_config=task_config,
            base_config=DataConfig(
                prompt_from_task=True,
                lerobot_episode_indices_path=episode_indices_path,
            ),
            assets=assets or AssetsConfig(),
        ),
        batch_size=32 if low_mem else 128,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=1_000,
            peak_lr=5e-5,
            decay_steps=20_000,
            decay_lr=5e-6,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=None if low_mem else 0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        num_train_steps=num_train_steps,
        freeze_filter=model.get_freeze_filter() if low_mem else nnx.Nothing(),
        save_interval=5_000,
        keep_period=5_000,
    )


def _make_pi05_base_droid_jointpos_low_mem_config(
    *,
    name: str,
    repo_id: str,
    episode_indices_path: str | None = None,
    assets: AssetsConfig | None = None,
    num_train_steps: int = 20_000,
    batch_size: int = 32,
    save_interval: int = 4_000,
    keep_period: int = 4_000,
) -> TrainConfig:
    return TrainConfig(
        name=name,
        model=_PI05_BASE_DROID_JOINTPOS_LORA_MODEL,
        data=LeRobotDROIDJointPositionDataConfig(
            repo_id=repo_id,
            base_config=DataConfig(
                prompt_from_task=True,
                lerobot_episode_indices_path=episode_indices_path,
            ),
            assets=assets or AssetsConfig(),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        num_train_steps=num_train_steps,
        batch_size=batch_size,
        freeze_filter=_PI05_BASE_DROID_JOINTPOS_LORA_MODEL.get_freeze_filter(),
        ema_decay=None,
        save_interval=save_interval,
        keep_period=keep_period,
    )


def _make_pi05_base_droid_pen_in_blue_cup_07272026_jointpos_filter_low_mem_config(
    suffix: str, filter_filename: str, *, assets: AssetsConfig | None = None, name_tag: str = "jointpos"
) -> TrainConfig:
    return _make_pi05_base_droid_jointpos_low_mem_config(
        name=f"pi05_base_droid_pen_in_blue_cup_07272026_{name_tag}_{suffix}_low_mem_finetune",
        repo_id="skybhh19/droid_pen_in_blue_cup_07272026_jointpos",
        episode_indices_path="examples/droid/pen_in_blue_cup/lerobot_filtering_keys/" + filter_filename,
        assets=assets,
    )


def _make_pi05_base_droid_wrench_on_hook_07292026_jointpos_filter_low_mem_config(
    suffix: str, filter_filename: str, *, assets: AssetsConfig | None = None, name_tag: str = "jointpos"
) -> TrainConfig:
    return _make_pi05_base_droid_jointpos_low_mem_config(
        name=f"pi05_base_droid_wrench_on_hook_07292026_{name_tag}_{suffix}_low_mem_finetune",
        repo_id="skybhh19/droid_wrench_on_hook_07292026_jointpos",
        episode_indices_path="examples/droid/wrench_on_hook/lerobot_filtering_keys/" + filter_filename,
        assets=assets,
    )


def _make_pi05_base_droid_wrench_on_hook_08012026_jointpos_filter_low_mem_config(
    suffix: str, filter_filename: str, *, assets: AssetsConfig | None = None, name_tag: str = "jointpos"
) -> TrainConfig:
    return _make_pi05_base_droid_jointpos_low_mem_config(
        name=f"pi05_base_droid_wrench_on_hook_08012026_{name_tag}_{suffix}_low_mem_finetune",
        repo_id="skybhh19/droid_wrench_on_hook_08012026_jointpos",
        episode_indices_path="examples/droid/wrench_on_hook/lerobot_filtering_keys/" + filter_filename,
        assets=assets,
    )


def _make_pi05_base_droid_wrench_on_hook_08242026_jointpos_filter_low_mem_config(
    suffix: str, filter_filename: str, *, assets: AssetsConfig | None = None, name_tag: str = "jointpos"
) -> TrainConfig:
    return _make_pi05_base_droid_jointpos_low_mem_config(
        name=f"pi05_base_droid_wrench_on_hook_08242026_{name_tag}_{suffix}_low_mem_finetune",
        repo_id="skybhh19/droid_wrench_on_hook_08242026_jointpos",
        episode_indices_path="examples/droid/wrench_on_hook/lerobot_filtering_keys/" + filter_filename,
        assets=assets,
    )


def _make_pi05_base_droid_wrench_on_hook_08252026_jointpos_filter_low_mem_config(
    suffix: str, filter_filename: str, *, assets: AssetsConfig | None = None, name_tag: str = "jointpos"
) -> TrainConfig:
    return _make_pi05_base_droid_jointpos_low_mem_config(
        name=f"pi05_base_droid_wrench_on_hook_08252026_{name_tag}_{suffix}_low_mem_finetune",
        repo_id="skybhh19/droid_wrench_on_hook_08252026_jointpos",
        episode_indices_path="examples/droid/wrench_on_hook/lerobot_filtering_keys/" + filter_filename,
        assets=assets,
    )


def _make_pi05_base_droid_wrench_on_hook_09072026_jointpos_filter_low_mem_config(
    suffix: str, filter_filename: str
) -> TrainConfig:
    return _make_pi05_base_droid_jointpos_low_mem_config(
        name=f"pi05_base_droid_wrench_on_hook_09072026_jointpos_franka_stats_{suffix}_low_mem_finetune",
        repo_id="skybhh19/droid_wrench_on_hook_09072026_jointpos",
        episode_indices_path="examples/droid/wrench_on_hook/lerobot_filtering_keys/" + filter_filename,
        assets=_PI05_BASE_FRANKA_ASSETS,
    )


def _make_pi05_base_droid_wrench_on_hook_09082026_round2_jointpos_filter_low_mem_config(
    suffix: str, filter_filename: str
) -> TrainConfig:
    return _make_pi05_base_droid_jointpos_low_mem_config(
        name=f"pi05_base_droid_wrench_on_hook_09082026_round2_jointpos_franka_stats_{suffix}_low_mem_finetune",
        repo_id="skybhh19/droid_wrench_on_hook_09082026_round2_jointpos",
        episode_indices_path="examples/droid/wrench_on_hook/lerobot_filtering_keys/" + filter_filename,
        assets=_PI05_BASE_FRANKA_ASSETS,
    )


def _make_pi05_base_droid_wrench_on_hook_09112026_jointpos_filter_low_mem_config(
    suffix: str, filter_filename: str
) -> TrainConfig:
    return _make_pi05_base_droid_jointpos_low_mem_config(
        name=f"pi05_base_droid_wrench_on_hook_09112026_jointpos_franka_stats_{suffix}_low_mem_finetune",
        repo_id="skybhh19/droid_wrench_on_hook_09112026_jointpos",
        episode_indices_path="examples/droid/wrench_on_hook/lerobot_filtering_keys/" + filter_filename,
        assets=_PI05_BASE_FRANKA_ASSETS,
    )


def _make_pi05_base_droid_spatula_on_hook_09112026_jointpos_filter_low_mem_config(
    suffix: str, filter_filename: str
) -> TrainConfig:
    return _make_pi05_base_droid_jointpos_low_mem_config(
        name=f"pi05_base_droid_spatula_on_hook_09112026_jointpos_franka_stats_{suffix}_low_mem_finetune",
        repo_id="skybhh19/droid_spatula_on_hook_09112026_jointpos",
        episode_indices_path="examples/droid/wrench_on_hook/lerobot_filtering_keys/" + filter_filename,
        assets=_PI05_BASE_FRANKA_ASSETS,
    )


def _make_pi05_base_droid_tool_in_holder_08272026_jointpos_filter_low_mem_config(
    suffix: str, filter_filename: str, *, assets: AssetsConfig | None = None, name_tag: str = "jointpos"
) -> TrainConfig:
    config = _make_pi05_base_droid_jointpos_low_mem_config(
        name=f"pi05_base_droid_tool_in_holder_08272026_{name_tag}_{suffix}_low_mem_finetune",
        repo_id="skybhh19/droid_tool_in_holder_08272026_jointpos",
        episode_indices_path="examples/droid/tool_in_holder/lerobot_filtering_keys/" + filter_filename,
        assets=assets,
    )
    if suffix in ("deminfpct80", "deminfpct60", "deminfpct40"):
        # train.py always saves the last step (19999); skip all intermediate saves.
        return dataclasses.replace(config, save_interval=config.num_train_steps, keep_period=None)
    return config


def _make_cup_hanging_09132026_config(checkpoint: str, subset: str) -> TrainConfig:
    jointpos = checkpoint == "pi05_base"
    space = "jointpos" if jointpos else "jointvel"
    model = pi0_config.Pi0Config(
        pi05=True,
        paligemma_variant="gemma_2b_lora",
        action_expert_variant="gemma_300m_lora",
        action_dim=32,
        action_horizon=16,
    )
    data_factory = LeRobotDROIDJointPositionDataConfig if jointpos else LeRobotDROIDDataConfig
    filter_path = (
        None
        if subset == "full"
        else (f"examples/droid/cup_hanging/lerobot_filtering_keys/cup_hanging_09132026_{subset}_episode_indices.json")
    )
    return TrainConfig(
        name=f"{checkpoint}_cup_hanging_09132026_{subset}_low_mem_finetune",
        model=model,
        data=data_factory(
            repo_id=f"skybhh19/droid_cup_hanging_09132026_{space}",
            base_config=DataConfig(prompt_from_task=True, lerobot_episode_indices_path=filter_path),
            assets=AssetsConfig(
                assets_dir=f"gs://openpi-assets/checkpoints/{checkpoint}/assets",
                asset_id="franka" if jointpos else "droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(f"gs://openpi-assets/checkpoints/{checkpoint}/params"),
        num_train_steps=20_000,
        batch_size=32,
        freeze_filter=model.get_freeze_filter(),
        ema_decay=None,
        save_interval=4_000,
        keep_period=4_000,
    )


def _make_pi05_base_droid_ethernet_20261210_config(subset: str) -> TrainConfig:
    prompt = "Insert the Ethernet cable into the port"
    config = _make_pi05_base_droid_jointpos_low_mem_config(
        name=f"pi05_base_droid_ethernet_20261210_jointpos_franka_stats_{subset}_low_mem_finetune",
        repo_id="jasonyan/droid_ethernet_20261210_jointpos",
        save_interval=20_000,
        episode_indices_path=None
        if subset == "full"
        else f"examples/droid/ethernet_1210/lerobot_filtering_keys/ethernet_20261210_{subset}_episode_indices.json",
        assets=AssetsConfig(
            assets_dir="/iris/u/tiangao/projects/openpi/assets/pi05_base_pretrained",
            asset_id="franka",
        ),
    )
    return dataclasses.replace(
        config,
        data=dataclasses.replace(
            config.data,
            default_prompt=prompt,
            base_config=dataclasses.replace(config.data.base_config, prompt_from_task=False),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(
            "/iliad/u/tiangao/projects/openpi/data/openpi_cache/openpi-assets/checkpoints/pi05_base/params"
        ),
        keep_period=None,
        policy_metadata={
            "task_prompt": prompt,
            "exterior_camera_id": "23404442",
            "wrist_camera_id": "17471093",
            "ignored_camera_ids": ["31078156"],
            "action_space": "joint_position",
        },
    )


# Use `get_config` if you need to get a config by name in your code.
_CONFIGS = [
    *(
        _make_pi05_base_droid_ethernet_20261210_config(subset)
        for subset in (
            "observabilitypct80",
            "observabilitypct60",
            "observabilitypct40",
            "full",
            "randompct80",
            "randompct60",
            "randompct40",
        )
    ),
    *(
        _make_pi05_droid_pen_in_cup_09212026_low_mem_config(subset)
        for subset in (
            "full",
            "observabilitypct80",
            "observabilitypct70",
            "observabilitypct60",
            "randompct80",
            "randompct70",
            "randompct60",
        )
    ),
    *(
        dataclasses.replace(
            _make_pi05_base_droid_jointpos_low_mem_config(
                name=f"pi05_base_pumpkin_straw_09212026_{subset}_low_mem_finetune",
                repo_id="skybhh19/droid_pumpkin_straw_09212026_jointpos",
                episode_indices_path=None
                if subset == "full"
                else (
                    "examples/droid/pumpkin_straw_0921/lerobot_filtering_keys/"
                    f"pumpkin_straw_09212026_{subset}_episode_indices.json"
                ),
                assets=_PI05_BASE_FRANKA_ASSETS,
                save_interval=20_000,
            ),
            keep_period=None,
        )
        for subset in (
            "full",
            "observabilitypct80",
            "observabilitypct70",
            "observabilitypct60",
            "randompct80",
            "randompct70",
            "randompct60",
        )
    ),
    *(
        _make_pi05_base_droid_jointpos_low_mem_config(
            name=f"pi05_base_pumpkin_straw_09182026_{subset}_low_mem_finetune",
            repo_id="skybhh19/droid_pumpkin_straw_09182026_jointpos",
            episode_indices_path=None
            if subset == "full"
            else (
                "examples/droid/pumpkin_straw_0918/lerobot_filtering_keys/"
                f"pumpkin_straw_09182026_{subset}_episode_indices.json"
            ),
            assets=_PI05_BASE_FRANKA_ASSETS,
        )
        for subset in (
            "full",
            "randompct80",
            "randompct60",
            "randompct40",
            "observabilitypct80",
            "observabilitypct60",
            "observabilitypct40",
        )
    ),
    *(
        _make_pi05_base_droid_jointpos_low_mem_config(
            name=f"pi05_base_cup_hanging_09142026_{subset}_low_mem_finetune",
            repo_id="skybhh19/droid_cup_hanging_09142026_jointpos",
            episode_indices_path=None
            if subset == "full"
            else (
                "examples/droid/cup_hanging_0914/lerobot_filtering_keys/"
                f"cup_hanging_09142026_{subset}_episode_indices.json"
            ),
            assets=_PI05_BASE_FRANKA_ASSETS,
        )
        for subset in (
            "full",
            "randompct80",
            "randompct60",
            "randompct40",
            "observabilitypct80",
            "observabilitypct60",
            "observabilitypct40",
        )
    ),
    *(
        _make_pi05_base_droid_jointpos_low_mem_config(
            name=f"pi05_base_cup_hanging_0913_09162026_{subset}_low_mem_finetune",
            repo_id="skybhh19/droid_cup_hanging_0913_09162026_jointpos",
            episode_indices_path=None
            if subset == "full"
            else (
                "examples/droid/cup_hanging_0913_0916/lerobot_filtering_keys/"
                f"cup_hanging_0913_09162026_{subset}_episode_indices.json"
            ),
            assets=_PI05_BASE_FRANKA_ASSETS,
        )
        for subset in (
            "full",
            "randompct80",
            "randompct60",
            "randompct40",
            "observabilitypct80",
            "observabilitypct60",
            "observabilitypct40",
        )
    ),
    *(
        _make_pi05_base_droid_jointpos_low_mem_config(
            name=f"pi05_base_cup_hanging_09162026_{subset}_low_mem_finetune",
            repo_id="skybhh19/droid_cup_hanging_09162026_jointpos",
            episode_indices_path=None
            if subset == "full"
            else (
                "examples/droid/cup_hanging_0916/lerobot_filtering_keys/"
                f"cup_hanging_09162026_{subset}_episode_indices.json"
            ),
            assets=_PI05_BASE_FRANKA_ASSETS,
        )
        for subset in (
            "full",
            "randompct80",
            "randompct60",
            "randompct40",
            "observabilitypct80",
            "observabilitypct60",
            "observabilitypct40",
        )
    ),
    _make_pi05_base_droid_jointpos_low_mem_config(
        name="pi05_base_pumpkin_straw_09152026_full_low_mem_finetune",
        repo_id="skybhh19/droid_pumpkin_straw_09152026_jointpos",
        assets=_PI05_BASE_FRANKA_ASSETS,
    ),
    *(
        dataclasses.replace(
            _make_cup_hanging_09132026_config("pi05_base", subset),
            name=f"pi05_base_cup_hanging_09152026_{subset}_low_mem_finetune",
            data=LeRobotDROIDJointPositionDataConfig(
                repo_id="skybhh19/droid_cup_hanging_09152026_jointpos",
                base_config=DataConfig(
                    prompt_from_task=True,
                    lerobot_episode_indices_path=None
                    if subset == "full"
                    else (
                        "examples/droid/cup_hanging_0915/lerobot_filtering_keys/"
                        f"cup_hanging_09152026_{subset}_episode_indices.json"
                    ),
                ),
                assets=_PI05_BASE_FRANKA_ASSETS,
            ),
        )
        for subset in (
            "full",
            "randompct80",
            "randompct60",
            "randompct40",
            "observabilitypct80",
            "observabilitypct60",
            "observabilitypct40",
        )
    ),
    *(
        _make_cup_hanging_09132026_config(checkpoint, subset)
        for checkpoint in ("pi05_base", "pi05_droid")
        for subset in ("full", "randompct60", "observabilitypct60", "observabilitypct30")
    ),
    *(
        _make_cup_hanging_09132026_config("pi05_base", subset)
        for subset in ("randompct80", "randompct40", "observabilitypct80", "observabilitypct40")
    ),
    *(
        _make_cup_hanging_09132026_config("pi05_base", subset)
        for subset in ("cmi_extrapct80", "cmi_extrapct60", "cmi_extrapct40")
    ),
    *(
        dataclasses.replace(
            _make_cup_hanging_09132026_config("pi05_base", subset),
            save_interval=20_000,
            keep_period=None,
        )
        for subset in ("deminfpct80", "deminfpct60", "deminfpct40")
    ),
    #
    # Inference Aloha configs.
    #
    TrainConfig(
        name="pi0_aloha",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            assets=AssetsConfig(asset_id="trossen"),
        ),
        policy_metadata={"reset_pose": [0, -1.5, 1.5, 0, 0, 0]},
    ),
    TrainConfig(
        name="pi05_aloha",
        model=pi0_config.Pi0Config(pi05=True),
        data=LeRobotAlohaDataConfig(
            assets=AssetsConfig(asset_id="trossen"),
        ),
        policy_metadata={"reset_pose": [0, -1.5, 1.5, 0, 0, 0]},
    ),
    TrainConfig(
        name="pi0_aloha_towel",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            assets=AssetsConfig(asset_id="trossen"),
            default_prompt="fold the towel",
        ),
        policy_metadata={"reset_pose": [0, -1.5, 1.5, 0, 0, 0]},
    ),
    TrainConfig(
        name="pi0_aloha_tupperware",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            assets=AssetsConfig(asset_id="trossen"),
            default_prompt="open the tupperware and put the food on the plate",
        ),
        policy_metadata={"reset_pose": [0, -1.5, 1.5, 0, 0, 0]},
    ),
    #
    # Inference DROID configs.
    #
    TrainConfig(
        name="pi0_droid",
        model=pi0_config.Pi0Config(action_horizon=10),
        data=SimpleDataConfig(
            assets=AssetsConfig(asset_id="droid"),
            data_transforms=lambda model: _transforms.Group(
                inputs=[droid_policy.DroidInputs(model_type=ModelType.PI0)],
                outputs=[droid_policy.DroidOutputs()],
            ),
            base_config=DataConfig(
                prompt_from_task=True,
            ),
        ),
    ),
    TrainConfig(
        name="pi0_fast_droid",
        model=pi0_fast.Pi0FASTConfig(action_dim=8, action_horizon=10),
        data=SimpleDataConfig(
            assets=AssetsConfig(asset_id="droid"),
            data_transforms=lambda model: _transforms.Group(
                inputs=[droid_policy.DroidInputs(model_type=ModelType.PI0_FAST)],
                outputs=[droid_policy.DroidOutputs()],
            ),
            base_config=DataConfig(
                prompt_from_task=True,
            ),
        ),
    ),
    TrainConfig(
        name="pi05_droid",
        model=pi0_config.Pi0Config(action_horizon=15, pi05=True),
        data=SimpleDataConfig(
            assets=AssetsConfig(asset_id="droid"),
            data_transforms=lambda model: _transforms.Group(
                inputs=[droid_policy.DroidInputs(model_type=ModelType.PI05)],
                outputs=[droid_policy.DroidOutputs()],
            ),
            base_config=DataConfig(
                prompt_from_task=True,
            ),
        ),
    ),
    #
    # Fine-tuning Libero configs.
    #
    # These train configs define the hyperparameters for fine-tuning the base model on your own dataset.
    # They are used to define key elements like the dataset you are training on, the base checkpoint you
    # are using, and other hyperparameters like how many training steps to run or what learning rate to use.
    # For your own dataset, you can copy this class and modify the dataset name, and data transforms based on
    # the comments below.
    TrainConfig(
        # Change the name to reflect your model and dataset.
        name="pi0_libero",
        # Here you define the model config -- In this example we use pi0 as the model
        # architecture and perform *full* finetuning. in the examples below we show how to modify
        # this to perform *low-memory* (LORA) finetuning and use pi0-FAST as an alternative architecture.
        model=pi0_config.Pi0Config(),
        # Here you define the dataset you are training on. In this example we use the Libero
        # dataset. For your own dataset, you can change the repo_id to point to your dataset.
        # Also modify the DataConfig to use the new config you made for your dataset above.
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(
                # This flag determines whether we load the prompt (i.e. the task instruction) from the
                # ``task`` field in the LeRobot dataset. If set to True, the prompt will show up in
                # a field called ``prompt`` in the input dict. The recommended setting is True.
                prompt_from_task=True,
            ),
            extra_delta_transform=True,
        ),
        # Here you define which pre-trained checkpoint you want to load to initialize the model.
        # This should match the model config you chose above -- i.e. in this case we use the pi0 base model.
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        # Below you can define other hyperparameters like the learning rate, number of training steps, etc.
        # Check the base TrainConfig class for a full list of available hyperparameters.
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi0_libero_low_mem_finetune",
        # Here is an example of loading a pi0 model for LoRA fine-tuning.
        model=pi0_config.Pi0Config(paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"),
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=True,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=30_000,
        # The freeze filter defines which parameters should be frozen during training.
        # We have a convenience function in the model config that returns the default freeze filter
        # for the given model config for LoRA finetuning. Just make sure it matches the model config
        # you chose above.
        freeze_filter=pi0_config.Pi0Config(
            paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"
        ).get_freeze_filter(),
        # Turn off EMA for LoRA finetuning.
        ema_decay=None,
    ),
    TrainConfig(
        name="pi0_fast_libero",
        # Here is an example of loading a pi0-FAST model for full finetuning.
        # Modify action_dim and action_horizon to match your dataset (action horizon is equal to
        # the desired action chunk length).
        # The max_token_len is the maximum number of (non-image) tokens the model can handle.
        # This includes the tokenized prompt, proprioceptive state, and (FAST-tokenized) action tokens.
        # Choosing this value too small may chop off tokens at the end of your sequence (the code will throw
        # a warning), while choosing it too large will waste memory (since we pad each batch element to the
        # max_token_len). A good rule of thumb is to use approx 180 for single-arm robots, and approx 250 for
        # two-arm robots. Generally, err on the lower side here first, and potentially increase the value if
        # you see many warnings being thrown during training.
        model=pi0_fast.Pi0FASTConfig(action_dim=7, action_horizon=10, max_token_len=180),
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=True,
        ),
        # Note that we load the pi0-FAST base model checkpoint here.
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_fast_base/params"),
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi0_fast_libero_low_mem_finetune",
        # Here is an example of loading a pi0-FAST model for LoRA finetuning.
        # For setting action_dim, action_horizon, and max_token_len, see the comments above.
        model=pi0_fast.Pi0FASTConfig(
            action_dim=7, action_horizon=10, max_token_len=180, paligemma_variant="gemma_2b_lora"
        ),
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=True,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_fast_base/params"),
        num_train_steps=30_000,
        # Again, make sure to match the model config above when extracting the freeze filter
        # that specifies which parameters should be frozen during LoRA finetuning.
        freeze_filter=pi0_fast.Pi0FASTConfig(
            action_dim=7, action_horizon=10, max_token_len=180, paligemma_variant="gemma_2b_lora"
        ).get_freeze_filter(),
        # Turn off EMA for LoRA finetuning.
        ema_decay=None,
    ),
    TrainConfig(
        name="pi05_libero",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=10, discrete_state_input=False),
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
        ),
        batch_size=256,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi05_robomimic_threading_d0_osc_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_dim=32,
            action_horizon=16,
            discrete_state_input=True,
        ),
        data=LeRobotRobomimicDataConfig(
            repo_id="local/robomimic_threading_d0_osc_v3_256",
            task_config=robomimic_policy.THREADING_OSC,
            base_config=DataConfig(prompt_from_task=True),
        ),
        batch_size=128,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=1_000,
            peak_lr=5e-5,
            decay_steps=20_000,
            decay_lr=5e-6,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        num_train_steps=20_000,
        save_interval=5_000,
        keep_period=5_000,
    ),
    _make_pi05_robomimic_threading_osc_low_mem_config(
        name="pi05_robomimic_threading_d0_osc_low_mem_finetune",
    ),
    _make_pi05_robomimic_threading_osc_low_mem_config(
        name="pi05_robomimic_threading_d0_osc_label_full_low_mem_finetune",
        episode_indices_path=(
            "examples/robomimic/threading_osc/lerobot_filtering_keys/"
            "threading_d0_osc_v3_256_label_full_episode_indices.json"
        ),
        assets=_PI05_ROBOMIMIC_THREADING_OSC_ALL_DATA_ASSETS,
    ),
    _make_pi05_robomimic_threading_osc_low_mem_config(
        name="pi05_robomimic_threading_d0_osc_label_partial_low_mem_finetune",
        episode_indices_path=(
            "examples/robomimic/threading_osc/lerobot_filtering_keys/"
            "threading_d0_osc_v3_256_label_partial_episode_indices.json"
        ),
        assets=_PI05_ROBOMIMIC_THREADING_OSC_ALL_DATA_ASSETS,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d0_joint_finetune",
        low_mem=False,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d0_joint_low_mem_finetune",
        low_mem=True,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d0_joint_label_full_low_mem_finetune",
        low_mem=True,
        episode_indices_path=(
            "examples/robomimic/threading_joint/lerobot_filtering_keys/"
            "threading_d0_joint_v3_256_label_full_episode_indices.json"
        ),
        assets=_PI05_ROBOMIMIC_THREADING_JOINT_ALL_DATA_ASSETS,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d0_joint_label_partial_low_mem_finetune",
        low_mem=True,
        episode_indices_path=(
            "examples/robomimic/threading_joint/lerobot_filtering_keys/"
            "threading_d0_joint_v3_256_label_partial_episode_indices.json"
        ),
        assets=_PI05_ROBOMIMIC_THREADING_JOINT_ALL_DATA_ASSETS,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d0_joint_franka_stats_finetune",
        low_mem=False,
        assets=_PI05_BASE_FRANKA_ASSETS,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d0_joint_franka_stats_low_mem_finetune",
        low_mem=True,
        assets=_PI05_BASE_FRANKA_ASSETS,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d05_joint_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d05_joint_v2_256",
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d05_joint_full_only_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d05_joint_v2_256",
        episode_indices_path=(
            "examples/robomimic/threading_d05_joint/lerobot_filtering_keys/"
            "threading_d05_joint_v2_256_full_only_episode_indices.json"
        ),
        assets=_PI05_ROBOMIMIC_THREADING_D05_JOINT_ALL_DATA_ASSETS,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d05_joint_partial_only_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d05_joint_v2_256",
        episode_indices_path=(
            "examples/robomimic/threading_d05_joint/lerobot_filtering_keys/"
            "threading_d05_joint_v2_256_partial_only_episode_indices.json"
        ),
        assets=_PI05_ROBOMIMIC_THREADING_D05_JOINT_ALL_DATA_ASSETS,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d05_joint_v3_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d05_joint_v3_256",
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d05_joint_v3_full_only_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d05_joint_v3_256",
        episode_indices_path=(
            "examples/robomimic/threading_d05_joint_v3/lerobot_filtering_keys/"
            "threading_d05_joint_v3_256_full_only_episode_indices.json"
        ),
        assets=_PI05_ROBOMIMIC_THREADING_D05_JOINT_V3_ALL_DATA_ASSETS,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d05_joint_v3_partial_only_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d05_joint_v3_256",
        episode_indices_path=(
            "examples/robomimic/threading_d05_joint_v3/lerobot_filtering_keys/"
            "threading_d05_joint_v3_256_partial_only_episode_indices.json"
        ),
        assets=_PI05_ROBOMIMIC_THREADING_D05_JOINT_V3_ALL_DATA_ASSETS,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d07_joint_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d07_joint_256",
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d07_joint_full_only_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d07_joint_256",
        episode_indices_path=(
            "examples/robomimic/threading_d07_joint/lerobot_filtering_keys/"
            "threading_d07_joint_256_full_only_episode_indices.json"
        ),
        assets=_PI05_ROBOMIMIC_THREADING_D07_JOINT_ALL_DATA_ASSETS,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d07_joint_partial_only_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d07_joint_256",
        episode_indices_path=(
            "examples/robomimic/threading_d07_joint/lerobot_filtering_keys/"
            "threading_d07_joint_256_partial_only_episode_indices.json"
        ),
        assets=_PI05_ROBOMIMIC_THREADING_D07_JOINT_ALL_DATA_ASSETS,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d08_joint_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d08_joint_256",
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d08_joint_full_only_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d08_joint_256",
        episode_indices_path=(
            "examples/robomimic/threading_d08_joint/lerobot_filtering_keys/"
            "threading_d08_joint_256_full_only_episode_indices.json"
        ),
        assets=_PI05_ROBOMIMIC_THREADING_D08_JOINT_ALL_DATA_ASSETS,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d08_joint_partial_only_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d08_joint_256",
        episode_indices_path=(
            "examples/robomimic/threading_d08_joint/lerobot_filtering_keys/"
            "threading_d08_joint_256_partial_only_episode_indices.json"
        ),
        assets=_PI05_ROBOMIMIC_THREADING_D08_JOINT_ALL_DATA_ASSETS,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d08_joint_30k_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d08_joint_256",
        assets=_PI05_ROBOMIMIC_THREADING_D08_JOINT_ALL_DATA_ASSETS,
        num_train_steps=30_000,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d08_joint_full_only_30k_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d08_joint_256",
        episode_indices_path=(
            "examples/robomimic/threading_d08_joint/lerobot_filtering_keys/"
            "threading_d08_joint_256_full_only_episode_indices.json"
        ),
        assets=_PI05_ROBOMIMIC_THREADING_D08_JOINT_ALL_DATA_ASSETS,
        num_train_steps=30_000,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d08_joint_partial_only_30k_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d08_joint_256",
        episode_indices_path=(
            "examples/robomimic/threading_d08_joint/lerobot_filtering_keys/"
            "threading_d08_joint_256_partial_only_episode_indices.json"
        ),
        assets=_PI05_ROBOMIMIC_THREADING_D08_JOINT_ALL_DATA_ASSETS,
        num_train_steps=30_000,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d08_joint_full_only_40k_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d08_joint_256",
        episode_indices_path=(
            "examples/robomimic/threading_d08_joint/lerobot_filtering_keys/"
            "threading_d08_joint_256_full_only_episode_indices.json"
        ),
        assets=_PI05_ROBOMIMIC_THREADING_D08_JOINT_ALL_DATA_ASSETS,
        num_train_steps=40_000,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d08_joint_full_only_50k_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d08_joint_256",
        episode_indices_path=(
            "examples/robomimic/threading_d08_joint/lerobot_filtering_keys/"
            "threading_d08_joint_256_full_only_episode_indices.json"
        ),
        assets=_PI05_ROBOMIMIC_THREADING_D08_JOINT_ALL_DATA_ASSETS,
        num_train_steps=50_000,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d06_hard_joint_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d06_hard_joint_256",
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d06_hard_joint_full_only_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d06_hard_joint_256",
        episode_indices_path=(
            "examples/robomimic/threading_d06_hard_joint/lerobot_filtering_keys/"
            "threading_d06_hard_joint_256_full_only_episode_indices.json"
        ),
        assets=_PI05_ROBOMIMIC_THREADING_D06_HARD_JOINT_ALL_DATA_ASSETS,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d06_hard_joint_partial_only_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d06_hard_joint_256",
        episode_indices_path=(
            "examples/robomimic/threading_d06_hard_joint/lerobot_filtering_keys/"
            "threading_d06_hard_joint_256_partial_only_episode_indices.json"
        ),
        assets=_PI05_ROBOMIMIC_THREADING_D06_HARD_JOINT_ALL_DATA_ASSETS,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d06_hard_joint_sampled_100_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d06_hard_joint_256",
        episode_indices_path=(
            "examples/robomimic/threading_d06_hard_joint/lerobot_filtering_keys/"
            "threading_d06_hard_joint_256_sampled_100_episode_indices.json"
        ),
        assets=_PI05_ROBOMIMIC_THREADING_D06_HARD_JOINT_ALL_DATA_ASSETS,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d06_hard_joint_sampled_full_only_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d06_hard_joint_256",
        episode_indices_path=(
            "examples/robomimic/threading_d06_hard_joint/lerobot_filtering_keys/"
            "threading_d06_hard_joint_256_sampled_full_only_episode_indices.json"
        ),
        assets=_PI05_ROBOMIMIC_THREADING_D06_HARD_JOINT_ALL_DATA_ASSETS,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d06_hard_joint_sampled_partial_only_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d06_hard_joint_256",
        episode_indices_path=(
            "examples/robomimic/threading_d06_hard_joint/lerobot_filtering_keys/"
            "threading_d06_hard_joint_256_sampled_partial_only_episode_indices.json"
        ),
        assets=_PI05_ROBOMIMIC_THREADING_D06_HARD_JOINT_ALL_DATA_ASSETS,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d06_hard_joint_absolute_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d06_hard_joint_256",
        task_config=robomimic_policy.THREADING_JOINT_ABSOLUTE,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d06_hard_joint_absolute_full_only_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d06_hard_joint_256",
        task_config=robomimic_policy.THREADING_JOINT_ABSOLUTE,
        episode_indices_path=(
            "examples/robomimic/threading_d06_hard_joint/lerobot_filtering_keys/"
            "threading_d06_hard_joint_256_full_only_episode_indices.json"
        ),
        assets=_PI05_ROBOMIMIC_THREADING_D06_HARD_JOINT_ABSOLUTE_ALL_DATA_ASSETS,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d06_hard_joint_absolute_partial_only_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d06_hard_joint_256",
        task_config=robomimic_policy.THREADING_JOINT_ABSOLUTE,
        episode_indices_path=(
            "examples/robomimic/threading_d06_hard_joint/lerobot_filtering_keys/"
            "threading_d06_hard_joint_256_partial_only_episode_indices.json"
        ),
        assets=_PI05_ROBOMIMIC_THREADING_D06_HARD_JOINT_ABSOLUTE_ALL_DATA_ASSETS,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d06_hard_joint_1000_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d06_hard_joint_1000_256",
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d06_hard_joint_1000_full_only_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d06_hard_joint_1000_256",
        episode_indices_path=(
            "examples/robomimic/threading_d06_hard_joint_1000/lerobot_filtering_keys/"
            "threading_d06_hard_joint_1000_256_full_only_episode_indices.json"
        ),
        assets=_PI05_ROBOMIMIC_THREADING_D06_HARD_JOINT_1000_ALL_DATA_ASSETS,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d06_hard_joint_1000_partial_only_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d06_hard_joint_1000_256",
        episode_indices_path=(
            "examples/robomimic/threading_d06_hard_joint_1000/lerobot_filtering_keys/"
            "threading_d06_hard_joint_1000_256_partial_only_episode_indices.json"
        ),
        assets=_PI05_ROBOMIMIC_THREADING_D06_HARD_JOINT_1000_ALL_DATA_ASSETS,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d06_hard_joint_1000_absolute_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d06_hard_joint_1000_256",
        task_config=robomimic_policy.THREADING_JOINT_ABSOLUTE,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d06_hard_joint_1000_absolute_full_only_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d06_hard_joint_1000_256",
        task_config=robomimic_policy.THREADING_JOINT_ABSOLUTE,
        episode_indices_path=(
            "examples/robomimic/threading_d06_hard_joint_1000/lerobot_filtering_keys/"
            "threading_d06_hard_joint_1000_256_full_only_episode_indices.json"
        ),
        assets=_PI05_ROBOMIMIC_THREADING_D06_HARD_JOINT_1000_ABSOLUTE_ALL_DATA_ASSETS,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d06_hard_joint_1000_absolute_partial_only_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d06_hard_joint_1000_256",
        task_config=robomimic_policy.THREADING_JOINT_ABSOLUTE,
        episode_indices_path=(
            "examples/robomimic/threading_d06_hard_joint_1000/lerobot_filtering_keys/"
            "threading_d06_hard_joint_1000_256_partial_only_episode_indices.json"
        ),
        assets=_PI05_ROBOMIMIC_THREADING_D06_HARD_JOINT_1000_ABSOLUTE_ALL_DATA_ASSETS,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d06_hard_joint_1000_30k_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d06_hard_joint_1000_256",
        assets=_PI05_ROBOMIMIC_THREADING_D06_HARD_JOINT_1000_ALL_DATA_ASSETS,
        num_train_steps=30_000,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d06_hard_joint_1000_full_only_30k_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d06_hard_joint_1000_256",
        episode_indices_path=(
            "examples/robomimic/threading_d06_hard_joint_1000/lerobot_filtering_keys/"
            "threading_d06_hard_joint_1000_256_full_only_episode_indices.json"
        ),
        assets=_PI05_ROBOMIMIC_THREADING_D06_HARD_JOINT_1000_ALL_DATA_ASSETS,
        num_train_steps=30_000,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d06_hard_joint_1000_partial_only_30k_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d06_hard_joint_1000_256",
        episode_indices_path=(
            "examples/robomimic/threading_d06_hard_joint_1000/lerobot_filtering_keys/"
            "threading_d06_hard_joint_1000_256_partial_only_episode_indices.json"
        ),
        assets=_PI05_ROBOMIMIC_THREADING_D06_HARD_JOINT_1000_ALL_DATA_ASSETS,
        num_train_steps=30_000,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d06_hard_joint_1000_absolute_30k_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d06_hard_joint_1000_256",
        task_config=robomimic_policy.THREADING_JOINT_ABSOLUTE,
        assets=_PI05_ROBOMIMIC_THREADING_D06_HARD_JOINT_1000_ABSOLUTE_ALL_DATA_ASSETS,
        num_train_steps=30_000,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d06_hard_joint_1000_absolute_full_only_30k_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d06_hard_joint_1000_256",
        task_config=robomimic_policy.THREADING_JOINT_ABSOLUTE,
        episode_indices_path=(
            "examples/robomimic/threading_d06_hard_joint_1000/lerobot_filtering_keys/"
            "threading_d06_hard_joint_1000_256_full_only_episode_indices.json"
        ),
        assets=_PI05_ROBOMIMIC_THREADING_D06_HARD_JOINT_1000_ABSOLUTE_ALL_DATA_ASSETS,
        num_train_steps=30_000,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d06_hard_joint_1000_absolute_partial_only_30k_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d06_hard_joint_1000_256",
        task_config=robomimic_policy.THREADING_JOINT_ABSOLUTE,
        episode_indices_path=(
            "examples/robomimic/threading_d06_hard_joint_1000/lerobot_filtering_keys/"
            "threading_d06_hard_joint_1000_256_partial_only_episode_indices.json"
        ),
        assets=_PI05_ROBOMIMIC_THREADING_D06_HARD_JOINT_1000_ABSOLUTE_ALL_DATA_ASSETS,
        num_train_steps=30_000,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d06_harder_joint_600_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d06_harder_joint_600_256",
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d06_harder_joint_600_full_only_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d06_harder_joint_600_256",
        episode_indices_path=(
            "examples/robomimic/threading_d06_harder_joint_600/lerobot_filtering_keys/"
            "threading_d06_harder_joint_600_256_full_only_episode_indices.json"
        ),
        assets=_PI05_ROBOMIMIC_THREADING_D06_HARDER_JOINT_600_ALL_DATA_ASSETS,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d06_harder_joint_600_partial_only_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d06_harder_joint_600_256",
        episode_indices_path=(
            "examples/robomimic/threading_d06_harder_joint_600/lerobot_filtering_keys/"
            "threading_d06_harder_joint_600_256_partial_only_episode_indices.json"
        ),
        assets=_PI05_ROBOMIMIC_THREADING_D06_HARDER_JOINT_600_ALL_DATA_ASSETS,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d06_hard_wristup_joint_300_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d06_hard_wristup_joint_300_256",
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d06_hard_wristup_joint_300_full_only_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d06_hard_wristup_joint_300_256",
        episode_indices_path=(
            "examples/robomimic/threading_d06_hard_wristup_joint_300/lerobot_filtering_keys/"
            "threading_d06_hard_wristup_joint_300_256_full_only_episode_indices.json"
        ),
        assets=_PI05_ROBOMIMIC_THREADING_D06_HARD_WRISTUP_JOINT_300_ALL_DATA_ASSETS,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d06_hard_wristup_joint_300_partial_only_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d06_hard_wristup_joint_300_256",
        episode_indices_path=(
            "examples/robomimic/threading_d06_hard_wristup_joint_300/lerobot_filtering_keys/"
            "threading_d06_hard_wristup_joint_300_256_partial_only_episode_indices.json"
        ),
        assets=_PI05_ROBOMIMIC_THREADING_D06_HARD_WRISTUP_JOINT_300_ALL_DATA_ASSETS,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d06_hard_wristup_joint_200_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d06_hard_wristup_joint_200_256",
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d06_hard_wristup_joint_200_full_only_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d06_hard_wristup_joint_200_256",
        episode_indices_path=(
            "examples/robomimic/threading_d06_hard_wristup_joint_200/lerobot_filtering_keys/"
            "threading_d06_hard_wristup_joint_200_256_full_only_episode_indices.json"
        ),
        assets=_PI05_ROBOMIMIC_THREADING_D06_HARD_WRISTUP_JOINT_200_ALL_DATA_ASSETS,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d06_hard_wristup_joint_200_partial_only_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d06_hard_wristup_joint_200_256",
        episode_indices_path=(
            "examples/robomimic/threading_d06_hard_wristup_joint_200/lerobot_filtering_keys/"
            "threading_d06_hard_wristup_joint_200_256_partial_only_episode_indices.json"
        ),
        assets=_PI05_ROBOMIMIC_THREADING_D06_HARD_WRISTUP_JOINT_200_ALL_DATA_ASSETS,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d06_hard_wristup_joint_400_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d06_hard_wristup_joint_400_256",
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d06_hard_wristup_joint_400_full_only_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d06_hard_wristup_joint_400_256",
        episode_indices_path=(
            "examples/robomimic/threading_d06_hard_wristup_joint_400/lerobot_filtering_keys/"
            "threading_d06_hard_wristup_joint_400_256_full_only_episode_indices.json"
        ),
        assets=_PI05_ROBOMIMIC_THREADING_D06_HARD_WRISTUP_JOINT_400_ALL_DATA_ASSETS,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d06_hard_wristup_joint_400_partial_only_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d06_hard_wristup_joint_400_256",
        episode_indices_path=(
            "examples/robomimic/threading_d06_hard_wristup_joint_400/lerobot_filtering_keys/"
            "threading_d06_hard_wristup_joint_400_256_partial_only_episode_indices.json"
        ),
        assets=_PI05_ROBOMIMIC_THREADING_D06_HARD_WRISTUP_JOINT_400_ALL_DATA_ASSETS,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d06_hard_wristup_joint_600_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d06_hard_wristup_joint_600_256",
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d06_hard_wristup_joint_600_full_only_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d06_hard_wristup_joint_600_256",
        episode_indices_path=(
            "examples/robomimic/threading_d06_hard_wristup_joint_600/lerobot_filtering_keys/"
            "threading_d06_hard_wristup_joint_600_256_full_only_episode_indices.json"
        ),
        assets=_PI05_ROBOMIMIC_THREADING_D06_HARD_WRISTUP_JOINT_600_ALL_DATA_ASSETS,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d06_hard_wristup_joint_600_partial_only_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d06_hard_wristup_joint_600_256",
        episode_indices_path=(
            "examples/robomimic/threading_d06_hard_wristup_joint_600/lerobot_filtering_keys/"
            "threading_d06_hard_wristup_joint_600_256_partial_only_episode_indices.json"
        ),
        assets=_PI05_ROBOMIMIC_THREADING_D06_HARD_WRISTUP_JOINT_600_ALL_DATA_ASSETS,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d09_harder_wristup_gripperfriction1p5_joint_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d09_harder_wristup_gripperfriction1p5_joint_256",
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d09_harder_wristup_gripperfriction1p5_joint_full_only_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d09_harder_wristup_gripperfriction1p5_joint_256",
        episode_indices_path=(
            "examples/robomimic/threading_d09_harder_wristup_gripperfriction1p5_joint/lerobot_filtering_keys/"
            "threading_d09_harder_wristup_gripperfriction1p5_joint_256_full_only_episode_indices.json"
        ),
        assets=_PI05_ROBOMIMIC_THREADING_D09_HARDER_WRISTUP_GRIPPERFRICTION1P5_JOINT_ALL_DATA_ASSETS,
    ),
    _make_pi05_robomimic_threading_joint_config(
        name="pi05_robomimic_threading_d09_harder_wristup_gripperfriction1p5_joint_partial_only_low_mem_finetune",
        low_mem=True,
        repo_id="local/robomimic_threading_d09_harder_wristup_gripperfriction1p5_joint_256",
        episode_indices_path=(
            "examples/robomimic/threading_d09_harder_wristup_gripperfriction1p5_joint/lerobot_filtering_keys/"
            "threading_d09_harder_wristup_gripperfriction1p5_joint_256_partial_only_episode_indices.json"
        ),
        assets=_PI05_ROBOMIMIC_THREADING_D09_HARDER_WRISTUP_GRIPPERFRICTION1P5_JOINT_ALL_DATA_ASSETS,
    ),
    *(
        _make_pi05_robomimic_threading_joint_config(
            name=(
                "pi05_robomimic_threading_d09_harder_wristup_gripperfriction1p5_joint_"
                f"{method}pct{percentage}_low_mem_finetune"
            ),
            low_mem=True,
            repo_id="local/robomimic_threading_d09_harder_wristup_gripperfriction1p5_joint_256",
            episode_indices_path=(
                "examples/robomimic/threading_d09_harder_wristup_gripperfriction1p5_joint/"
                "lerobot_filtering_keys/"
                f"threading_d09_harder_wristup_gripperfriction1p5_joint_256_{method}pct{percentage}_"
                "episode_indices.json"
            ),
            assets=_PI05_ROBOMIMIC_THREADING_D09_HARDER_WRISTUP_GRIPPERFRICTION1P5_JOINT_ALL_DATA_ASSETS,
        )
        for method in ("random", "observability", "deminf", "score16", "score17", "score16_std0p03", "score17_std0p03")
        for percentage in (90, 80, 70, 60, 50, 40, 30)
    ),
    #
    # Fine-tuning Aloha configs.
    #
    # This is a test config that is used to illustate how train on a custom LeRobot dataset.
    # For instructions on how to convert and train on your own Aloha dataset see examples/aloha_real/README.md
    TrainConfig(
        name="pi0_aloha_pen_uncap",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            repo_id="physical-intelligence/aloha_pen_uncap_diverse",
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi0_base/assets",
                asset_id="trossen",
            ),
            default_prompt="uncap the pen",
            repack_transforms=_transforms.Group(
                inputs=[
                    _transforms.RepackTransform(
                        {
                            "images": {
                                "cam_high": "observation.images.cam_high",
                                "cam_left_wrist": "observation.images.cam_left_wrist",
                                "cam_right_wrist": "observation.images.cam_right_wrist",
                            },
                            "state": "observation.state",
                            "actions": "action",
                        }
                    )
                ]
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=20_000,
    ),
    TrainConfig(
        name="pi05_aloha_pen_uncap",
        model=pi0_config.Pi0Config(pi05=True),
        data=LeRobotAlohaDataConfig(
            repo_id="physical-intelligence/aloha_pen_uncap_diverse",
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_base/assets",
                asset_id="trossen",
            ),
            default_prompt="uncap the pen",
            repack_transforms=_transforms.Group(
                inputs=[
                    _transforms.RepackTransform(
                        {
                            "images": {
                                "cam_high": "observation.images.cam_high",
                                "cam_left_wrist": "observation.images.cam_left_wrist",
                                "cam_right_wrist": "observation.images.cam_right_wrist",
                            },
                            "state": "observation.state",
                            "actions": "action",
                        }
                    )
                ]
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        num_train_steps=20_000,
        batch_size=64,
    ),
    #
    # Fine-tuning DROID configs.
    #
    TrainConfig(
        # This config is for fine-tuning pi0-FAST-base on the *full* DROID dataset.
        # We use RLDS data loading to make training on this large dataset tractable.
        # For fine-tuning on your own DROID dataset, see below.
        name="pi0_fast_full_droid_finetune",
        model=pi0_fast.Pi0FASTConfig(
            action_dim=8,
            action_horizon=16,
            max_token_len=180,
        ),
        data=RLDSDroidDataConfig(
            repo_id="droid",
            # Set this to the path to your DROID RLDS dataset (the parent directory of the `droid` directory).
            rlds_data_dir="<path_to_droid_rlds_dataset>",
            action_space=droid_rlds_dataset.DroidActionSpace.JOINT_POSITION,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_fast_base/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=1_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        num_train_steps=100_000,  # 100k steps should be sufficient, takes ~2 days on 8x H100s
        batch_size=256,
        log_interval=100,
        save_interval=5000,
        keep_period=20_000,
        num_workers=0,  # Important: RLDS DataLoader requires num_workers=0, handles multi-processing internally
    ),
    TrainConfig(
        # This config is for fine-tuning pi05 on the *full* DROID dataset.
        # We use RLDS data loading to make training on this large dataset tractable.
        # For fine-tuning on your own DROID dataset, see below.
        name="pi05_full_droid_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_dim=32,
            action_horizon=16,
        ),
        data=RLDSDroidDataConfig(
            repo_id="droid",
            # Set this to the path to your DROID RLDS dataset (the parent directory of the `droid` directory).
            rlds_data_dir="/mnt/pi-data/kevin",
            action_space=droid_rlds_dataset.DroidActionSpace.JOINT_POSITION,
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_base/assets/",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=1_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        num_train_steps=100_000,
        batch_size=256,
        log_interval=100,
        save_interval=5000,
        keep_period=10_000,
        num_workers=0,  # Important: RLDS DataLoader requires num_workers=0, handles multi-processing internally
    ),
    TrainConfig(
        # This config is for fine-tuning pi05-DROID on a custom (smaller) DROID dataset.
        # Here, we use LeRobot data format (like for all other fine-tuning examples)
        # To convert your custom DROID dataset (<10s of hours) to LeRobot format, see examples/droid/convert_droid_data_to_lerobot.py
        name="pi05_droid_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_dim=32,  # pi05 is trained with 32-dim actions
            action_horizon=16,
        ),
        data=LeRobotDROIDDataConfig(
            # Replace with your custom DROID LeRobot dataset repo id.
            repo_id="your_hf_username/my_droid_dataset",
            base_config=DataConfig(prompt_from_task=True),
            assets=AssetsConfig(
                # Important: reuse the original DROID norm stats during fine-tuning!
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=20_000,
        batch_size=32,
    ),
    _make_pi05_base_droid_jointpos_low_mem_config(
        name="pi05_base_droid_pen_in_blue_cup_jointpos_low_mem_finetune",
        repo_id="skybhh19/droid_pen_in_blue_cup_jointpos",
    ),
    _make_pi05_base_droid_jointpos_low_mem_config(
        name="pi05_base_droid_pen_in_blue_cup_jointpos_franka_stats_low_mem_finetune",
        repo_id="skybhh19/droid_pen_in_blue_cup_jointpos",
        assets=_PI05_BASE_FRANKA_ASSETS,
    ),
    _make_pi05_base_droid_jointpos_low_mem_config(
        name="pi05_base_droid_pen_in_blue_cup_07272026_jointpos_low_mem_finetune",
        repo_id="skybhh19/droid_pen_in_blue_cup_07272026_jointpos",
    ),
    _make_pi05_base_droid_jointpos_low_mem_config(
        name="pi05_base_droid_pen_in_blue_cup_07272026_jointpos_franka_stats_low_mem_finetune",
        repo_id="skybhh19/droid_pen_in_blue_cup_07272026_jointpos",
        assets=_PI05_BASE_FRANKA_ASSETS,
    ),
    *(
        _make_pi05_base_droid_pen_in_blue_cup_07272026_jointpos_filter_low_mem_config(suffix, filter_filename)
        for suffix, filter_filename in _PEN_IN_BLUE_CUP_07272026_EPISODE_FILTER_CONFIGS
    ),
    *(
        _make_pi05_base_droid_pen_in_blue_cup_07272026_jointpos_filter_low_mem_config(
            suffix,
            filter_filename,
            assets=_PI05_BASE_FRANKA_ASSETS,
            name_tag="jointpos_franka_stats",
        )
        for suffix, filter_filename in _PEN_IN_BLUE_CUP_07272026_EPISODE_FILTER_CONFIGS
    ),
    _make_pi05_base_droid_jointpos_low_mem_config(
        name="pi05_base_droid_wrench_on_hook_07222026_jointpos_low_mem_finetune",
        repo_id="skybhh19/droid_wrench_on_hook_07222026_jointpos",
    ),
    _make_pi05_base_droid_jointpos_low_mem_config(
        name="pi05_base_droid_wrench_on_hook_07222026_jointpos_franka_stats_low_mem_finetune",
        repo_id="skybhh19/droid_wrench_on_hook_07222026_jointpos",
        assets=_PI05_BASE_FRANKA_ASSETS,
    ),
    _make_pi05_base_droid_jointpos_low_mem_config(
        name="pi05_base_droid_wrench_on_hook_07292026_jointpos_low_mem_finetune",
        repo_id="skybhh19/droid_wrench_on_hook_07292026_jointpos",
    ),
    _make_pi05_base_droid_jointpos_low_mem_config(
        name="pi05_base_droid_wrench_on_hook_07292026_jointpos_franka_stats_low_mem_finetune",
        repo_id="skybhh19/droid_wrench_on_hook_07292026_jointpos",
        assets=_PI05_BASE_FRANKA_ASSETS,
    ),
    _make_pi05_base_droid_jointpos_low_mem_config(
        name="pi05_base_droid_wrench_on_hook_08012026_jointpos_low_mem_finetune",
        repo_id="skybhh19/droid_wrench_on_hook_08012026_jointpos",
    ),
    _make_pi05_base_droid_jointpos_low_mem_config(
        name="pi05_base_droid_wrench_on_hook_08012026_jointpos_franka_stats_low_mem_finetune",
        repo_id="skybhh19/droid_wrench_on_hook_08012026_jointpos",
        assets=_PI05_BASE_FRANKA_ASSETS,
    ),
    _make_pi05_base_droid_jointpos_low_mem_config(
        name="pi05_base_droid_wrench_on_hook_08242026_jointpos_low_mem_finetune",
        repo_id="skybhh19/droid_wrench_on_hook_08242026_jointpos",
    ),
    _make_pi05_base_droid_jointpos_low_mem_config(
        name="pi05_base_droid_wrench_on_hook_08242026_jointpos_franka_stats_low_mem_finetune",
        repo_id="skybhh19/droid_wrench_on_hook_08242026_jointpos",
        assets=_PI05_BASE_FRANKA_ASSETS,
    ),
    _make_pi05_base_droid_jointpos_low_mem_config(
        name="pi05_base_droid_wrench_on_hook_08252026_jointpos_low_mem_finetune",
        repo_id="skybhh19/droid_wrench_on_hook_08252026_jointpos",
    ),
    _make_pi05_base_droid_jointpos_low_mem_config(
        name="pi05_base_droid_wrench_on_hook_08252026_jointpos_franka_stats_low_mem_finetune",
        repo_id="skybhh19/droid_wrench_on_hook_08252026_jointpos",
        assets=_PI05_BASE_FRANKA_ASSETS,
    ),
    _make_pi05_base_droid_jointpos_low_mem_config(
        name="pi05_base_droid_wrench_on_hook_09072026_jointpos_franka_stats_low_mem_finetune",
        repo_id="skybhh19/droid_wrench_on_hook_09072026_jointpos",
        assets=_PI05_BASE_FRANKA_ASSETS,
    ),
    _make_pi05_base_droid_jointpos_low_mem_config(
        name="pi05_base_droid_wrench_on_hook_09082026_round2_jointpos_franka_stats_low_mem_finetune",
        repo_id="skybhh19/droid_wrench_on_hook_09082026_round2_jointpos",
        assets=_PI05_BASE_FRANKA_ASSETS,
    ),
    *(
        _make_pi05_base_droid_wrench_on_hook_09082026_round2_jointpos_filter_low_mem_config(suffix, filter_filename)
        for suffix, filter_filename in _WRENCH_ON_HOOK_09082026_ROUND2_JOINTPOS_EPISODE_FILTER_CONFIGS
    ),
    _make_pi05_base_droid_jointpos_low_mem_config(
        name="pi05_base_droid_wrench_on_hook_09112026_jointpos_franka_stats_low_mem_finetune",
        repo_id="skybhh19/droid_wrench_on_hook_09112026_jointpos",
        assets=_PI05_BASE_FRANKA_ASSETS,
    ),
    *(
        _make_pi05_base_droid_wrench_on_hook_09112026_jointpos_filter_low_mem_config(suffix, filter_filename)
        for suffix, filter_filename in _WRENCH_ON_HOOK_09112026_JOINTPOS_EPISODE_FILTER_CONFIGS
    ),
    _make_pi05_base_droid_jointpos_low_mem_config(
        name="pi05_base_droid_spatula_on_hook_09112026_jointpos_franka_stats_low_mem_finetune",
        repo_id="skybhh19/droid_spatula_on_hook_09112026_jointpos",
        assets=_PI05_BASE_FRANKA_ASSETS,
    ),
    *(
        _make_pi05_base_droid_spatula_on_hook_09112026_jointpos_filter_low_mem_config(suffix, filter_filename)
        for suffix, filter_filename in _SPATULA_ON_HOOK_09112026_JOINTPOS_EPISODE_FILTER_CONFIGS
    ),
    *(
        _make_pi05_base_droid_wrench_on_hook_09072026_jointpos_filter_low_mem_config(suffix, filter_filename)
        for suffix, filter_filename in _WRENCH_ON_HOOK_09072026_JOINTPOS_EPISODE_FILTER_CONFIGS
    ),
    _make_pi05_base_droid_jointpos_low_mem_config(
        name="pi05_base_droid_tool_in_holder_08012026_jointpos_franka_stats_low_mem_finetune",
        repo_id="skybhh19/droid_tool_in_holder_08012026_jointpos",
        assets=_PI05_BASE_FRANKA_ASSETS,
    ),
    _make_pi05_base_droid_jointpos_low_mem_config(
        name="pi05_base_droid_tool_in_holder_08272026_jointpos_franka_stats_low_mem_finetune",
        repo_id="skybhh19/droid_tool_in_holder_08272026_jointpos",
        assets=_PI05_BASE_FRANKA_ASSETS,
    ),
    *(
        _make_pi05_base_droid_wrench_on_hook_07292026_jointpos_filter_low_mem_config(suffix, filter_filename)
        for suffix, filter_filename in _WRENCH_ON_HOOK_07292026_EPISODE_FILTER_CONFIGS
    ),
    *(
        _make_pi05_base_droid_wrench_on_hook_07292026_jointpos_filter_low_mem_config(
            suffix,
            filter_filename,
            assets=_PI05_BASE_FRANKA_ASSETS,
            name_tag="jointpos_franka_stats",
        )
        for suffix, filter_filename in _WRENCH_ON_HOOK_07292026_EPISODE_FILTER_CONFIGS
    ),
    *(
        _make_pi05_base_droid_wrench_on_hook_08012026_jointpos_filter_low_mem_config(suffix, filter_filename)
        for suffix, filter_filename in _WRENCH_ON_HOOK_08012026_JOINTPOS_EPISODE_FILTER_CONFIGS
    ),
    *(
        _make_pi05_base_droid_wrench_on_hook_08012026_jointpos_filter_low_mem_config(
            suffix,
            filter_filename,
            assets=_PI05_BASE_FRANKA_ASSETS,
            name_tag="jointpos_franka_stats",
        )
        for suffix, filter_filename in _WRENCH_ON_HOOK_08012026_JOINTPOS_EPISODE_FILTER_CONFIGS
    ),
    *(
        _make_pi05_base_droid_wrench_on_hook_08242026_jointpos_filter_low_mem_config(suffix, filter_filename)
        for suffix, filter_filename in _WRENCH_ON_HOOK_08242026_JOINTPOS_EPISODE_FILTER_CONFIGS
    ),
    *(
        _make_pi05_base_droid_wrench_on_hook_08242026_jointpos_filter_low_mem_config(
            suffix,
            filter_filename,
            assets=_PI05_BASE_FRANKA_ASSETS,
            name_tag="jointpos_franka_stats",
        )
        for suffix, filter_filename in _WRENCH_ON_HOOK_08242026_JOINTPOS_EPISODE_FILTER_CONFIGS
    ),
    *(
        _make_pi05_base_droid_wrench_on_hook_08252026_jointpos_filter_low_mem_config(suffix, filter_filename)
        for suffix, filter_filename in _WRENCH_ON_HOOK_08252026_JOINTPOS_EPISODE_FILTER_CONFIGS
    ),
    *(
        _make_pi05_base_droid_wrench_on_hook_08252026_jointpos_filter_low_mem_config(
            suffix,
            filter_filename,
            assets=_PI05_BASE_FRANKA_ASSETS,
            name_tag="jointpos_franka_stats",
        )
        for suffix, filter_filename in _WRENCH_ON_HOOK_08252026_JOINTPOS_EPISODE_FILTER_CONFIGS
    ),
    *(
        _make_pi05_base_droid_tool_in_holder_08272026_jointpos_filter_low_mem_config(
            suffix,
            filter_filename,
            assets=_PI05_BASE_FRANKA_ASSETS,
            name_tag="jointpos_franka_stats",
        )
        for suffix, filter_filename in _TOOL_IN_HOLDER_08272026_JOINTPOS_EPISODE_FILTER_CONFIGS
    ),
    TrainConfig(
        name="pi05_droid_pen_cup_finetune_0605",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_dim=32,
            action_horizon=16,
        ),
        data=RLDSDroidDataConfig(
            repo_id="droid_pen_cup_fixed_prompt",
            rlds_data_dir="/iliad2/group/datasets",
            action_space=droid_rlds_dataset.DroidActionSpace.JOINT_VELOCITY,
            shuffle_buffer_size=50_000,
            datasets=(
                droid_rlds_dataset.RLDSDataset(
                    name="droid_pen_cup_fixed_prompt",
                    version="1.0.0",
                    weight=1.0,
                    builder_dir="/iliad2/group/datasets/droid_pen_cup_fixed_prompt/1.0.0",
                    filter_dict_path="examples/droid/droid_pen_cup_keep_ranges_1_0_1.json",
                ),
            ),
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=20_000,
        batch_size=64,
        save_interval=2_000,
        keep_period=4_000,
        num_workers=0,  # Important: RLDS DataLoader requires num_workers=0, handles multi-processing internally
    ),
    TrainConfig(
        name="pi05_droid_pen_cup_finetune_0605_inference",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_dim=32,
            action_horizon=10,
        ),
        data=RLDSDroidDataConfig(
            repo_id="droid_pen_cup_fixed_prompt",
            rlds_data_dir="/iliad2/group/datasets",
            action_space=droid_rlds_dataset.DroidActionSpace.JOINT_VELOCITY,
            shuffle_buffer_size=50_000,
            datasets=(
                droid_rlds_dataset.RLDSDataset(
                    name="droid_pen_cup_fixed_prompt",
                    version="1.0.0",
                    weight=1.0,
                    builder_dir="/iliad2/group/datasets/droid_pen_cup_fixed_prompt/1.0.0",
                    filter_dict_path="examples/droid/droid_pen_cup_keep_ranges_1_0_1.json",
                ),
            ),
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=20_000,
        batch_size=64,
        save_interval=2_000,
        keep_period=4_000,
        num_workers=0,  # Important: RLDS DataLoader requires num_workers=0, handles multi-processing internally
    ),
    TrainConfig(
        # LoRA fine-tune the released pi05-DROID checkpoint on the 1,108-episode pen-cup RLDS subset.
        name="pi05_droid_pen_cup_low_mem_finetune_0605",
        model=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,  # pi05-DROID uses 32-dim padded actions; RLDSDroidDataConfig supplies the first 8.
            action_horizon=16,
        ),
        data=RLDSDroidDataConfig(
            repo_id="droid_pen_cup_fixed_prompt",
            rlds_data_dir="/iliad2/group/datasets",
            action_space=droid_rlds_dataset.DroidActionSpace.JOINT_VELOCITY,
            shuffle_buffer_size=50_000,
            datasets=(
                droid_rlds_dataset.RLDSDataset(
                    name="droid_pen_cup_fixed_prompt",
                    version="1.0.0",
                    weight=1.0,
                    builder_dir="/iliad2/group/datasets/droid_pen_cup_fixed_prompt/1.0.0",
                    filter_dict_path="examples/droid/droid_pen_cup_keep_ranges_1_0_1.json",
                ),
            ),
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=20_000,
        batch_size=64,
        freeze_filter=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,
            action_horizon=16,
        ).get_freeze_filter(),
        ema_decay=None,
        save_interval=2_000,
        keep_period=4_000,
        num_workers=0,
    ),
    TrainConfig(
        # LoRA fine-tune the released pi05-DROID checkpoint on the 1,108-episode pen-cup RLDS subset.
        name="pi05_droid_pen_cup_low_mem_finetune_0605_inference",
        model=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,  # pi05-DROID uses 32-dim padded actions; RLDSDroidDataConfig supplies the first 8.
            action_horizon=10,
        ),
        data=RLDSDroidDataConfig(
            repo_id="droid_pen_cup_fixed_prompt",
            rlds_data_dir="/iliad2/group/datasets",
            action_space=droid_rlds_dataset.DroidActionSpace.JOINT_VELOCITY,
            shuffle_buffer_size=50_000,
            datasets=(
                droid_rlds_dataset.RLDSDataset(
                    name="droid_pen_cup_fixed_prompt",
                    version="1.0.0",
                    weight=1.0,
                    builder_dir="/iliad2/group/datasets/droid_pen_cup_fixed_prompt/1.0.0",
                    filter_dict_path="examples/droid/droid_pen_cup_keep_ranges_1_0_1.json",
                ),
            ),
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=20_000,
        batch_size=64,
        freeze_filter=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,
            action_horizon=16,
        ).get_freeze_filter(),
        ema_decay=None,
        save_interval=2_000,
        keep_period=4_000,
        num_workers=0,
    ),
    TrainConfig(
        # Fine-tune pi05-DROID on the pen-in-blue-cup LeRobot dataset.
        name="pi05_droid_pen_in_blue_cup_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_dim=32,  # pi05-DROID uses 32-dim padded actions; LeRobotDROIDDataConfig supplies the first 8.
            action_horizon=16,
        ),
        data=LeRobotDROIDDataConfig(
            repo_id="skybhh19/droid_pen_in_blue_cup",
            base_config=DataConfig(prompt_from_task=True),
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=20_000,
        batch_size=32,
    ),
    TrainConfig(
        # Low-memory LoRA fine-tune pi05-DROID on the pen-in-blue-cup LeRobot dataset.
        name="pi05_droid_pen_in_blue_cup_low_mem_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,  # pi05-DROID uses 32-dim padded actions; LeRobotDROIDDataConfig supplies the first 8.
            action_horizon=16,
        ),
        data=LeRobotDROIDDataConfig(
            repo_id="skybhh19/droid_pen_in_blue_cup",
            base_config=DataConfig(prompt_from_task=True),
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=20_000,
        batch_size=32,
        freeze_filter=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,
            action_horizon=16,
        ).get_freeze_filter(),
        ema_decay=None,
        save_interval=4_000,
        keep_period=4_000,
    ),
    TrainConfig(
        # Low-memory LoRA fine-tune pi05-DROID on the July 27 pen-in-blue-cup LeRobot dataset.
        name="pi05_droid_pen_in_blue_cup_07272026_low_mem_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,  # pi05-DROID uses 32-dim padded actions; LeRobotDROIDDataConfig supplies the first 8.
            action_horizon=16,
        ),
        data=LeRobotDROIDDataConfig(
            repo_id="skybhh19/droid_pen_in_blue_cup_07272026",
            base_config=DataConfig(prompt_from_task=True),
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=20_000,
        batch_size=32,
        freeze_filter=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,
            action_horizon=16,
        ).get_freeze_filter(),
        ema_decay=None,
        save_interval=4_000,
        keep_period=4_000,
    ),
    TrainConfig(
        # Low-memory LoRA fine-tune pi05-DROID on the pen-in-white-cup LeRobot dataset.
        name="pi05_droid_pen_in_white_cup_low_mem_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,  # pi05-DROID uses 32-dim padded actions; LeRobotDROIDDataConfig supplies the first 8.
            action_horizon=16,
        ),
        data=LeRobotDROIDDataConfig(
            repo_id="skybhh19/droid_pen_in_white_cup",
            base_config=DataConfig(prompt_from_task=True),
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=20_000,
        batch_size=32,
        freeze_filter=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,
            action_horizon=16,
        ).get_freeze_filter(),
        ema_decay=None,
        save_interval=4_000,
        keep_period=4_000,
    ),
    TrainConfig(
        # Low-memory LoRA fine-tune pi05-DROID on the wrench-on-hook LeRobot dataset.
        name="pi05_droid_wrench_on_hook_low_mem_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,  # pi05-DROID uses 32-dim padded actions; LeRobotDROIDDataConfig supplies the first 8.
            action_horizon=16,
        ),
        data=LeRobotDROIDDataConfig(
            repo_id="skybhh19/droid_wrench_on_hook",
            base_config=DataConfig(prompt_from_task=True),
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=20_000,
        batch_size=32,
        freeze_filter=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,
            action_horizon=16,
        ).get_freeze_filter(),
        ema_decay=None,
        save_interval=4_000,
        keep_period=4_000,
    ),
    TrainConfig(
        # Low-memory LoRA fine-tune pi05-DROID on the June 15 wrench-on-hook LeRobot dataset.
        name="pi05_droid_wrench_on_hook_06152026_low_mem_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,  # pi05-DROID uses 32-dim padded actions; LeRobotDROIDDataConfig supplies the first 8.
            action_horizon=16,
        ),
        data=LeRobotDROIDDataConfig(
            repo_id="skybhh19/droid_wrench_on_hook_06152026",
            base_config=DataConfig(prompt_from_task=True),
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=20_000,
        batch_size=32,
        freeze_filter=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,
            action_horizon=16,
        ).get_freeze_filter(),
        ema_decay=None,
        save_interval=4_000,
        keep_period=4_000,
    ),
    TrainConfig(
        # Low-memory LoRA fine-tune pi05-DROID on the June 20 wrench-on-hook LeRobot dataset.
        name="pi05_droid_wrench_on_hook_06202026_low_mem_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,  # pi05-DROID uses 32-dim padded actions; LeRobotDROIDDataConfig supplies the first 8.
            action_horizon=16,
        ),
        data=LeRobotDROIDDataConfig(
            repo_id="skybhh19/droid_wrench_on_hook_06202026",
            base_config=DataConfig(prompt_from_task=True),
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=20_000,
        batch_size=32,
        freeze_filter=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,
            action_horizon=16,
        ).get_freeze_filter(),
        ema_decay=None,
        save_interval=4_000,
        keep_period=4_000,
    ),
    TrainConfig(
        # Low-memory LoRA fine-tune pi05-DROID on the June 22 wrench-on-hook LeRobot dataset.
        name="pi05_droid_wrench_on_hook_06222026_low_mem_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,  # pi05-DROID uses 32-dim padded actions; LeRobotDROIDDataConfig supplies the first 8.
            action_horizon=16,
        ),
        data=LeRobotDROIDDataConfig(
            repo_id="skybhh19/droid_wrench_on_hook_06222026",
            base_config=DataConfig(prompt_from_task=True),
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=20_000,
        batch_size=32,
        freeze_filter=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,
            action_horizon=16,
        ).get_freeze_filter(),
        ema_decay=None,
        save_interval=4_000,
        keep_period=4_000,
    ),
    TrainConfig(
        # 30k-step low-memory LoRA fine-tune pi05-DROID on the June 22 wrench-on-hook LeRobot dataset.
        name="pi05_droid_wrench_on_hook_06222026_30k_low_mem_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,  # pi05-DROID uses 32-dim padded actions; LeRobotDROIDDataConfig supplies the first 8.
            action_horizon=16,
        ),
        data=LeRobotDROIDDataConfig(
            repo_id="skybhh19/droid_wrench_on_hook_06222026",
            base_config=DataConfig(prompt_from_task=True),
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=30_000,
        batch_size=32,
        freeze_filter=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,
            action_horizon=16,
        ).get_freeze_filter(),
        ema_decay=None,
        save_interval=5_000,
        keep_period=5_000,
    ),
    TrainConfig(
        # Low-memory LoRA fine-tune pi05-DROID on the June 28 wrench-on-hook LeRobot dataset.
        name="pi05_droid_wrench_on_hook_06282026_low_mem_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,  # pi05-DROID uses 32-dim padded actions; LeRobotDROIDDataConfig supplies the first 8.
            action_horizon=16,
        ),
        data=LeRobotDROIDDataConfig(
            repo_id="skybhh19/droid_wrench_on_hook_06282026",
            base_config=DataConfig(prompt_from_task=True),
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=20_000,
        batch_size=32,
        freeze_filter=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,
            action_horizon=16,
        ).get_freeze_filter(),
        ema_decay=None,
        save_interval=4_000,
        keep_period=4_000,
    ),
    TrainConfig(
        # Low-memory LoRA fine-tune pi05-DROID on the June 29 wrench-on-hook LeRobot dataset.
        name="pi05_droid_wrench_on_hook_06292026_low_mem_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,  # pi05-DROID uses 32-dim padded actions; LeRobotDROIDDataConfig supplies the first 8.
            action_horizon=16,
        ),
        data=LeRobotDROIDDataConfig(
            repo_id="skybhh19/droid_wrench_on_hook_06292026",
            base_config=DataConfig(prompt_from_task=True),
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=20_000,
        batch_size=32,
        freeze_filter=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,
            action_horizon=16,
        ).get_freeze_filter(),
        ema_decay=None,
        save_interval=4_000,
        keep_period=4_000,
    ),
    TrainConfig(
        # Low-memory LoRA fine-tune pi05-DROID on the July 22 wrench-on-hook LeRobot dataset.
        name="pi05_droid_wrench_on_hook_07222026_low_mem_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,  # pi05-DROID uses 32-dim padded actions; LeRobotDROIDDataConfig supplies the first 8.
            action_horizon=16,
        ),
        data=LeRobotDROIDDataConfig(
            repo_id="skybhh19/droid_wrench_on_hook_07222026",
            base_config=DataConfig(prompt_from_task=True),
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=20_000,
        batch_size=32,
        freeze_filter=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,
            action_horizon=16,
        ).get_freeze_filter(),
        ema_decay=None,
        save_interval=4_000,
        keep_period=4_000,
    ),
    TrainConfig(
        # Low-memory LoRA fine-tune pi05-DROID on the July 24 combined wrench-on-hook LeRobot dataset.
        name="pi05_droid_wrench_on_hook_07242026_combined_low_mem_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,  # pi05-DROID uses 32-dim padded actions; LeRobotDROIDDataConfig supplies the first 8.
            action_horizon=16,
        ),
        data=LeRobotDROIDDataConfig(
            repo_id="skybhh19/droid_wrench_on_hook_07242026_combined",
            base_config=DataConfig(prompt_from_task=True),
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=20_000,
        batch_size=32,
        freeze_filter=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,
            action_horizon=16,
        ).get_freeze_filter(),
        ema_decay=None,
        save_interval=4_000,
        keep_period=4_000,
    ),
    TrainConfig(
        # Low-memory LoRA fine-tune pi05-DROID on the July 29 wrench-on-hook LeRobot dataset.
        name="pi05_droid_wrench_on_hook_07292026_low_mem_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,  # pi05-DROID uses 32-dim padded actions; LeRobotDROIDDataConfig supplies the first 8.
            action_horizon=16,
        ),
        data=LeRobotDROIDDataConfig(
            repo_id="skybhh19/droid_wrench_on_hook_07292026",
            base_config=DataConfig(prompt_from_task=True),
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=20_000,
        batch_size=32,
        freeze_filter=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,
            action_horizon=16,
        ).get_freeze_filter(),
        ema_decay=None,
        save_interval=4_000,
        keep_period=4_000,
    ),
    TrainConfig(
        # Low-memory LoRA fine-tune pi05-DROID on the vertical wrench-on-hook LeRobot dataset.
        name="pi05_droid_wrench_on_hook_vertical_low_mem_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,  # pi05-DROID uses 32-dim padded actions; LeRobotDROIDDataConfig supplies the first 8.
            action_horizon=16,
        ),
        data=LeRobotDROIDDataConfig(
            repo_id="skybhh19/droid_wrench_on_hook_vertical",
            base_config=DataConfig(prompt_from_task=True),
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=20_000,
        batch_size=32,
        freeze_filter=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,
            action_horizon=16,
        ).get_freeze_filter(),
        ema_decay=None,
        save_interval=4_000,
        keep_period=4_000,
    ),
    TrainConfig(
        # Low-memory LoRA fine-tune pi05-DROID on the combined filtered June 17 wrench-to-hook dataset.
        name="pi05_droid_wrench_to_hook_filtered_combined_0617_low_mem_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,  # pi05-DROID uses 32-dim padded actions; LeRobotDROIDDataConfig supplies the first 8.
            action_horizon=16,
        ),
        data=LeRobotDROIDDataConfig(
            repo_id="skybhh19/droid_wrench_to_hook_filtered_combined_0617",
            base_config=DataConfig(prompt_from_task=True),
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=20_000,
        batch_size=32,
        freeze_filter=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,
            action_horizon=16,
        ).get_freeze_filter(),
        ema_decay=None,
        save_interval=4_000,
        keep_period=4_000,
    ),
    *(
        _make_pi05_droid_wrench_on_hook_06152026_filter_low_mem_config(suffix, filter_filename)
        for suffix, filter_filename in _WRENCH_ON_HOOK_06152026_EPISODE_FILTER_CONFIGS
    ),
    *(
        _make_pi05_droid_wrench_on_hook_06202026_filter_low_mem_config(suffix, filter_filename)
        for suffix, filter_filename in _WRENCH_ON_HOOK_06202026_EPISODE_FILTER_CONFIGS
    ),
    *(
        _make_pi05_droid_wrench_on_hook_06222026_filter_low_mem_config(suffix, filter_filename)
        for suffix, filter_filename in _WRENCH_ON_HOOK_06222026_EPISODE_FILTER_CONFIGS
    ),
    *(
        _make_pi05_droid_wrench_on_hook_06222026_filter_low_mem_config(
            f"{suffix}_30k",
            filter_filename,
            num_train_steps=30_000,
            save_interval=5_000,
            keep_period=5_000,
        )
        for suffix, filter_filename in (
            ("randompct60", "wrench_on_hook_06222026_randompct60_episode_indices.json"),
            ("randompct70", "wrench_on_hook_06222026_randompct70_episode_indices.json"),
            ("randompct80", "wrench_on_hook_06222026_randompct80_episode_indices.json"),
        )
    ),
    *(
        _make_pi05_droid_wrench_on_hook_06282026_filter_low_mem_config(suffix, filter_filename)
        for suffix, filter_filename in _WRENCH_ON_HOOK_06282026_EPISODE_FILTER_CONFIGS
    ),
    *(
        _make_pi05_droid_wrench_on_hook_06292026_filter_low_mem_config(suffix, filter_filename)
        for suffix, filter_filename in _WRENCH_ON_HOOK_06292026_EPISODE_FILTER_CONFIGS
    ),
    *(
        _make_pi05_droid_wrench_on_hook_07222026_filter_low_mem_config(suffix, filter_filename)
        for suffix, filter_filename in _WRENCH_ON_HOOK_07222026_EPISODE_FILTER_CONFIGS
    ),
    *(
        _make_pi05_droid_wrench_on_hook_07242026_combined_filter_low_mem_config(suffix, filter_filename)
        for suffix, filter_filename in _WRENCH_ON_HOOK_07242026_COMBINED_EPISODE_FILTER_CONFIGS
    ),
    *(
        _make_pi05_droid_wrench_on_hook_07292026_filter_low_mem_config(suffix, filter_filename)
        for suffix, filter_filename in _WRENCH_ON_HOOK_07292026_EPISODE_FILTER_CONFIGS
    ),
    *(
        _make_pi05_droid_wrench_to_hook_filtered_combined_0617_filter_low_mem_config(suffix, filter_filename)
        for suffix, filter_filename in _WRENCH_TO_HOOK_FILTERED_COMBINED_0617_EPISODE_FILTER_CONFIGS
    ),
    *(
        _make_pi05_droid_wrench_on_hook_filter_low_mem_config(suffix, filter_filename)
        for suffix, filter_filename in _WRENCH_ON_HOOK_EPISODE_FILTER_CONFIGS
    ),
    TrainConfig(
        # evaluate pi05-DROID on the pen-in-blue-cup LeRobot dataset.
        name="pi05_droid_pen_in_blue_cup_eval",
        model=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_dim=32,  # pi05-DROID uses 32-dim padded actions; LeRobotDROIDDataConfig supplies the first 8.
            action_horizon=16,
        ),
        data=LeRobotDROIDDataConfig(
            repo_id="skybhh19/droid_pen_in_blue_cup",
            base_config=DataConfig(prompt_from_task=True),
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
    ),
    *(
        _make_pi05_droid_pen_in_blue_cup_filter_low_mem_config(suffix, filter_filename)
        for suffix, filter_filename in _PEN_IN_BLUE_CUP_EPISODE_FILTER_CONFIGS
    ),
    *(
        _make_pi05_droid_pen_in_blue_cup_filter_low_mem_config(suffix, filter_filename)
        for suffix, filter_filename in _PEN_IN_BLUE_CUP_SCORE_FILTER_CONFIGS
    ),
    *(
        _make_pi05_droid_pen_in_blue_cup_07272026_filter_low_mem_config(suffix, filter_filename)
        for suffix, filter_filename in _PEN_IN_BLUE_CUP_07272026_EPISODE_FILTER_CONFIGS
    ),
    *(
        _make_pi05_droid_pen_in_blue_cup_07272026_filter_low_mem_config(suffix, filter_filename)
        for suffix, filter_filename in _PEN_IN_BLUE_CUP_07272026_SCORE_FILTER_CONFIGS
    ),
    _make_pi05_droid_pen_in_blue_cup_09062026_low_mem_config(),
    *(
        _make_pi05_droid_pen_in_blue_cup_09062026_low_mem_config(suffix, filter_filename)
        for suffix, filter_filename in _PEN_IN_BLUE_CUP_09062026_EPISODE_FILTER_CONFIGS
    ),
    _make_pi05_droid_pen_in_cup_09122026_low_mem_config(),
    *(
        _make_pi05_droid_pen_in_cup_09122026_low_mem_config(suffix, filter_filename)
        for suffix, filter_filename in _PEN_IN_CUP_09122026_EPISODE_FILTER_CONFIGS
    ),
    #
    # ALOHA Sim configs. This config is used to demonstrate how to train on a simple simulated environment.
    #
    TrainConfig(
        name="pi0_aloha_sim",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            repo_id="lerobot/aloha_sim_transfer_cube_human",
            default_prompt="Transfer cube",
            use_delta_joint_actions=False,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=20_000,
    ),
    #
    # Debugging configs.
    #
    TrainConfig(
        name="debug",
        data=FakeDataConfig(),
        batch_size=2,
        model=pi0_config.Pi0Config(paligemma_variant="dummy", action_expert_variant="dummy"),
        save_interval=100,
        overwrite=True,
        exp_name="debug",
        num_train_steps=10,
        wandb_enabled=False,
    ),
    TrainConfig(
        name="debug_restore",
        data=FakeDataConfig(),
        batch_size=2,
        model=pi0_config.Pi0Config(paligemma_variant="dummy", action_expert_variant="dummy"),
        weight_loader=weight_loaders.CheckpointWeightLoader("./checkpoints/debug/debug/9/params"),
        overwrite=True,
        exp_name="debug",
        num_train_steps=10,
        wandb_enabled=False,
    ),
    TrainConfig(
        name="debug_pi05",
        model=pi0_config.Pi0Config(pi05=True, paligemma_variant="dummy", action_expert_variant="dummy"),
        data=FakeDataConfig(),
        batch_size=2,
        num_train_steps=10,
        overwrite=True,
        exp_name="debug_pi05",
        wandb_enabled=False,
    ),
    # RoboArena & PolaRiS configs.
    *roboarena_config.get_roboarena_configs(),
    *polaris_config.get_polaris_configs(),
]

if len({config.name for config in _CONFIGS}) != len(_CONFIGS):
    raise ValueError("Config names must be unique.")
_CONFIGS_DICT = {config.name: config for config in _CONFIGS}


def cli() -> TrainConfig:
    return tyro.extras.overridable_config_cli({k: (k, v) for k, v in _CONFIGS_DICT.items()})


def get_config(config_name: str) -> TrainConfig:
    """Get a config by name."""
    if config_name not in _CONFIGS_DICT:
        closest = difflib.get_close_matches(config_name, _CONFIGS_DICT.keys(), n=1, cutoff=0.0)
        closest_str = f" Did you mean '{closest[0]}'? " if closest else ""
        raise ValueError(f"Config '{config_name}' not found.{closest_str}")

    return _CONFIGS_DICT[config_name]
