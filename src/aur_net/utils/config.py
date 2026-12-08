"""Central configuration utilities for AUR-Net."""

import json
import math
import hashlib

from copy import deepcopy
from pathlib import Path


CLASSES = (
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Pneumonia",
    "Pneumothorax",
    "Pleural Effusion",
)

ORGANS = (
    "Left Lung",
    "Right Lung",
    "Heart",
)

LABEL_STRATEGIES = (
    "u_zero",
    "u_one",
    "u_ignore",
    "u_soft",
    "aur_weighted_soft",
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_CONFIG = (
    PROJECT_ROOT / "configs" / "base.json"
)


class ConfigError(ValueError):
    """Raised when configuration is invalid."""


def _require(condition, message):
    if not condition:
        raise ConfigError(message)


def _reject_constant(value):
    raise ConfigError(
        f"Invalid JSON numeric constant: {value}"
    )


def _unique_object(pairs):
    result = {}

    for key, value in pairs:
        if key in result:
            raise ConfigError(
                f"Duplicate JSON key: {key}"
            )
        result[key] = value

    return result


def read_json(path):
    """Read a JSON object with strict parsing."""

    path = Path(path)

    try:
        with path.open(
            "r", encoding="utf-8"
        ) as file:

            result = json.load(
                file,
                parse_constant=_reject_constant,
                object_pairs_hook=_unique_object
            )

    except (OSError, UnicodeError, json.JSONDecodeError) as exc:

        raise ConfigError(
            f"Cannot read configuration: {path}: {exc}"
        ) from exc

    _require(
        isinstance(result, dict),
        "Configuration root must be an object."
    )

    return result


def deep_merge(base, override, prefix=""):
    """Merge known keys without modifying inputs."""

    _require(
        isinstance(base, dict)
        and isinstance(override, dict),
        "Merge inputs must be dictionaries."
    )

    result = deepcopy(base)

    for key, value in override.items():

        location = (
            f"{prefix}.{key}" if prefix else key
        )

        _require(
            key in result,
            f"Unknown configuration key: {location}"
        )

        if isinstance(result[key], dict):

            _require(
                isinstance(value, dict),
                f"Expected object at {location}"
            )

            result[key] = deep_merge(
                result[key], value, location
            )

        else:

            _require(
                not isinstance(value, dict),
                f"Unexpected object at {location}"
            )

            result[key] = deepcopy(value)

    return result


def _positive_integer(value):
    return type(value) is int and value > 0


def _number(value):
    return (
        type(value) in (int, float)
        and math.isfinite(value)
    )


def resolve_data_path(config, name):
    """Resolve a registered dataset-relative path."""

    try:

        root = Path(
            config["paths"]["dataset_root"]
        ).resolve()

        relative = Path(
            config["paths"]["files"][name]
        )

    except (KeyError, TypeError) as exc:

        raise ConfigError(
            f"Unknown or invalid data path: {name}"
        ) from exc

    _require(
        not relative.is_absolute()
        and not relative.drive
        and not relative.root,
        f"Data path must be relative: {name}"
    )

    resolved = (root / relative).resolve()

    _require(
        resolved.is_relative_to(root),
        f"Path escapes dataset root: {name}"
    )

    return resolved


def validate_config(config, check_files=True):
    """Validate the current AUR-Net schema."""

    try:

        _validate(config, check_files)

        augmentation = config["augmentation"]

        _require(
            type(augmentation["enabled"]) is bool,
            "Invalid augmentation enabled flag."
        )

        _require(
            augmentation["horizontal_flip"] is False
            and augmentation["vertical_flip"] is False,
            "Image flipping is forbidden."
        )

        _require(
            augmentation["spatial_transforms"] == [],
            "Spatial augmentation is disabled."
        )

        _require(
            augmentation["policy_version"]
            == "augmentation_policy_v2",
            "Unsupported augmentation policy."
        )

        _require(
            augmentation["intensity_transforms"]
            == [
                "gamma_inverse_factor",
                "soft_nonlinear"
            ],
            "Invalid intensity transformation registry."
        )

        policy_hash = augmentation["policy_sha256"]

        _require(
            isinstance(policy_hash, str)
            and len(policy_hash) == 64
            and all(
                c in "0123456789abcdef"
                for c in policy_hash
            ),
            "Invalid augmentation policy hash."
        )

        _require(
            augmentation["enabled"]
            or not config["model"]["robustness_enabled"],
            "Robustness requires augmentation."
        )

    except (KeyError, TypeError, AttributeError) as exc:

        raise ConfigError(
            f"Invalid configuration structure: {exc}"
        ) from exc

    return config


def _validate(config, check_files):

    _require(
        type(config["schema_version"]) is int
        and config["schema_version"] == 1,
        "Unsupported schema version."
    )

    _require(
        config["project"]["research_only"] is True,
        "AUR-Net must remain research-only."
    )

    data = config["data"]
    model = config["model"]
    train = config["training"]
    loader = config["dataloader"]
    loss = config["loss"]
    evaluation = config["evaluation"]
    uncertainty = config["uncertainty"]

    _require(
        tuple(data["classes"]) == CLASSES,
        "Invalid disease class order."
    )

    _require(
        tuple(data["organs"]) == ORGANS,
        "Invalid anatomy organ order."
    )

    _require(
        model["num_classes"] == len(CLASSES),
        "Invalid model class count."
    )

    _require(
        model["backbone"] == "densenet121",
        "Unsupported backbone."
    )

    _require(
        model["multi_label"] is True
        and model["output_type"] == "logits",
        "Expected multi-label logits."
    )

    _require(
        data["image_size"] == 224
        and data["stored_channels"] == 1
        and data["input_channels"] == 3,
        "Invalid image dimensions."
    )

    _require(
        data["image_dtype"] == "uint8"
        and data["mask_bitorder"] == "big",
        "Invalid stored data format."
    )

    _require(
        data["memory_mapping"] is True
        and loader["memory_mapping"] is True,
        "Memory mapping must be enabled."
    )

    expected_counts = {
        "total_images": 20000,
        "train_images": 16234,
        "validate_images": 1766,
        "test_images": 2000,
    }

    for key, expected in expected_counts.items():

        _require(
            type(data[key]) is int
            and data[key] == expected,
            f"Invalid dataset count: {key}"
        )

    _require(
        tuple(data["available_label_strategies"])
        == LABEL_STRATEGIES,
        "Invalid label strategy registry."
    )

    _require(
        data["train_label_strategy"]
        in LABEL_STRATEGIES,
        "Unsupported training label strategy."
    )

    _require(
        data["evaluation_policy"]
        == "explicit_positive_negative_only",
        "Invalid evaluation label policy."
    )

    normalization = data["normalization"]

    _require(
        normalization["type"] == "imagenet",
        "Unsupported normalization."
    )

    _require(
        len(normalization["mean"]) == 3
        and len(normalization["std"]) == 3,
        "Normalization requires three channels."
    )

    _require(
        all(
            _number(x) and 0 <= x <= 1
            for x in normalization["mean"]
        ),
        "Invalid normalization mean."
    )

    _require(
        all(
            _number(x) and x > 0
            for x in normalization["std"]
        ),
        "Invalid normalization standard deviation."
    )

    for key in (
        "batch_size",
        "gradient_accumulation_steps",
        "effective_batch_size",
        "max_epochs",
        "early_stopping_patience"
    ):

        _require(
            _positive_integer(train[key]),
            f"Invalid positive integer: {key}"
        )

    _require(
        train["batch_size"]
        * train["gradient_accumulation_steps"]
        == train["effective_batch_size"],
        "Effective batch size mismatch."
    )

    _require(
        train["effective_batch_size"] == 16,
        "Current experiment protocol requires batch 16."
    )

    _require(
        _number(train["learning_rate"])
        and train["learning_rate"] > 0,
        "Invalid learning rate."
    )

    _require(
        _number(train["weight_decay"])
        and train["weight_decay"] >= 0,
        "Invalid weight decay."
    )

    _require(
        train["optimizer"] == "AdamW",
        "Unsupported optimizer."
    )

    _require(
        train["early_stopping_patience"]
        <= train["max_epochs"],
        "Early stopping patience exceeds epochs."
    )

    _require(
        type(train["seed"]) is int
        and 0 <= train["seed"] < 2**32
        and train["seed"] == config["experiment"]["seed"],
        "Invalid or inconsistent random seed."
    )

    _require(
        train["device"] in ("cuda:0", "cpu"),
        "Unsupported device."
    )

    _require(
        type(train["mixed_precision"]) is bool
        and type(train["grad_scaler"]) is bool,
        "Invalid mixed precision flags."
    )

    if train["mixed_precision"]:

        _require(
            train["device"] == "cuda:0"
            and train["amp_dtype"] == "float16"
            and train["grad_scaler"] is True,
            "FP16 AMP requires CUDA and GradScaler."
        )

    else:

        _require(
            train["grad_scaler"] is False,
            "GradScaler requires mixed precision."
        )

    _require(
        type(loader["num_workers"]) is int
        and loader["num_workers"] >= 0,
        "Invalid DataLoader worker count."
    )

    _require(
        loader["drop_last"] is False
        and loader["train_shuffle"] is True
        and loader["evaluation_shuffle"] is False,
        "Invalid DataLoader sampling policy."
    )

    for key in (
        "anatomy_enabled",
        "uncertainty_enabled",
        "robustness_enabled"
    ):

        _require(
            type(model[key]) is bool,
            f"Invalid model flag: {key}"
        )

    _require(
        model["anatomy_masks_required_at_inference"]
        is False,
        "Anatomy masks cannot be required at inference."
    )

    _require(
        loss["classification"]
        == "weighted_bce_with_logits",
        "Unsupported classification loss."
    )

    _require(
        loss["class_weight_strategy"]
        in ("sqrt_common", "uniform"),
        "Unsupported class weighting."
    )

    _require(
        loss["reduction"] == "active_weight_mean"
        and loss["zero_weight_window_policy"] == "skip",
        "Invalid classification loss reduction."
    )

    for component in ("anatomy", "robustness"):

        value = loss[f"{component}_lambda"]
        enabled = model[f"{component}_enabled"]

        _require(
            _number(value) and value >= 0,
            f"Invalid {component} loss coefficient."
        )

        _require(
            (enabled and value > 0)
            or (not enabled and value == 0),
            f"Inconsistent {component} loss configuration."
        )

    _require(
        type(uncertainty["mc_dropout_enabled"]) is bool
        and type(
            uncertainty["temperature_scaling_enabled"]
        ) is bool,
        "Invalid uncertainty flags."
    )

    if uncertainty["mc_dropout_enabled"]:

        _require(
            model["uncertainty_enabled"]
            and _positive_integer(
                uncertainty["mc_samples"]
            )
            and uncertainty["mc_samples"] >= 2,
            "Invalid MC Dropout configuration."
        )

    else:

        _require(
            uncertainty["mc_samples"] is None,
            "Disabled MC Dropout must have null samples."
        )

    _require(
        not uncertainty["temperature_scaling_enabled"]
        or model["uncertainty_enabled"],
        "Inconsistent temperature scaling configuration."
    )

    _require(
        uncertainty["calibration_split"] == "validate"
        and evaluation["validation_split"] == "validate"
        and evaluation["threshold_selection_split"]
        == "validate",
        "Model selection and calibration require validation."
    )

    _require(
        evaluation["test_tuning_allowed"] is False,
        "Test-set tuning is prohibited."
    )

    for name in ("expert_test", "external_test"):

        _require(
            evaluation[name]["enabled_during_training"]
            is False,
            f"{name} must remain isolated from training."
        )

    _require(
        evaluation["checkpoint_metric"]
        == "macro_average_precision"
        and evaluation["checkpoint_metric_mode"] == "max",
        "Invalid checkpoint selection metric."
    )

    _require(
        config["augmentation"]["horizontal_flip"] is False
        and config["augmentation"]["vertical_flip"] is False,
        "Flipping is disabled in the current protocol."
    )

    required_files = {
        "images", "masks", "geometry", "metadata",
        "completed", "raw_labels", "label_states",
        "evaluation_targets", "evaluation_mask",
        "train_indices", "validate_indices",
        "test_indices", "class_weights",
        "uniform_class_weights"
    }

    for strategy in LABEL_STRATEGIES:

        required_files.add(f"{strategy}_targets")
        required_files.add(f"{strategy}_weights")

    _require(
        required_files.issubset(
            config["paths"]["files"]
        ),
        "Required data path entries are missing."
    )

    for name in required_files:

        path = resolve_data_path(config, name)

        if check_files:

            _require(
                path.is_file(),
                f"Missing data file: {path}"
            )


def load_config(
    base_path=None,
    experiment_path=None,
    check_files=True
):
    """Load, merge and validate experiment configuration."""

    config = read_json(
        DEFAULT_CONFIG if base_path is None
        else base_path
    )

    if experiment_path is not None:

        config = deep_merge(
            config,
            read_json(experiment_path)
        )

    return validate_config(
        config,
        check_files=check_files
    )


def config_hash(config):
    """Compute a stable hash of configuration contents."""

    content = json.dumps(
        config,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False
    )

    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()


def save_config(config, path, overwrite=False):
    """Save a validated configuration snapshot."""

    validate_config(
        config,
        check_files=False
    )

    path = Path(path)

    content = json.dumps(
        config,
        indent=4,
        ensure_ascii=False,
        allow_nan=False
    ) + "\n"

    if path.exists() and not overwrite:

        _require(
            read_json(path) == config,
            f"Refusing to overwrite configuration: {path}"
        )

        return path

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    path.write_text(
        content,
        encoding="utf-8"
    )

    return path
