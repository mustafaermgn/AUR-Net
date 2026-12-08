
"""Configuration-driven loss factory for AUR-Net.

Research use only.

The factory binds experiment configuration to the
combined optimization objective.

It does not modify labels or perform model training.
"""

import numpy as np

from aur_net.utils.config import (
    validate_config,
    resolve_data_path
)

from aur_net.losses.combined import CombinedAURLoss


class LossFactoryError(ValueError):
    """Invalid loss factory configuration."""


def create_loss(config, *, validate_inputs=True):

    if not isinstance(validate_inputs, bool):

        raise LossFactoryError(
            "validate_inputs must be bool."
        )

    validate_config(
        config,
        check_files=True
    )

    model = config["model"]
    data = config["data"]
    loss = config["loss"]

    anatomy_enabled = model["anatomy_enabled"]
    uncertainty_enabled = model["uncertainty_enabled"]
    robustness_enabled = model["robustness_enabled"]

    expected_strategy = (
        "aur_weighted_soft"
        if uncertainty_enabled
        else "u_ignore"
    )

    if (
        data["train_label_strategy"]
        != expected_strategy
    ):

        raise LossFactoryError(
            "Uncertainty flag and label strategy mismatch."
        )

    if loss["classification"] != "weighted_bce_with_logits":

        raise LossFactoryError(
            "Unsupported classification objective."
        )

    if loss["reduction"] != "active_weight_mean":

        raise LossFactoryError(
            "Unsupported classification reduction."
        )

    if loss["zero_weight_window_policy"] != "skip":

        raise LossFactoryError(
            "Unsupported inactive window policy."
        )

    weight_strategy = loss["class_weight_strategy"]

    weight_files = {
        "sqrt_common": "class_weights",
        "uniform": "uniform_class_weights"
    }

    if weight_strategy not in weight_files:

        raise LossFactoryError(
            "Unsupported class weight strategy."
        )

    weight_path = resolve_data_path(
        config,
        weight_files[weight_strategy]
    )

    pos_weight = np.load(
        weight_path,
        allow_pickle=False
    )

    if pos_weight.shape != (6,):

        raise LossFactoryError(
            "Expected six positive class weights."
        )

    if pos_weight.dtype != np.float32:

        raise LossFactoryError(
            "Class weights must be float32."
        )

    if (
        not np.isfinite(pos_weight).all()
        or np.any(pos_weight < 1)
        or np.any(pos_weight > 3)
    ):

        raise LossFactoryError(
            "Invalid positive class weights."
        )

    return CombinedAURLoss(
        pos_weight.copy(),
        anatomy_enabled=anatomy_enabled,
        uncertainty_enabled=uncertainty_enabled,
        robustness_enabled=robustness_enabled,
        anatomy_lambda=loss["anatomy_lambda"],
        robustness_lambda=loss["robustness_lambda"],
        validate_inputs=validate_inputs
    )
