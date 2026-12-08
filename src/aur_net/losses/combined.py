
"""Combined optimization objective for AUR-Net.

Research use only.

The uncertainty label policy is supplied by the dataset
through targets and label weights.

This module does not implement gradient accumulation.
It exposes component numerators and denominators for
correct accumulation in the training engine.
"""

import math

from dataclasses import dataclass
from numbers import Real

import torch
from torch import nn

from aur_net.losses.classification import (
    WeightedClassificationLoss,
    ClassificationLossResult
)

from aur_net.losses.anatomy import (
    AnatomyAwareLoss,
    AnatomyLossResult
)

from aur_net.losses.robustness import (
    RobustnessConsistencyLoss,
    RobustnessLossResult
)


class CombinedLossError(ValueError):
    """Invalid combined loss configuration or input."""


@dataclass(frozen=True)
class CombinedLossResult:

    loss: torch.Tensor

    classification: ClassificationLossResult

    anatomy: AnatomyLossResult | None

    robustness: RobustnessLossResult | None

    anatomy_lambda: float

    robustness_lambda: float

    anatomy_bce_coefficient: float

    anatomy_dice_coefficient: float

    has_active_objective: bool

    @property
    def classification_loss(self):

        return self.classification.loss

    @property
    def anatomy_loss(self):

        if self.anatomy is None:
            return self.loss.new_zeros(())

        return self.anatomy.loss

    @property
    def robustness_loss(self):

        if self.robustness is None:
            return self.loss.new_zeros(())

        return self.robustness.loss

    @property
    def weighted_anatomy_loss(self):

        return (
            self.anatomy_lambda
            * self.anatomy_loss
        )

    @property
    def weighted_robustness_loss(self):

        return (
            self.robustness_lambda
            * self.robustness_loss
        )


def _validate_flag(value, name):

    if not isinstance(value, bool):

        raise CombinedLossError(
            f"{name} must be bool."
        )

    return value


def _validate_lambda(value, name, enabled):

    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
    ):

        raise CombinedLossError(
            f"{name} must be a real number."
        )

    value = float(value)

    if not math.isfinite(value) or value < 0:

        raise CombinedLossError(
            f"{name} must be finite and nonnegative."
        )

    if enabled and value <= 0:

        raise CombinedLossError(
            f"{name} must be positive when enabled."
        )

    if not enabled and value != 0:

        raise CombinedLossError(
            f"{name} must be zero when disabled."
        )

    return value


class CombinedAURLoss(nn.Module):

    def __init__(
        self,
        pos_weight,
        *,
        anatomy_enabled=False,
        uncertainty_enabled=False,
        robustness_enabled=False,
        anatomy_lambda=0.0,
        robustness_lambda=0.0,
        validate_inputs=True
    ):

        super().__init__()

        self.anatomy_enabled = _validate_flag(
            anatomy_enabled,
            "anatomy_enabled"
        )

        self.uncertainty_enabled = _validate_flag(
            uncertainty_enabled,
            "uncertainty_enabled"
        )

        self.robustness_enabled = _validate_flag(
            robustness_enabled,
            "robustness_enabled"
        )

        self.validate_inputs = _validate_flag(
            validate_inputs,
            "validate_inputs"
        )

        self.anatomy_lambda = _validate_lambda(
            anatomy_lambda,
            "anatomy_lambda",
            self.anatomy_enabled
        )

        self.robustness_lambda = _validate_lambda(
            robustness_lambda,
            "robustness_lambda",
            self.robustness_enabled
        )

        self.anatomy_bce_coefficient = 0.5
        self.anatomy_dice_coefficient = 0.5

        self.classification = (
            WeightedClassificationLoss(
                pos_weight,
                validate_inputs=validate_inputs
            )
        )

        self.anatomy = (
            AnatomyAwareLoss(
                bce_coefficient=(
                    self.anatomy_bce_coefficient
                ),
                dice_coefficient=(
                    self.anatomy_dice_coefficient
                ),
                epsilon=1e-6,
                validate_inputs=validate_inputs
            )
            if self.anatomy_enabled
            else None
        )

        self.robustness = (
            RobustnessConsistencyLoss(
                validate_inputs=validate_inputs
            )
            if self.robustness_enabled
            else None
        )

    def forward(
        self,
        logits,
        targets,
        weights,
        *,
        anatomy_logits=None,
        anatomy_masks=None,
        perturbed_logits=None
    ):

        if self.anatomy_enabled:

            if (
                anatomy_logits is None
                or anatomy_masks is None
            ):

                raise CombinedLossError(
                    "Anatomy requires logits and masks."
                )

            if (
                not isinstance(anatomy_logits, torch.Tensor)
                or not isinstance(anatomy_masks, torch.Tensor)
            ):

                raise CombinedLossError(
                    "Anatomy inputs must be tensors."
                )

        elif (
            anatomy_logits is not None
            or anatomy_masks is not None
        ):

            raise CombinedLossError(
                "Anatomy inputs supplied while disabled."
            )

        if self.robustness_enabled:

            if perturbed_logits is None:

                raise CombinedLossError(
                    "Robustness requires perturbed logits."
                )

            if not isinstance(
                perturbed_logits, torch.Tensor
            ):

                raise CombinedLossError(
                    "Perturbed logits must be a tensor."
                )

        elif perturbed_logits is not None:

            raise CombinedLossError(
                "Robustness input supplied while disabled."
            )

        cls = self.classification(
            logits,
            targets,
            weights
        )

        ana = None
        rob = None

        if self.anatomy_enabled:

            if (
                anatomy_logits.ndim != 4
                or anatomy_masks.ndim != 4
                or anatomy_logits.shape[0]
                != logits.shape[0]
                or anatomy_masks.shape[0]
                != logits.shape[0]
            ):

                raise CombinedLossError(
                    "Anatomy batch size mismatch."
                )

            if (
                anatomy_logits.device != logits.device
                or anatomy_masks.device != logits.device
            ):

                raise CombinedLossError(
                    "Anatomy device mismatch."
                )

            ana = self.anatomy(
                anatomy_logits,
                anatomy_masks
            )

        if self.robustness_enabled:

            rob = self.robustness(
                logits,
                perturbed_logits
            )

        with torch.autocast(
            device_type=logits.device.type,
            enabled=False
        ):

            total = cls.loss.float()

            if ana is not None:

                total = (
                    total
                    + self.anatomy_lambda
                    * ana.loss.float()
                )

            if rob is not None:

                total = (
                    total
                    + self.robustness_lambda
                    * rob.loss.float()
                )

        active = (
            ana is not None
            or rob is not None
            or bool(cls.denominator.detach().item() > 0)
        )

        if self.validate_inputs:

            if not bool(torch.isfinite(total)):

                raise CombinedLossError(
                    "Combined loss is not finite."
                )

        return CombinedLossResult(
            loss=total,
            classification=cls,
            anatomy=ana,
            robustness=rob,
            anatomy_lambda=self.anatomy_lambda,
            robustness_lambda=self.robustness_lambda,
            anatomy_bce_coefficient=(
                self.anatomy_bce_coefficient
            ),
            anatomy_dice_coefficient=(
                self.anatomy_dice_coefficient
            ),
            has_active_objective=active
        )
