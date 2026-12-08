import math

from dataclasses import dataclass
from numbers import Real

import torch

from aur_net.losses.accumulation import (
    AccumulationError
)

from aur_net.losses.accumulated_robustness import (
    robustness_window_contribution
)


def scalar_value(value):

    if isinstance(value, torch.Tensor):

        if value.ndim != 0 or value.requires_grad:
            raise AccumulationError(
                "Invalid denominator tensor."
            )

        value = value.detach().item()

    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or value < 0
    ):
        raise AccumulationError(
            "Invalid denominator."
        )

    return float(value)


@dataclass(frozen=True)
class CombinedWindowDenominators:

    classification: float
    anatomy_bce: int
    anatomy_dice: int
    robustness: int
    sample_count: int

    @property
    def has_active_objective(self):

        return (
            self.classification > 0
            or self.anatomy_bce > 0
            or self.robustness > 0
        )


@dataclass(frozen=True)
class AccumulatedCombinedResult:

    loss: torch.Tensor
    classification: torch.Tensor
    anatomy: torch.Tensor
    robustness: torch.Tensor
    has_active_objective: bool


def build_combined_denominators(
    weight_batches,
    *,
    anatomy_enabled,
    robustness_enabled
):

    if not isinstance(anatomy_enabled, bool):
        raise AccumulationError(
            "Invalid anatomy flag."
        )

    if not isinstance(robustness_enabled, bool):
        raise AccumulationError(
            "Invalid robustness flag."
        )

    sample_count = 0
    classification = 0.0

    for weights in weight_batches:

        if (
            not isinstance(weights, torch.Tensor)
            or weights.ndim != 2
            or weights.shape[0] == 0
            or weights.shape[1] != 6
            or not weights.is_floating_point()
            or weights.requires_grad
        ):
            raise AccumulationError(
                "Invalid weight batch."
            )

        if (
            not torch.isfinite(weights).all().item()
            or (weights < 0).any().item()
            or (weights > 1).any().item()
        ):
            raise AccumulationError(
                "Invalid weight values."
            )

        sample_count += weights.shape[0]

        classification += (
            weights.detach().double().sum().item()
        )

    if sample_count == 0:
        raise AccumulationError(
            "Empty accumulation window."
        )

    return CombinedWindowDenominators(
        classification=classification,
        anatomy_bce=(
            sample_count * 3 * 224 * 224
            if anatomy_enabled else 0
        ),
        anatomy_dice=(
            sample_count * 3
            if anatomy_enabled else 0
        ),
        robustness=(
            sample_count * 6
            if robustness_enabled else 0
        ),
        sample_count=sample_count
    )


def normalize_component(
    numerator,
    local_denominator,
    window_denominator
):

    if (
        not isinstance(numerator, torch.Tensor)
        or numerator.ndim != 0
        or not numerator.is_floating_point()
        or not torch.isfinite(numerator).item()
        or numerator.detach().item() < 0
    ):
        raise AccumulationError(
            "Invalid loss numerator."
        )

    local = scalar_value(local_denominator)
    window = scalar_value(window_denominator)

    tolerance = 1e-6 * max(1.0, window)

    if local > window + tolerance:
        raise AccumulationError(
            "Local denominator exceeds window."
        )

    if local == 0 and numerator.detach().item() != 0:
        raise AccumulationError(
            "Nonzero numerator without supervision."
        )

    if window == 0:

        if local != 0:
            raise AccumulationError(
                "Active local denominator in empty window."
            )

        return numerator.float() * 0.0

    return numerator.float() / window


def combined_window_contribution(
    result,
    denominators
):

    if not isinstance(
        denominators,
        CombinedWindowDenominators
    ):
        raise AccumulationError(
            "Invalid window denominators."
        )

    required = (
        "classification",
        "anatomy",
        "robustness",
        "anatomy_lambda",
        "robustness_lambda",
        "anatomy_bce_coefficient",
        "anatomy_dice_coefficient"
    )

    if not all(
        hasattr(result, name)
        for name in required
    ):
        raise AccumulationError(
            "Invalid combined loss result."
        )

    if (
        (result.anatomy is not None)
        != (denominators.anatomy_bce > 0)
    ):
        raise AccumulationError(
            "Anatomy configuration mismatch."
        )

    if (
        (result.robustness is not None)
        != (denominators.robustness > 0)
    ):
        raise AccumulationError(
            "Robustness configuration mismatch."
        )

    classification = result.classification

    with torch.autocast(
        device_type=classification.numerator.device.type,
        enabled=False
    ):

        cls = normalize_component(
            classification.numerator,
            classification.denominator,
            denominators.classification
        )

        anatomy = cls.new_zeros(())
        robustness = cls.new_zeros(())

        if result.anatomy is not None:

            component = result.anatomy

            bce = normalize_component(
                component.bce_numerator,
                component.bce_denominator,
                denominators.anatomy_bce
            )

            dice = normalize_component(
                component.dice_numerator,
                component.dice_denominator,
                denominators.anatomy_dice
            )

            anatomy = (
                result.anatomy_bce_coefficient * bce
                + result.anatomy_dice_coefficient * dice
            )

        if result.robustness is not None:

            robustness = (
                robustness_window_contribution(
                    result.robustness,
                    denominators.robustness
                )
            )

        total = (
            cls
            + result.anatomy_lambda * anatomy
            + result.robustness_lambda * robustness
        )

    if not torch.isfinite(total).item():
        raise AccumulationError(
            "Nonfinite combined contribution."
        )

    return AccumulatedCombinedResult(
        loss=total,
        classification=cls,
        anatomy=anatomy,
        robustness=robustness,
        has_active_objective=(
            denominators.has_active_objective
        )
    )

