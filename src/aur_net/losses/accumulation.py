from dataclasses import dataclass
from collections.abc import Mapping
from itertools import islice

import torch


class AccumulationError(ValueError):
    """Invalid accumulation window or batch."""


@dataclass(frozen=True)
class WindowDenominators:

    classification: float
    anatomy_bce: int
    anatomy_dice: int
    robustness: int


@dataclass(frozen=True)
class AccumulationWindow:

    batches: tuple
    sample_count: int
    microbatch_count: int
    denominators: WindowDenominators
    has_active_objective: bool
    is_partial: bool


def positive_integer(value, name):

    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value <= 0
    ):
        raise AccumulationError(
            f"{name} must be a positive integer."
        )

    return value


def validate_weights(weights):

    if not isinstance(weights, torch.Tensor):
        raise AccumulationError(
            "Weights must be a tensor."
        )

    if weights.device.type != "cpu":
        raise AccumulationError(
            "Window weights must remain on CPU."
        )

    if (
        weights.ndim != 2
        or weights.shape[0] == 0
        or weights.shape[1] != 6
    ):
        raise AccumulationError(
            "Weights must have shape (B, 6)."
        )

    if not weights.is_floating_point():
        raise AccumulationError(
            "Weights must be floating point."
        )

    if weights.requires_grad:
        raise AccumulationError(
            "Weights must not require gradients."
        )

    if not torch.isfinite(weights).all().item():
        raise AccumulationError(
            "Weights must be finite."
        )

    if (
        (weights < 0).any().item()
        or (weights > 1).any().item()
    ):
        raise AccumulationError(
            "Weights must be in [0, 1]."
        )


def build_accumulation_window(
    batches,
    *,
    accumulation_steps,
    physical_batch_size,
    anatomy_enabled,
    robustness_enabled
):

    accumulation_steps = positive_integer(
        accumulation_steps,
        "accumulation_steps"
    )

    physical_batch_size = positive_integer(
        physical_batch_size,
        "physical_batch_size"
    )

    if not isinstance(anatomy_enabled, bool):
        raise AccumulationError(
            "anatomy_enabled must be bool."
        )

    if not isinstance(robustness_enabled, bool):
        raise AccumulationError(
            "robustness_enabled must be bool."
        )

    batches = tuple(batches)

    if not batches:
        raise AccumulationError(
            "Empty accumulation window."
        )

    if len(batches) > accumulation_steps:
        raise AccumulationError(
            "Too many microbatches."
        )

    sample_count = 0
    classification_denominator = 0.0

    for batch in batches:

        if not isinstance(batch, Mapping):
            raise AccumulationError(
                "Batch must be a mapping."
            )

        if "weights" not in batch:
            raise AccumulationError(
                "Missing batch weights."
            )

        weights = batch["weights"]

        validate_weights(weights)

        size = weights.shape[0]

        if size > physical_batch_size:
            raise AccumulationError(
                "Microbatch exceeds physical batch size."
            )

        sample_count += size

        classification_denominator += (
            weights.detach().double().sum().item()
        )

        if anatomy_enabled:

            masks = batch.get("anatomy_masks")

            if not isinstance(masks, torch.Tensor):
                raise AccumulationError(
                    "Missing anatomy masks."
                )

            if masks.device.type != "cpu":
                raise AccumulationError(
                    "Anatomy masks must remain on CPU."
                )

            if tuple(masks.shape) != (
                size, 3, 224, 224
            ):
                raise AccumulationError(
                    "Invalid anatomy mask shape."
                )

        if robustness_enabled:

            perturbed = batch.get("perturbed_image")

            if not isinstance(perturbed, torch.Tensor):
                raise AccumulationError(
                    "Missing perturbed image."
                )

            if perturbed.device.type != "cpu":
                raise AccumulationError(
                    "Perturbed images must remain on CPU."
                )

            if tuple(perturbed.shape) != (
                size, 3, 224, 224
            ):
                raise AccumulationError(
                    "Invalid perturbed image shape."
                )

    denominators = WindowDenominators(
        classification=classification_denominator,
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
        )
    )

    has_active_objective = (
        denominators.classification > 0
        or denominators.anatomy_bce > 0
        or denominators.robustness > 0
    )

    return AccumulationWindow(
        batches=batches,
        sample_count=sample_count,
        microbatch_count=len(batches),
        denominators=denominators,
        has_active_objective=has_active_objective,
        is_partial=(
            sample_count
            < physical_batch_size * accumulation_steps
        )
    )


def iter_accumulation_windows(
    loader,
    *,
    accumulation_steps,
    physical_batch_size,
    anatomy_enabled,
    robustness_enabled
):

    positive_integer(
        accumulation_steps,
        "accumulation_steps"
    )

    positive_integer(
        physical_batch_size,
        "physical_batch_size"
    )

    iterator = iter(loader)

    while True:

        batches = tuple(
            islice(iterator, accumulation_steps)
        )

        if not batches:
            return

        yield build_accumulation_window(
            batches,
            accumulation_steps=accumulation_steps,
            physical_batch_size=physical_batch_size,
            anatomy_enabled=anatomy_enabled,
            robustness_enabled=robustness_enabled
        )

