import math
from numbers import Real

import torch

from aur_net.losses.classification import (
    ClassificationLossResult
)

from aur_net.losses.accumulation import (
    AccumulationError
)


def classification_window_contribution(
    result,
    window_denominator
):
    """Normalize a microbatch numerator by its window."""

    if not isinstance(result, ClassificationLossResult):
        raise AccumulationError(
            "Invalid classification loss result."
        )

    if (
        isinstance(window_denominator, bool)
        or not isinstance(window_denominator, Real)
        or not math.isfinite(window_denominator)
        or window_denominator < 0
    ):
        raise AccumulationError(
            "Invalid window denominator."
        )

    numerator = result.numerator
    denominator = result.denominator

    if numerator.ndim != 0 or denominator.ndim != 0:
        raise AccumulationError(
            "Numerator and denominator must be scalar."
        )

    if not torch.isfinite(numerator).item():
        raise AccumulationError(
            "Nonfinite classification numerator."
        )

    local_denominator = float(
        denominator.detach().item()
    )

    if (
        not math.isfinite(local_denominator)
        or local_denominator < 0
    ):
        raise AccumulationError(
            "Invalid local denominator."
        )

    tolerance = (
        1e-6 * max(
            abs(window_denominator),
            abs(local_denominator)
        )
    )

    if local_denominator > window_denominator + tolerance:
        raise AccumulationError(
            "Local denominator exceeds window denominator."
        )

    if local_denominator == 0:

        if numerator.detach().item() != 0:
            raise AccumulationError(
                "Zero denominator with nonzero numerator."
            )

    with torch.autocast(
        device_type=numerator.device.type,
        enabled=False
    ):

        numerator = numerator.float()

        if window_denominator == 0:

            if local_denominator != 0:
                raise AccumulationError(
                    "Active labels in zero-weight window."
                )

            return numerator * 0.0

        return numerator / float(window_denominator)

