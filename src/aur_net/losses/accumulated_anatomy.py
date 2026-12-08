import math
from numbers import Real

import torch

from aur_net.losses.accumulation import AccumulationError


def anatomy_window_contribution(
    result,
    window_bce_denominator,
    window_dice_denominator,
    *,
    bce_coefficient=0.5,
    dice_coefficient=0.5
):
    """Normalize anatomy numerators by window denominators."""

    required = (
        "bce_numerator",
        "bce_denominator",
        "dice_numerator",
        "dice_denominator"
    )

    if not all(hasattr(result, name) for name in required):
        raise AccumulationError("Invalid anatomy loss result.")

    for value in (
        window_bce_denominator,
        window_dice_denominator
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
            or value <= 0
            or int(value) != value
        ):
            raise AccumulationError(
                "Invalid anatomy window denominator."
            )

    if window_bce_denominator != (
        window_dice_denominator * 224 * 224
    ):
        raise AccumulationError(
            "Inconsistent anatomy window denominators."
        )

    if window_dice_denominator % 3 != 0:
        raise AccumulationError(
            "Window must contain three masks per image."
        )

    for value in (bce_coefficient, dice_coefficient):
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
            or not 0 <= value <= 1
        ):
            raise AccumulationError(
                "Invalid anatomy coefficient."
            )

    if not math.isclose(
        bce_coefficient + dice_coefficient,
        1.0,
        abs_tol=1e-8
    ):
        raise AccumulationError(
            "Anatomy coefficients must sum to one."
        )

    bn = result.bce_numerator
    dn = result.dice_numerator

    for value in (bn, dn):
        if (
            not isinstance(value, torch.Tensor)
            or value.ndim != 0
            or not value.is_floating_point()
            or not torch.isfinite(value).item()
            or value.detach().item() < 0
        ):
            raise AccumulationError(
                "Invalid anatomy numerator."
            )

    if bn.device != dn.device:
        raise AccumulationError(
            "Anatomy numerator device mismatch."
        )

    local_bce = float(result.bce_denominator)
    local_dice = float(result.dice_denominator)

    for local, total in (
        (local_bce, window_bce_denominator),
        (local_dice, window_dice_denominator)
    ):
        if (
            not math.isfinite(local)
            or local <= 0
            or int(local) != local
            or local > total
        ):
            raise AccumulationError(
                "Invalid local anatomy denominator."
            )

    if (
        local_dice % 3 != 0
        or local_bce != local_dice * 224 * 224
    ):
        raise AccumulationError(
            "Inconsistent local anatomy denominators."
        )

    with torch.autocast(
        device_type=bn.device.type,
        enabled=False
    ):
        bce = bn.float() / float(
            window_bce_denominator
        )

        dice = dn.float() / float(
            window_dice_denominator
        )

        return (
            float(bce_coefficient) * bce
            + float(dice_coefficient) * dice
        )

