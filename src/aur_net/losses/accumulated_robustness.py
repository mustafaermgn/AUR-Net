import math
from numbers import Real

import torch

from aur_net.losses.accumulation import AccumulationError


def robustness_window_contribution(
    result,
    window_denominator
):
    """Normalize robustness loss by the entire window."""

    if not all(
        hasattr(result, name)
        for name in ("numerator", "denominator")
    ):
        raise AccumulationError(
            "Invalid robustness loss result."
        )

    if (
        isinstance(window_denominator, bool)
        or not isinstance(window_denominator, Real)
        or not math.isfinite(window_denominator)
        or window_denominator <= 0
        or int(window_denominator) != window_denominator
        or window_denominator % 6 != 0
    ):
        raise AccumulationError(
            "Invalid robustness window denominator."
        )

    numerator = result.numerator

    if (
        not isinstance(numerator, torch.Tensor)
        or numerator.ndim != 0
        or not numerator.is_floating_point()
        or not torch.isfinite(numerator).item()
        or numerator.detach().item() < 0
    ):
        raise AccumulationError(
            "Invalid robustness numerator."
        )

    local = result.denominator

    if isinstance(local, torch.Tensor):

        if local.ndim != 0 or local.requires_grad:
            raise AccumulationError(
                "Invalid local denominator tensor."
            )

        local = local.detach().item()

    if (
        isinstance(local, bool)
        or not isinstance(local, Real)
        or not math.isfinite(local)
        or local <= 0
        or int(local) != local
        or local % 6 != 0
        or local > window_denominator
    ):
        raise AccumulationError(
            "Invalid local robustness denominator."
        )

    with torch.autocast(
        device_type=numerator.device.type,
        enabled=False
    ):
        return numerator.float() / float(
            window_denominator
        )

