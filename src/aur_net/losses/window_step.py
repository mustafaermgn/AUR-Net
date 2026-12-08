from dataclasses import dataclass

import torch

from aur_net.losses.accumulation import AccumulationError

from aur_net.losses.accumulated_combined import (
    build_combined_denominators,
    combined_window_contribution
)


@dataclass(frozen=True)
class WindowStepResult:

    optimizer_updated: bool
    skipped: bool
    reason: str
    sample_count: int
    microbatch_count: int
    backward_count: int
    total_loss: float


def execute_fp32_window(
    optimizer,
    weight_batches,
    loss_callback,
    *,
    anatomy_enabled,
    robustness_enabled
):

    if not isinstance(
        optimizer,
        torch.optim.Optimizer
    ):
        raise AccumulationError(
            "Invalid optimizer."
        )

    if not callable(loss_callback):
        raise AccumulationError(
            "Invalid loss callback."
        )

    optimizer.zero_grad(set_to_none=True)

    weights = tuple(weight_batches)

    denominators = build_combined_denominators(
        weights,
        anatomy_enabled=anatomy_enabled,
        robustness_enabled=robustness_enabled
    )

    if not denominators.has_active_objective:

        return WindowStepResult(
            optimizer_updated=False,
            skipped=True,
            reason="no_active_objective",
            sample_count=denominators.sample_count,
            microbatch_count=len(weights),
            backward_count=0,
            total_loss=0.0
        )

    total_loss = 0.0
    backward_count = 0

    try:

        for index, weight in enumerate(weights):

            result = loss_callback(index)

            expected = weight.double().sum().item()

            actual = (
                result.classification.denominator
                .detach().item()
            )

            if abs(expected - actual) > (
                1e-6 * max(1.0, expected)
            ):
                raise AccumulationError(
                    "Classification denominator mismatch."
                )

            batch_size = weight.shape[0]

            if anatomy_enabled:

                if result.anatomy is None:
                    raise AccumulationError(
                        "Missing anatomy result."
                    )

                if result.anatomy.bce_denominator.item() != (
                    batch_size * 3 * 224 * 224
                ):
                    raise AccumulationError(
                        "Anatomy BCE denominator mismatch."
                    )

                if result.anatomy.dice_denominator.item() != (
                    batch_size * 3
                ):
                    raise AccumulationError(
                        "Anatomy Dice denominator mismatch."
                    )

            if robustness_enabled:

                if result.robustness is None:
                    raise AccumulationError(
                        "Missing robustness result."
                    )

                if result.robustness.denominator.item() != (
                    batch_size * 6
                ):
                    raise AccumulationError(
                        "Robustness denominator mismatch."
                    )

            contribution = combined_window_contribution(
                result,
                denominators
            )

            contribution.loss.backward()

            total_loss += (
                contribution.loss.detach().item()
            )

            backward_count += 1

        gradients = [
            parameter.grad
            for group in optimizer.param_groups
            for parameter in group["params"]
            if parameter.grad is not None
        ]

        if not gradients:
            raise AccumulationError(
                "Active window has no gradients."
            )

        if not all(
            torch.isfinite(gradient).all().item()
            for gradient in gradients
        ):
            raise AccumulationError(
                "Nonfinite parameter gradient."
            )

        optimizer.step()

    finally:

        optimizer.zero_grad(set_to_none=True)

    return WindowStepResult(
        optimizer_updated=True,
        skipped=False,
        reason="updated",
        sample_count=denominators.sample_count,
        microbatch_count=len(weights),
        backward_count=backward_count,
        total_loss=total_loss
    )

