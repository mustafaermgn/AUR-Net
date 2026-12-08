from dataclasses import dataclass
import math

import torch

from aur_net.losses.accumulation import (
    AccumulationError
)

from aur_net.losses.accumulated_combined import (
    build_combined_denominators,
    combined_window_contribution
)


@dataclass(frozen=True)
class AMPWindowStepResult:

    optimizer_updated: bool
    skipped: bool
    reason: str

    sample_count: int
    microbatch_count: int
    backward_count: int

    total_loss: float

    initial_scale: float
    final_scale: float

    unscale_count: int
    scaler_step_count: int
    scaler_update_count: int

    overflow_detected: bool


def execute_amp_window(
    optimizer,
    scaler,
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

    if not isinstance(
        scaler,
        torch.amp.GradScaler
    ):
        raise AccumulationError(
            "Invalid GradScaler."
        )

    if not scaler.is_enabled():
        raise AccumulationError(
            "GradScaler must be enabled."
        )

    if not callable(loss_callback):
        raise AccumulationError(
            "Invalid loss callback."
        )

    parameters = [
        parameter
        for group in optimizer.param_groups
        for parameter in group["params"]
    ]

    if not parameters:
        raise AccumulationError(
            "Optimizer has no parameters."
        )

    devices = {
        parameter.device
        for parameter in parameters
    }

    if len(devices) != 1:
        raise AccumulationError(
            "Optimizer parameters must share one device."
        )

    device = next(iter(devices))

    if device.type != "cuda":
        raise AccumulationError(
            "AMP window requires CUDA parameters."
        )

    if any(
        parameter.dtype != torch.float32
        for parameter in parameters
    ):
        raise AccumulationError(
            "Optimizer parameters must remain FP32."
        )

    optimizer.zero_grad(set_to_none=True)

    weights = tuple(weight_batches)

    denominators = build_combined_denominators(
        weights,
        anatomy_enabled=anatomy_enabled,
        robustness_enabled=robustness_enabled
    )

    initial_scale = float(scaler.get_scale())

    if (
        not math.isfinite(initial_scale)
        or initial_scale <= 0
    ):
        raise AccumulationError(
            "Invalid initial GradScaler scale."
        )

    if not denominators.has_active_objective:

        return AMPWindowStepResult(
            optimizer_updated=False,
            skipped=True,
            reason="no_active_objective",
            sample_count=denominators.sample_count,
            microbatch_count=len(weights),
            backward_count=0,
            total_loss=0.0,
            initial_scale=initial_scale,
            final_scale=initial_scale,
            unscale_count=0,
            scaler_step_count=0,
            scaler_update_count=0,
            overflow_detected=False
        )

    total_loss = 0.0
    backward_count = 0

    unscale_count = 0
    scaler_step_count = 0
    scaler_update_count = 0

    optimizer_updated = False
    overflow_detected = False

    try:

        for index, weight in enumerate(weights):

            if scaler.get_scale() != initial_scale:
                raise AccumulationError(
                    "GradScaler scale changed within window."
                )

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16
            ):

                result = loss_callback(index)

            expected = weight.double().sum().item()

            actual = (
                result.classification.denominator
                .detach().item()
            )

            if (
                not math.isfinite(actual)
                or abs(expected - actual)
                > 1e-6 * max(1.0, expected)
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

            elif result.anatomy is not None:

                raise AccumulationError(
                    "Unexpected anatomy result."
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

            elif result.robustness is not None:

                raise AccumulationError(
                    "Unexpected robustness result."
                )

            with torch.autocast(
                device_type="cuda",
                enabled=False
            ):

                contribution = combined_window_contribution(
                    result,
                    denominators
                )

                loss = contribution.loss

            if loss.ndim != 0:
                raise AccumulationError(
                    "Window loss must be scalar."
                )

            if loss.dtype != torch.float32:
                raise AccumulationError(
                    "Window loss must remain FP32."
                )

            if loss.device != device:
                raise AccumulationError(
                    "Window loss device mismatch."
                )

            if not torch.isfinite(loss).item():
                raise AccumulationError(
                    "Nonfinite forward loss."
                )

            if not loss.requires_grad:
                raise AccumulationError(
                    "Window loss has no gradient graph."
                )

            scaler.scale(loss).backward()

            backward_count += 1

            total_loss += loss.detach().item()

            if scaler.get_scale() != initial_scale:
                raise AccumulationError(
                    "Scale changed during backward."
                )

            del result, contribution, loss

        gradients = [
            parameter.grad
            for parameter in parameters
            if parameter.grad is not None
        ]

        if not gradients:
            raise AccumulationError(
                "Active window has no gradients."
            )

        scaler.unscale_(optimizer)

        unscale_count += 1

        gradients_finite = all(
            torch.isfinite(gradient).all().item()
            for gradient in gradients
        )

        overflow_detected = not gradients_finite

        # GradScaler performs the optimizer step
        # only if the recorded gradients are finite.

        scaler.step(optimizer)

        scaler_step_count += 1

        scaler.update()

        scaler_update_count += 1

        optimizer_updated = gradients_finite

        final_scale = float(scaler.get_scale())

    finally:

        optimizer.zero_grad(set_to_none=True)

    return AMPWindowStepResult(
        optimizer_updated=optimizer_updated,
        skipped=not optimizer_updated,
        reason=(
            "gradient_overflow"
            if overflow_detected
            else "updated"
        ),
        sample_count=denominators.sample_count,
        microbatch_count=len(weights),
        backward_count=backward_count,
        total_loss=total_loss,
        initial_scale=initial_scale,
        final_scale=final_scale,
        unscale_count=unscale_count,
        scaler_step_count=scaler_step_count,
        scaler_update_count=scaler_update_count,
        overflow_detected=overflow_detected
    )
