
"""Probability consistency loss for AUR-Net."""

from dataclasses import dataclass

import torch

from torch import nn


class RobustnessLossError(ValueError):

    """Invalid robustness loss input."""


@dataclass(frozen=True)
class RobustnessLossResult:

    loss: torch.Tensor

    numerator: torch.Tensor

    denominator: torch.Tensor


class RobustnessConsistencyLoss(nn.Module):

    """
    Stop-gradient sigmoid probability MSE.

    Inputs:
        reference_logits: floating tensor [B, 6]
        perturbed_logits: floating tensor [B, 6]

    Reference probabilities are detached.
    Perturbed probabilities retain gradients.

    All loss calculations use float32.
    """

    NUM_CLASSES = 6

    def __init__(self, validate_inputs=True):

        super().__init__()

        if not isinstance(validate_inputs, bool):

            raise RobustnessLossError(
                "validate_inputs must be boolean"
            )

        self.validate_inputs = validate_inputs

    def _validate(
        self,
        reference_logits,
        perturbed_logits
    ):

        if not isinstance(
            reference_logits, torch.Tensor
        ):

            raise RobustnessLossError(
                "reference_logits must be a tensor"
            )

        if not isinstance(
            perturbed_logits, torch.Tensor
        ):

            raise RobustnessLossError(
                "perturbed_logits must be a tensor"
            )

        if not reference_logits.is_floating_point():

            raise RobustnessLossError(
                "Reference logits must be floating point"
            )

        if not perturbed_logits.is_floating_point():

            raise RobustnessLossError(
                "Perturbed logits must be floating point"
            )

        if (
            reference_logits.ndim != 2
            or reference_logits.shape[1]
            != self.NUM_CLASSES
            or reference_logits.shape[0] == 0
        ):

            raise RobustnessLossError(
                "Expected nonempty reference shape [B, 6]"
            )

        if (
            reference_logits.shape
            != perturbed_logits.shape
        ):

            raise RobustnessLossError(
                "Reference and perturbed shapes differ"
            )

        if (
            reference_logits.device
            != perturbed_logits.device
        ):

            raise RobustnessLossError(
                "Both tensors must use the same device"
            )

        if self.validate_inputs:

            if not torch.isfinite(
                reference_logits
            ).all():

                raise RobustnessLossError(
                    "Reference logits contain NaN or Inf"
                )

            if not torch.isfinite(
                perturbed_logits
            ).all():

                raise RobustnessLossError(
                    "Perturbed logits contain NaN or Inf"
                )

    def forward(
        self,
        reference_logits,
        perturbed_logits
    ):

        self._validate(
            reference_logits,
            perturbed_logits
        )

        device_type = reference_logits.device.type

        with torch.autocast(
            device_type=device_type,
            enabled=False
        ):

            reference = (
                reference_logits.detach().float()
            )

            perturbed = perturbed_logits.float()

            if self.validate_inputs:

                if not torch.isfinite(reference).all():

                    raise RobustnessLossError(
                        "Reference FP32 conversion overflow"
                    )

                if not torch.isfinite(perturbed).all():

                    raise RobustnessLossError(
                        "Perturbed FP32 conversion overflow"
                    )

            p = torch.sigmoid(reference)

            q = torch.sigmoid(perturbed)

            squared_errors = (p - q).square()

            numerator = squared_errors.sum()

            denominator = numerator.new_tensor(
                squared_errors.numel()
            )

            loss = numerator / denominator

        return RobustnessLossResult(

            loss=loss,

            numerator=numerator,

            denominator=denominator
        )
