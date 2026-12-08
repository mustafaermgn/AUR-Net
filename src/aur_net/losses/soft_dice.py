
from dataclasses import dataclass
import math

import torch
from torch import nn


class SoftDiceLossError(ValueError):
    pass


@dataclass(frozen=True)
class SoftDiceLossResult:

    loss: torch.Tensor

    numerator: torch.Tensor

    denominator: torch.Tensor

    dice_per_sample_organ: torch.Tensor

    dice_per_organ: torch.Tensor


class SoftDiceLoss(nn.Module):

    NUM_ORGANS = 3

    IMAGE_SIZE = 224

    def __init__(
        self,
        epsilon=1e-6,
        validate_inputs=True
    ):

        super().__init__()

        if (
            isinstance(epsilon, bool)
            or not isinstance(epsilon, (int, float))
            or not math.isfinite(epsilon)
            or not 0 < epsilon <= 1e-3
        ):
            raise SoftDiceLossError(
                "Invalid epsilon"
            )

        if not isinstance(validate_inputs, bool):
            raise SoftDiceLossError(
                "validate_inputs must be bool"
            )

        self.epsilon = float(epsilon)

        self.validate_inputs = validate_inputs

    def _validate(self, logits, masks):

        for name, tensor in (
            ("logits", logits),
            ("masks", masks)
        ):

            if not isinstance(tensor, torch.Tensor):
                raise SoftDiceLossError(
                    f"{name} must be a tensor"
                )

            if not tensor.is_floating_point():
                raise SoftDiceLossError(
                    f"{name} must be floating point"
                )

        if logits.ndim != 4:
            raise SoftDiceLossError(
                "Logits must have four dimensions"
            )

        if (
            logits.shape[0] == 0
            or logits.shape[1:] != (
                self.NUM_ORGANS,
                self.IMAGE_SIZE,
                self.IMAGE_SIZE
            )
        ):
            raise SoftDiceLossError(
                "Expected shape (B, 3, 224, 224)"
            )

        if masks.shape != logits.shape:
            raise SoftDiceLossError(
                "Mask shape mismatch"
            )

        if logits.device != masks.device:
            raise SoftDiceLossError(
                "Device mismatch"
            )

        if masks.requires_grad:
            raise SoftDiceLossError(
                "Masks must not require gradients"
            )

        if self.validate_inputs:

            if not torch.isfinite(logits).all():
                raise SoftDiceLossError(
                    "Nonfinite logits"
                )

            if not torch.isfinite(masks).all():
                raise SoftDiceLossError(
                    "Nonfinite masks"
                )

            if not (
                (masks == 0) | (masks == 1)
            ).all():
                raise SoftDiceLossError(
                    "Masks must be binary"
                )

            if not (
                masks.float().sum(dim=(2, 3)) > 0
            ).all():
                raise SoftDiceLossError(
                    "Empty anatomical mask"
                )

    def forward(self, logits, masks):

        self._validate(logits, masks)

        with torch.autocast(
            device_type=logits.device.type,
            enabled=False
        ):

            probabilities = torch.sigmoid(
                logits.float()
            )

            targets = masks.float()

            intersection = (
                probabilities * targets
            ).sum(dim=(2, 3))

            prediction_mass = probabilities.sum(
                dim=(2, 3)
            )

            target_mass = targets.sum(
                dim=(2, 3)
            )

            dice = (
                2.0 * intersection + self.epsilon
            ) / (
                prediction_mass
                + target_mass
                + self.epsilon
            )

            per_sample_organ_loss = 1.0 - dice

            numerator = per_sample_organ_loss.sum()

            denominator = numerator.new_tensor(
                dice.numel()
            )

            loss = numerator / denominator

        return SoftDiceLossResult(
            loss=loss,
            numerator=numerator,
            denominator=denominator,
            dice_per_sample_organ=dice.detach(),
            dice_per_organ=dice.detach().mean(dim=0)
        )
