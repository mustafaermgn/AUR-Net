
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


class AnatomicalBCELossError(ValueError):
    pass


@dataclass(frozen=True)
class AnatomicalBCELossResult:

    loss: torch.Tensor

    numerator: torch.Tensor

    denominator: torch.Tensor

    bce_per_sample_organ: torch.Tensor

    bce_per_organ: torch.Tensor


class AnatomicalBCELoss(nn.Module):

    NUM_ORGANS = 3

    IMAGE_SIZE = 224

    def __init__(self, validate_inputs=True):

        super().__init__()

        if not isinstance(validate_inputs, bool):
            raise AnatomicalBCELossError(
                "validate_inputs must be bool"
            )

        self.validate_inputs = validate_inputs

    def _validate(self, logits, masks):

        for name, tensor in (
            ("logits", logits),
            ("masks", masks)
        ):

            if not isinstance(tensor, torch.Tensor):
                raise AnatomicalBCELossError(
                    f"{name} must be a tensor"
                )

            if not tensor.is_floating_point():
                raise AnatomicalBCELossError(
                    f"{name} must be floating point"
                )

        if logits.ndim != 4:
            raise AnatomicalBCELossError(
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
            raise AnatomicalBCELossError(
                "Expected shape (B, 3, 224, 224)"
            )

        if masks.shape != logits.shape:
            raise AnatomicalBCELossError(
                "Mask shape mismatch"
            )

        if logits.device != masks.device:
            raise AnatomicalBCELossError(
                "Device mismatch"
            )

        if masks.requires_grad:
            raise AnatomicalBCELossError(
                "Masks must not require gradients"
            )

        if self.validate_inputs:

            if not torch.isfinite(logits).all():
                raise AnatomicalBCELossError(
                    "Nonfinite logits"
                )

            if not torch.isfinite(masks).all():
                raise AnatomicalBCELossError(
                    "Nonfinite masks"
                )

            if not (
                (masks == 0) | (masks == 1)
            ).all():
                raise AnatomicalBCELossError(
                    "Masks must be binary"
                )

            if not (
                masks.float().sum(dim=(2, 3)) > 0
            ).all():
                raise AnatomicalBCELossError(
                    "Empty anatomical mask"
                )

    def forward(self, logits, masks):

        self._validate(logits, masks)

        with torch.autocast(
            device_type=logits.device.type,
            enabled=False
        ):

            z = logits.float()

            targets = masks.float()

            elementwise = (
                F.binary_cross_entropy_with_logits(
                    z,
                    targets,
                    reduction="none"
                )
            )

            numerator = elementwise.sum()

            denominator = numerator.new_tensor(
                elementwise.numel()
            )

            loss = numerator / denominator

            per_sample_organ = (
                elementwise.detach().mean(
                    dim=(2, 3)
                )
            )

        return AnatomicalBCELossResult(
            loss=loss,
            numerator=numerator,
            denominator=denominator,
            bce_per_sample_organ=per_sample_organ,
            bce_per_organ=per_sample_organ.mean(dim=0)
        )
