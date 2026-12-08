from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


class ClassificationLossError(ValueError):
    pass


@dataclass(frozen=True)
class ClassificationLossResult:

    loss: torch.Tensor

    numerator: torch.Tensor

    denominator: torch.Tensor

    active_labels: torch.Tensor


class WeightedClassificationLoss(nn.Module):

    NUM_CLASSES = 6

    def __init__(
        self,
        pos_weight,
        validate_inputs=True
    ):

        super().__init__()

        alpha = torch.as_tensor(
            pos_weight,
            dtype=torch.float32
        ).detach().clone()

        if alpha.shape != (self.NUM_CLASSES,):
            raise ClassificationLossError(
                "pos_weight must have shape (6,)"
            )

        if not torch.isfinite(alpha).all():
            raise ClassificationLossError(
                "pos_weight must be finite"
            )

        if not ((alpha >= 1) & (alpha <= 3)).all():
            raise ClassificationLossError(
                "pos_weight must be in [1, 3]"
            )

        if not isinstance(validate_inputs, bool):
            raise ClassificationLossError(
                "validate_inputs must be bool"
            )

        self.register_buffer(
            "pos_weight",
            alpha
        )

        self.validate_inputs = validate_inputs

    def _validate(
        self,
        logits,
        targets,
        weights
    ):

        for name, tensor in (
            ("logits", logits),
            ("targets", targets),
            ("weights", weights)
        ):

            if not isinstance(
                tensor,
                torch.Tensor
            ):
                raise ClassificationLossError(
                    f"{name} must be a tensor"
                )

            if not tensor.is_floating_point():
                raise ClassificationLossError(
                    f"{name} must be floating point"
                )

        if logits.ndim != 2:
            raise ClassificationLossError(
                "logits must have shape (B, 6)"
            )

        if (
            logits.shape[0] == 0
            or logits.shape[1] != self.NUM_CLASSES
        ):
            raise ClassificationLossError(
                "Invalid logits shape"
            )

        if targets.shape != logits.shape:
            raise ClassificationLossError(
                "targets shape mismatch"
            )

        if weights.shape != logits.shape:
            raise ClassificationLossError(
                "weights shape mismatch"
            )

        if not (
            logits.device
            == targets.device
            == weights.device
            == self.pos_weight.device
        ):
            raise ClassificationLossError(
                "All tensors must use the same device"
            )

        if targets.requires_grad:
            raise ClassificationLossError(
                "targets must not require gradients"
            )

        if weights.requires_grad:
            raise ClassificationLossError(
                "weights must not require gradients"
            )

        if self.validate_inputs:

            for name, tensor in (
                ("logits", logits),
                ("targets", targets),
                ("weights", weights)
            ):

                if not torch.isfinite(tensor).all():
                    raise ClassificationLossError(
                        f"{name} contains nonfinite values"
                    )

            if not (
                (targets >= 0) & (targets <= 1)
            ).all():

                raise ClassificationLossError(
                    "targets must be in [0, 1]"
                )

            if not (
                (weights >= 0) & (weights <= 1)
            ).all():

                raise ClassificationLossError(
                    "weights must be in [0, 1]"
                )

    def forward(
        self,
        logits,
        targets,
        weights
    ):

        self._validate(
            logits,
            targets,
            weights
        )

        # Keep loss arithmetic in float32,
        # even when the model uses AMP.

        with torch.autocast(
            device_type=logits.device.type,
            enabled=False
        ):

            z = logits.float()

            y = targets.float()

            w = weights.float()

            alpha = self.pos_weight.float()

            elementwise = (
                F.binary_cross_entropy_with_logits(
                    z,
                    y,
                    pos_weight=alpha,
                    reduction="none"
                )
            )

            numerator = (
                elementwise * w
            ).sum()

            denominator = w.sum()

            # Do not clamp positive denominators
            # to 1: fractional weights are valid.

            safe_denominator = torch.where(
                denominator > 0,
                denominator,
                torch.ones_like(denominator)
            )

            loss = (
                numerator / safe_denominator
            )

            active_labels = (
                w > 0
            ).sum()

        return ClassificationLossResult(
            loss=loss,
            numerator=numerator,
            denominator=denominator,
            active_labels=active_labels
        )
