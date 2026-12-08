
from dataclasses import dataclass
import math

import torch
from torch import nn

from aur_net.losses.anatomical_bce import (
    AnatomicalBCELoss,
    AnatomicalBCELossError
)

from aur_net.losses.soft_dice import (
    SoftDiceLoss,
    SoftDiceLossError
)


class AnatomyLossError(ValueError):
    pass


@dataclass(frozen=True)
class AnatomyLossResult:

    loss: torch.Tensor

    bce_loss: torch.Tensor

    dice_loss: torch.Tensor

    bce_numerator: torch.Tensor

    bce_denominator: torch.Tensor

    dice_numerator: torch.Tensor

    dice_denominator: torch.Tensor

    bce_per_organ: torch.Tensor

    dice_per_organ: torch.Tensor


class AnatomyAwareLoss(nn.Module):

    def __init__(
        self,
        bce_coefficient=0.5,
        dice_coefficient=0.5,
        epsilon=1e-6,
        validate_inputs=True
    ):

        super().__init__()

        for name, value in (
            ("bce_coefficient", bce_coefficient),
            ("dice_coefficient", dice_coefficient)
        ):

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0 <= value <= 1
            ):
                raise AnatomyLossError(
                    f"Invalid {name}"
                )

        if not math.isclose(
            bce_coefficient + dice_coefficient,
            1.0,
            rel_tol=0,
            abs_tol=1e-8
        ):
            raise AnatomyLossError(
                "Coefficients must sum to one"
            )

        self.bce_coefficient = float(
            bce_coefficient
        )

        self.dice_coefficient = float(
            dice_coefficient
        )

        try:

            self.bce = AnatomicalBCELoss(
                validate_inputs=validate_inputs
            )

            self.dice = SoftDiceLoss(
                epsilon=epsilon,
                validate_inputs=validate_inputs
            )

        except (
            AnatomicalBCELossError,
            SoftDiceLossError
        ) as error:

            raise AnatomyLossError(
                str(error)
            ) from error

    def forward(self, logits, masks):

        try:

            bce = self.bce(logits, masks)

            dice = self.dice(logits, masks)

        except (
            AnatomicalBCELossError,
            SoftDiceLossError
        ) as error:

            raise AnatomyLossError(
                str(error)
            ) from error

        loss = (
            self.bce_coefficient * bce.loss
            + self.dice_coefficient * dice.loss
        )

        return AnatomyLossResult(
            loss=loss,

            bce_loss=bce.loss,

            dice_loss=dice.loss,

            bce_numerator=bce.numerator,

            bce_denominator=bce.denominator,

            dice_numerator=dice.numerator,

            dice_denominator=dice.denominator,

            bce_per_organ=bce.bce_per_organ,

            dice_per_organ=dice.dice_per_organ
        )
