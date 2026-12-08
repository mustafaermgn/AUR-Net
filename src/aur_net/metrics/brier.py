from __future__ import annotations

import math

from dataclasses import dataclass

import numpy as np


class BrierScoreError(ValueError):
    pass


def validate_binary_calibration_inputs(
    targets: np.ndarray,
    probabilities: np.ndarray,
    evaluation_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:

    arrays = {
        "targets": targets,
        "probabilities": probabilities,
        "evaluation_mask": evaluation_mask,
    }

    for name, array in arrays.items():

        if not isinstance(array, np.ndarray):
            raise BrierScoreError(
                f"{name} must be a NumPy array"
            )

        if array.ndim != 1:
            raise BrierScoreError(
                f"{name} must be one-dimensional"
            )

    if not (
        targets.shape
        == probabilities.shape
        == evaluation_mask.shape
    ):
        raise BrierScoreError(
            "Input shapes must match"
        )

    if targets.dtype.kind not in "biuf":
        raise BrierScoreError(
            "Targets must have a real numeric dtype"
        )

    if probabilities.dtype.kind != "f":
        raise BrierScoreError(
            "Probabilities must have a floating dtype"
        )

    if evaluation_mask.dtype != np.dtype(bool):
        raise BrierScoreError(
            "Evaluation mask must be boolean"
        )

    if not np.isfinite(probabilities).all():
        raise BrierScoreError(
            "Probabilities must be finite"
        )

    if np.any(
        (probabilities < 0.0)
        | (probabilities > 1.0)
    ):
        raise BrierScoreError(
            "Probabilities must be in [0, 1]"
        )

    active_targets = targets[evaluation_mask]

    if not np.isin(
        active_targets,
        [0, 1]
    ).all():
        raise BrierScoreError(
            "Active targets must be binary"
        )

    y = np.array(
        active_targets,
        dtype=np.float64,
        copy=True
    )

    p = np.array(
        probabilities[evaluation_mask],
        dtype=np.float64,
        copy=True
    )

    y.setflags(write=False)
    p.setflags(write=False)

    return y, p


@dataclass(frozen=True)
class BrierScoreResult:

    score: float

    squared_error_sum: float

    total_samples: int

    valid_samples: int

    ignored_samples: int

    positive_support: int

    negative_support: int

    @property
    def defined(self) -> bool:

        return self.valid_samples > 0

    @property
    def prevalence(self) -> float:

        if not self.defined:
            return math.nan

        return (
            self.positive_support
            / self.valid_samples
        )

    @property
    def undefined_reason(self) -> str | None:

        if self.defined:
            return None

        return "zero_valid_support"

    def to_dict(self) -> dict:

        return {
            "brier_score": (
                self.score
                if self.defined
                else None
            ),
            "squared_error_sum":
                self.squared_error_sum,
            "total_samples":
                self.total_samples,
            "valid_samples":
                self.valid_samples,
            "ignored_samples":
                self.ignored_samples,
            "positive_support":
                self.positive_support,
            "negative_support":
                self.negative_support,
            "prevalence": (
                self.prevalence
                if self.defined
                else None
            ),
            "defined":
                self.defined,
            "undefined_reason":
                self.undefined_reason,
        }


def compute_binary_brier_score(
    targets: np.ndarray,
    probabilities: np.ndarray,
    evaluation_mask: np.ndarray,
) -> BrierScoreResult:

    y, p = validate_binary_calibration_inputs(
        targets,
        probabilities,
        evaluation_mask,
    )

    total = int(targets.size)
    valid = int(y.size)
    ignored = total - valid

    positive = int(
        np.count_nonzero(y == 1.0)
    )

    negative = valid - positive

    if valid == 0:

        return BrierScoreResult(
            score=math.nan,
            squared_error_sum=0.0,
            total_samples=total,
            valid_samples=0,
            ignored_samples=ignored,
            positive_support=0,
            negative_support=0,
        )

    errors = np.square(p - y)

    numerator = float(
        np.sum(
            errors,
            dtype=np.float64
        )
    )

    score = numerator / valid

    return BrierScoreResult(
        score=score,
        squared_error_sum=numerator,
        total_samples=total,
        valid_samples=valid,
        ignored_samples=ignored,
        positive_support=positive,
        negative_support=negative,
    )
