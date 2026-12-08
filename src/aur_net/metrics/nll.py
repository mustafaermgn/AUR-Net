from __future__ import annotations

import math

from dataclasses import dataclass

import numpy as np

from .brier import (
    BrierScoreError,
    validate_binary_calibration_inputs,
)


NLL_EPSILON = 1e-7


class NLLError(ValueError):
    pass


@dataclass(frozen=True)
class NLLResult:

    score: float

    negative_log_likelihood_sum: float

    total_samples: int
    valid_samples: int
    ignored_samples: int

    positive_support: int
    negative_support: int

    lower_clipped_count: int
    upper_clipped_count: int

    epsilon: float

    @property
    def defined(self) -> bool:

        return self.valid_samples > 0

    @property
    def clipped_count(self) -> int:

        return (
            self.lower_clipped_count +
            self.upper_clipped_count
        )

    @property
    def clipped_fraction(self) -> float:

        if not self.defined:
            return math.nan

        return (
            self.clipped_count /
            self.valid_samples
        )

    @property
    def prevalence(self) -> float:

        if not self.defined:
            return math.nan

        return (
            self.positive_support /
            self.valid_samples
        )

    @property
    def undefined_reason(self) -> str | None:

        if self.defined:
            return None

        return "zero_valid_support"

    def to_dict(self) -> dict:

        return {
            "nll": (
                self.score
                if self.defined else None
            ),
            "negative_log_likelihood_sum":
                self.negative_log_likelihood_sum,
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
            "lower_clipped_count":
                self.lower_clipped_count,
            "upper_clipped_count":
                self.upper_clipped_count,
            "clipped_count":
                self.clipped_count,
            "clipped_fraction": (
                self.clipped_fraction
                if self.defined else None
            ),
            "epsilon":
                self.epsilon,
            "prevalence": (
                self.prevalence
                if self.defined else None
            ),
            "defined":
                self.defined,
            "undefined_reason":
                self.undefined_reason,
        }


def compute_binary_nll(
    targets: np.ndarray,
    probabilities: np.ndarray,
    evaluation_mask: np.ndarray,
) -> NLLResult:

    try:

        y, p = validate_binary_calibration_inputs(
            targets,
            probabilities,
            evaluation_mask
        )

    except BrierScoreError as error:

        raise NLLError(str(error)) from error

    total = int(targets.size)
    valid = int(y.size)

    positive = int(
        np.count_nonzero(y == 1.0)
    )

    lower_clipped = int(
        np.count_nonzero(
            p < NLL_EPSILON
        )
    )

    upper_clipped = int(
        np.count_nonzero(
            p > 1.0 - NLL_EPSILON
        )
    )

    if valid == 0:

        return NLLResult(
            score=math.nan,
            negative_log_likelihood_sum=0.0,
            total_samples=total,
            valid_samples=0,
            ignored_samples=total,
            positive_support=0,
            negative_support=0,
            lower_clipped_count=0,
            upper_clipped_count=0,
            epsilon=NLL_EPSILON,
        )

    clipped = np.clip(
        p,
        NLL_EPSILON,
        1.0 - NLL_EPSILON
    )

    losses = np.where(
        y == 1.0,
        -np.log(clipped),
        -np.log1p(-clipped)
    )

    numerator = float(
        np.sum(
            losses,
            dtype=np.float64
        )
    )

    score = numerator / valid

    return NLLResult(
        score=score,
        negative_log_likelihood_sum=numerator,
        total_samples=total,
        valid_samples=valid,
        ignored_samples=total - valid,
        positive_support=positive,
        negative_support=valid - positive,
        lower_clipped_count=lower_clipped,
        upper_clipped_count=upper_clipped,
        epsilon=NLL_EPSILON,
    )
