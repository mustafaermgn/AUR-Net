from __future__ import annotations

import math

from dataclasses import dataclass

import numpy as np

from .brier import (
    BrierScoreError,
    validate_binary_calibration_inputs,
)


N_BINS = 15


class ECEError(ValueError):
    pass


def ece_bin_edges() -> np.ndarray:

    edges = np.linspace(
        0.0,
        1.0,
        N_BINS + 1,
        dtype=np.float64
    )

    edges.setflags(write=False)

    return edges


@dataclass(frozen=True)
class ECEBinResult:

    bin_index: int
    lower_bound: float
    upper_bound: float
    right_closed: bool

    count: int
    positive_count: int

    probability_sum: float

    mean_probability: float
    positive_frequency: float

    absolute_gap: float
    weight: float
    contribution: float

    @property
    def defined(self) -> bool:
        return self.count > 0

    def to_dict(self) -> dict:

        return {
            "bin_index": self.bin_index,
            "lower_bound": self.lower_bound,
            "upper_bound": self.upper_bound,
            "right_closed": self.right_closed,
            "count": self.count,
            "positive_count": self.positive_count,
            "probability_sum": self.probability_sum,
            "mean_probability": (
                self.mean_probability
                if self.defined else None
            ),
            "positive_frequency": (
                self.positive_frequency
                if self.defined else None
            ),
            "absolute_gap": (
                self.absolute_gap
                if self.defined else None
            ),
            "weight": self.weight,
            "contribution": self.contribution,
            "defined": self.defined,
        }


@dataclass(frozen=True)
class ECEResult:

    score: float

    total_samples: int
    valid_samples: int
    ignored_samples: int

    positive_support: int
    negative_support: int

    bins: tuple[ECEBinResult, ...]

    @property
    def defined(self) -> bool:
        return self.valid_samples > 0

    @property
    def n_bins(self) -> int:
        return len(self.bins)

    @property
    def nonempty_bins(self) -> int:
        return sum(
            item.defined
            for item in self.bins
        )

    @property
    def empty_bins(self) -> int:
        return self.n_bins - self.nonempty_bins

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
            "ece": (
                self.score
                if self.defined else None
            ),
            "total_samples": self.total_samples,
            "valid_samples": self.valid_samples,
            "ignored_samples": self.ignored_samples,
            "positive_support": self.positive_support,
            "negative_support": self.negative_support,
            "prevalence": (
                self.prevalence
                if self.defined else None
            ),
            "n_bins": self.n_bins,
            "nonempty_bins": self.nonempty_bins,
            "empty_bins": self.empty_bins,
            "defined": self.defined,
            "undefined_reason": self.undefined_reason,
            "bins": [
                item.to_dict()
                for item in self.bins
            ],
        }


def compute_binary_ece(
    targets: np.ndarray,
    probabilities: np.ndarray,
    evaluation_mask: np.ndarray,
) -> ECEResult:

    try:

        y, p = validate_binary_calibration_inputs(
            targets,
            probabilities,
            evaluation_mask
        )

    except BrierScoreError as error:

        raise ECEError(str(error)) from error

    total = int(targets.size)
    valid = int(y.size)

    positive = int(
        np.count_nonzero(y == 1.0)
    )

    edges = ece_bin_edges()

    indices = np.searchsorted(
        edges[1:-1],
        p,
        side="right"
    )

    counts = np.bincount(
        indices,
        minlength=N_BINS
    )

    probability_sums = np.bincount(
        indices,
        weights=p,
        minlength=N_BINS
    )

    positive_counts = np.bincount(
        indices[y == 1.0],
        minlength=N_BINS
    )

    bins = []

    for index in range(N_BINS):

        count = int(counts[index])

        positive_count = int(
            positive_counts[index]
        )

        probability_sum = float(
            probability_sums[index]
        )

        if count > 0:

            mean_probability = (
                probability_sum / count
            )

            positive_frequency = (
                positive_count / count
            )

            absolute_gap = abs(
                mean_probability -
                positive_frequency
            )

            weight = count / valid

            contribution = (
                weight * absolute_gap
            )

        else:

            mean_probability = math.nan
            positive_frequency = math.nan
            absolute_gap = math.nan

            weight = 0.0
            contribution = 0.0

        bins.append(
            ECEBinResult(
                bin_index=index,
                lower_bound=float(edges[index]),
                upper_bound=float(edges[index + 1]),
                right_closed=(index == N_BINS - 1),
                count=count,
                positive_count=positive_count,
                probability_sum=probability_sum,
                mean_probability=mean_probability,
                positive_frequency=positive_frequency,
                absolute_gap=absolute_gap,
                weight=weight,
                contribution=contribution,
            )
        )

    score = (
        math.fsum(
            item.contribution
            for item in bins
        )
        if valid > 0
        else math.nan
    )

    return ECEResult(
        score=score,
        total_samples=total,
        valid_samples=valid,
        ignored_samples=total - valid,
        positive_support=positive,
        negative_support=valid - positive,
        bins=tuple(bins),
    )
