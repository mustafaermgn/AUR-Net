from dataclasses import dataclass
from fractions import Fraction

import math
import numpy as np

from aur_net.metrics.threshold import (
    compute_binary_threshold_metrics
)


GRID_CENTS = tuple(range(1, 100))

DEFAULT_THRESHOLD = 0.5

MIN_POSITIVE_SUPPORT = 10
MIN_NEGATIVE_SUPPORT = 10


class ThresholdSearchError(ValueError):
    pass


def _json_number(value):

    value = float(value)

    return value if math.isfinite(value) else None


def threshold_grid():

    result = np.asarray(
        GRID_CENTS,
        dtype=np.float64
    ) / 100.0

    result.setflags(write=False)

    return result


def validate_binary_search_inputs(
    targets,
    probabilities,
    evaluation_mask
):

    arrays = {

        "targets": targets,

        "probabilities": probabilities,

        "evaluation_mask": evaluation_mask
    }

    for name, array in arrays.items():

        if not isinstance(array, np.ndarray):

            raise ThresholdSearchError(
                f"{name} must be a numpy array."
            )

        if array.ndim != 1:

            raise ThresholdSearchError(
                f"{name} must be one-dimensional."
            )

    if not (
        targets.shape
        == probabilities.shape
        == evaluation_mask.shape
    ):

        raise ThresholdSearchError(
            "Input shapes must match."
        )

    if targets.dtype.kind not in "biuf":

        raise ThresholdSearchError(
            "Targets must be real numeric or boolean."
        )

    if probabilities.dtype.kind != "f":

        raise ThresholdSearchError(
            "Probabilities must be floating point."
        )

    if evaluation_mask.dtype != np.bool_:

        raise ThresholdSearchError(
            "Evaluation mask must be boolean."
        )

    if not np.isfinite(probabilities).all():

        raise ThresholdSearchError(
            "All probabilities must be finite."
        )

    if np.any(
        (probabilities < 0)
        | (probabilities > 1)
    ):

        raise ThresholdSearchError(
            "Probabilities must be in [0, 1]."
        )

    active_targets = targets[evaluation_mask]

    if not np.isin(
        active_targets,
        [0, 1]
    ).all():

        raise ThresholdSearchError(
            "Active targets must be binary."
        )


@dataclass(frozen=True)
class ThresholdCandidate:

    threshold_cents: int

    tp: int
    tn: int
    fp: int
    fn: int

    @property
    def threshold(self):

        return self.threshold_cents / 100.0

    @property
    def exact_f1(self):

        denominator = (
            2 * self.tp
            + self.fp
            + self.fn
        )

        if denominator == 0:
            return None

        return Fraction(
            2 * self.tp,
            denominator
        )

    @property
    def f1(self):

        score = self.exact_f1

        if score is None:
            return math.nan

        return float(score)

    def to_dict(self):

        return {

            "threshold_cents":
                self.threshold_cents,

            "threshold":
                self.threshold,

            "tp": self.tp,

            "tn": self.tn,

            "fp": self.fp,

            "fn": self.fn,

            "f1": _json_number(self.f1)
        }


@dataclass(frozen=True)
class ThresholdSearchResult:

    threshold: float

    optimized: bool

    fallback_reason: str | None

    total_samples: int

    valid_samples: int

    ignored_samples: int

    positive_support: int

    negative_support: int

    default_f1: float

    selected_f1: float

    candidates: tuple

    @property
    def candidate_count(self):

        return len(self.candidates)

    @property
    def f1_improvement(self):

        if not (

            math.isfinite(self.default_f1)

            and

            math.isfinite(self.selected_f1)
        ):

            return math.nan

        return (
            self.selected_f1
            - self.default_f1
        )

    def to_dict(self):

        return {

            "threshold":
                self.threshold,

            "optimized":
                self.optimized,

            "fallback_reason":
                self.fallback_reason,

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

            "default_f1":
                _json_number(self.default_f1),

            "selected_f1":
                _json_number(self.selected_f1),

            "f1_improvement":
                _json_number(self.f1_improvement),

            "candidate_count":
                self.candidate_count,

            "candidates": [

                candidate.to_dict()

                for candidate in self.candidates
            ]
        }


def _make_candidate(
    targets,
    probabilities,
    evaluation_mask,
    cents
):

    result = compute_binary_threshold_metrics(

        targets,

        probabilities,

        evaluation_mask,

        cents / 100.0
    )

    counts = result.counts

    return ThresholdCandidate(

        threshold_cents=cents,

        tp=counts.tp,

        tn=counts.tn,

        fp=counts.fp,

        fn=counts.fn
    )


def select_best_candidate(candidates):

    defined = [

        candidate

        for candidate in candidates

        if candidate.exact_f1 is not None
    ]

    if not defined:
        return None

    return max(

        defined,

        key=lambda candidate: (

            candidate.exact_f1,

            -abs(
                candidate.threshold_cents - 50
            ),

            -candidate.threshold_cents
        )
    )


def search_binary_threshold(
    targets,
    probabilities,
    evaluation_mask
):

    validate_binary_search_inputs(

        targets,

        probabilities,

        evaluation_mask
    )

    total = int(targets.size)

    active = targets[evaluation_mask]

    valid = int(active.size)

    positive = int(
        np.count_nonzero(active == 1)
    )

    negative = int(
        np.count_nonzero(active == 0)
    )

    default = _make_candidate(

        targets,

        probabilities,

        evaluation_mask,

        50
    )

    def fallback(reason, candidates=()):

        return ThresholdSearchResult(

            threshold=DEFAULT_THRESHOLD,

            optimized=False,

            fallback_reason=reason,

            total_samples=total,

            valid_samples=valid,

            ignored_samples=total - valid,

            positive_support=positive,

            negative_support=negative,

            default_f1=default.f1,

            selected_f1=default.f1,

            candidates=tuple(candidates)
        )

    if positive < MIN_POSITIVE_SUPPORT:

        return fallback(
            "insufficient_positive_support"
        )

    if negative < MIN_NEGATIVE_SUPPORT:

        return fallback(
            "insufficient_negative_support"
        )

    candidates = tuple(

        default if cents == 50 else

        _make_candidate(

            targets,

            probabilities,

            evaluation_mask,

            cents
        )

        for cents in GRID_CENTS
    )

    best = select_best_candidate(candidates)

    if best is None:

        return fallback(

            "no_defined_candidate",

            candidates
        )

    return ThresholdSearchResult(

        threshold=best.threshold,

        optimized=True,

        fallback_reason=None,

        total_samples=total,

        valid_samples=valid,

        ignored_samples=total - valid,

        positive_support=positive,

        negative_support=negative,

        default_f1=default.f1,

        selected_f1=best.f1,

        candidates=candidates
    )
