from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .confidence_intervals import (
    ConfidenceIntervalResult,
    compute_percentile_interval,
)

from .metric_vector import METRIC_POSITIONS


N_REPLICATES = 2000
N_METRICS = 88
MINIMUM_VALID_REPLICATES = 1900


class BootstrapIntervalsError(ValueError):
    pass


@dataclass(frozen=True)
class BootstrapMetricInterval:

    position: int
    aggregation: str
    metric_name: str
    class_name: str | None
    interval: ConfidenceIntervalResult

    @property
    def defined(self):

        return self.interval.defined

    def to_dict(self):

        return {
            "position": self.position,
            "aggregation": self.aggregation,
            "metric_name": self.metric_name,
            "class_name": self.class_name,
            "interval": self.interval.to_dict(),
        }


@dataclass(frozen=True)
class BootstrapIntervalsResult:

    intervals: tuple[BootstrapMetricInterval, ...]

    @property
    def metric_count(self):

        return len(self.intervals)

    @property
    def defined_count(self):

        return sum(
            item.defined
            for item in self.intervals
        )

    @property
    def undefined_count(self):

        return self.metric_count - self.defined_count

    @property
    def confidence_level(self):

        return 0.95

    @property
    def n_replicates(self):

        return N_REPLICATES

    def get_position(self, position):

        if (
            isinstance(position, (bool, np.bool_))
            or not isinstance(position, (int, np.integer))
            or not 0 <= position < N_METRICS
        ):

            raise BootstrapIntervalsError(
                "Invalid metric position."
            )

        return self.intervals[int(position)]

    def get_metric(
        self,
        aggregation,
        metric_name,
        class_name=None,
    ):

        matches = [
            item
            for item in self.intervals
            if item.aggregation == aggregation
            and item.metric_name == metric_name
            and item.class_name == class_name
        ]

        if len(matches) != 1:

            raise BootstrapIntervalsError(
                "Unknown or ambiguous metric identity."
            )

        return matches[0]

    def to_dict(self):

        return {
            "schema": "bootstrap_intervals_v1",
            "method": "percentile",
            "confidence_level": self.confidence_level,
            "n_replicates": self.n_replicates,
            "minimum_valid_replicates": (
                MINIMUM_VALID_REPLICATES
            ),
            "metric_count": self.metric_count,
            "defined_count": self.defined_count,
            "undefined_count": self.undefined_count,
            "intervals": [
                item.to_dict()
                for item in self.intervals
            ],
        }


def _validate_array(value, shape, name):

    if not isinstance(value, np.ndarray):

        raise BootstrapIntervalsError(
            f"{name} must be a NumPy array."
        )

    if value.shape != shape:

        raise BootstrapIntervalsError(
            f"{name} has incorrect shape."
        )

    if value.dtype != np.float64:

        raise BootstrapIntervalsError(
            f"{name} must have float64 dtype."
        )

    if np.isinf(value).any():

        raise BootstrapIntervalsError(
            f"{name} contains infinity."
        )


def _validate_positions():

    if len(METRIC_POSITIONS) != N_METRICS:

        raise BootstrapIntervalsError(
            "Incorrect metric registry size."
        )

    for index, position in enumerate(METRIC_POSITIONS):

        if position.index != index:

            raise BootstrapIntervalsError(
                "Incorrect metric registry ordering."
            )

        expected = (
            "per_class" if index < 66
            else "macro" if index < 77
            else "micro"
        )

        if position.aggregation != expected:

            raise BootstrapIntervalsError(
                "Incorrect aggregation ordering."
            )


def compute_bootstrap_intervals(
    point_estimates,
    replicate_metrics,
):

    _validate_positions()

    _validate_array(
        point_estimates,
        (N_METRICS,),
        "point_estimates",
    )

    _validate_array(
        replicate_metrics,
        (N_REPLICATES, N_METRICS),
        "replicate_metrics",
    )

    intervals = []

    for position in METRIC_POSITIONS:

        index = position.index

        point = float(point_estimates[index])

        column = replicate_metrics[:, index]

        result = compute_percentile_interval(
            point,
            column,
        )

        expected_valid = int(
            np.isfinite(column).sum()
        )

        if result.valid_replicates != expected_valid:

            raise BootstrapIntervalsError(
                "Valid replicate accounting mismatch."
            )

        if (
            result.minimum_required_replicates
            != MINIMUM_VALID_REPLICATES
        ):

            raise BootstrapIntervalsError(
                "Minimum valid replicate policy mismatch."
            )

        expected_defined = (
            math.isfinite(point)
            and expected_valid >= MINIMUM_VALID_REPLICATES
        )

        if result.defined != expected_defined:

            raise BootstrapIntervalsError(
                "Confidence interval validity mismatch."
            )

        intervals.append(
            BootstrapMetricInterval(
                position=index,
                aggregation=position.aggregation,
                metric_name=position.metric_name,
                class_name=(
                    position.class_name
                    if position.aggregation == "per_class"
                    else None
                ),
                interval=result,
            )
        )

    return BootstrapIntervalsResult(
        intervals=tuple(intervals),
    )


def integrate_bootstrap_intervals(bootstrap_result):

    if bootstrap_result.n_replicates != N_REPLICATES:

        raise BootstrapIntervalsError(
            "Research protocol requires 2000 replicates."
        )

    if bootstrap_result.seed != 42:

        raise BootstrapIntervalsError(
            "Research protocol requires seed 42."
        )

    result = compute_bootstrap_intervals(
        bootstrap_result.point_estimates,
        bootstrap_result.replicate_metrics,
    )

    for item in result.intervals:

        index = item.position

        if (
            item.interval.valid_replicates
            != bootstrap_result.valid_replicate_counts[index]
        ):

            raise BootstrapIntervalsError(
                "Engine valid count mismatch."
            )

        if (
            item.interval.undefined_replicates
            != bootstrap_result.undefined_replicate_counts[index]
        ):

            raise BootstrapIntervalsError(
                "Engine undefined count mismatch."
            )

    return result
