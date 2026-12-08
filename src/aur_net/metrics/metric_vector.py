from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .macro import CLASSES, METRICS
from .unified import UnifiedMetricsResult


NUM_CLASSES = len(CLASSES)
NUM_METRICS = len(METRICS)

PER_CLASS_SIZE = NUM_CLASSES * NUM_METRICS
MACRO_OFFSET = PER_CLASS_SIZE
MICRO_OFFSET = MACRO_OFFSET + NUM_METRICS
VECTOR_SIZE = MICRO_OFFSET + NUM_METRICS


class MetricVectorError(ValueError):
    pass


@dataclass(frozen=True)
class MetricPosition:

    index: int
    aggregation: str
    metric_name: str
    class_name: str | None = None

    @property
    def key(self):

        if self.aggregation == "per_class":

            return (
                f"per_class/{self.class_name}/"
                f"{self.metric_name}"
            )

        return (
            f"{self.aggregation}/"
            f"{self.metric_name}"
        )

    def to_dict(self):

        return {
            "index": self.index,
            "aggregation": self.aggregation,
            "metric_name": self.metric_name,
            "class_name": self.class_name,
            "key": self.key,
        }


def _build_positions():

    positions = []

    for class_name in CLASSES:

        for metric_name in METRICS:

            positions.append(
                MetricPosition(
                    index=len(positions),
                    aggregation="per_class",
                    metric_name=metric_name,
                    class_name=class_name,
                )
            )

    for aggregation in ("macro", "micro"):

        for metric_name in METRICS:

            positions.append(
                MetricPosition(
                    index=len(positions),
                    aggregation=aggregation,
                    metric_name=metric_name,
                )
            )

    return tuple(positions)


METRIC_POSITIONS = _build_positions()


def metric_position(
    aggregation,
    metric_name,
    class_name=None,
):

    if aggregation not in (
        "per_class",
        "macro",
        "micro",
    ):

        raise MetricVectorError(
            "Unknown aggregation"
        )

    if metric_name not in METRICS:

        raise MetricVectorError(
            "Unknown metric"
        )

    if aggregation == "per_class":

        if class_name not in CLASSES:

            raise MetricVectorError(
                "A valid disease class is required"
            )

        return (
            CLASSES.index(class_name)
            * NUM_METRICS
            + METRICS.index(metric_name)
        )

    if class_name is not None:

        raise MetricVectorError(
            "Aggregate metrics cannot have a class name"
        )

    offset = (
        MACRO_OFFSET
        if aggregation == "macro"
        else MICRO_OFFSET
    )

    return offset + METRICS.index(metric_name)


def validate_metric_vector(values):

    if not isinstance(values, np.ndarray):

        raise MetricVectorError(
            "Expected a numpy array"
        )

    if values.shape != (VECTOR_SIZE,):

        raise MetricVectorError(
            "Expected exactly 88 metric values"
        )

    if values.dtype != np.dtype(np.float64):

        raise MetricVectorError(
            "Metric vector must use float64"
        )

    if np.isinf(values).any():

        raise MetricVectorError(
            "Infinite metric values are invalid"
        )

    result = np.array(
        values,
        dtype=np.float64,
        copy=True,
        order="C",
    )

    for position in METRIC_POSITIONS:

        value = result[position.index]

        if np.isnan(value):
            continue

        if value < 0.0:

            raise MetricVectorError(
                f"Negative metric: {position.key}"
            )

        if (
            position.metric_name != "nll"
            and value > 1.0
        ):

            raise MetricVectorError(
                f"Metric exceeds one: {position.key}"
            )

    result.setflags(write=False)

    return result


def _validate_result(result):

    if not isinstance(
        result,
        UnifiedMetricsResult,
    ):

        raise MetricVectorError(
            "Expected UnifiedMetricsResult"
        )

    if tuple(result.classes) != CLASSES:

        raise MetricVectorError(
            "Disease class order mismatch"
        )

    if tuple(result.metric_names) != METRICS:

        raise MetricVectorError(
            "Metric order mismatch"
        )

    if len(result.per_class) != NUM_CLASSES:

        raise MetricVectorError(
            "Invalid per-class result count"
        )

    if tuple(
        item.class_name
        for item in result.per_class
    ) != CLASSES:

        raise MetricVectorError(
            "Per-class result order mismatch"
        )

    if tuple(
        item.class_index
        for item in result.per_class
    ) != tuple(range(NUM_CLASSES)):

        raise MetricVectorError(
            "Per-class index mismatch"
        )

    if tuple(
        item.metric_name
        for item in result.macro
    ) != METRICS:

        raise MetricVectorError(
            "Macro result order mismatch"
        )


def extract_metric_vector(result):

    _validate_result(result)

    matrix = result.metric_matrix()

    if matrix.shape != (
        NUM_CLASSES,
        NUM_METRICS,
    ):

        raise MetricVectorError(
            "Invalid metric matrix shape"
        )

    values = np.empty(
        VECTOR_SIZE,
        dtype=np.float64,
    )

    values[:PER_CLASS_SIZE] = matrix.reshape(-1)

    for metric_index, metric_name in enumerate(
        METRICS
    ):

        values[
            MACRO_OFFSET + metric_index
        ] = result.get_macro(metric_name).value

        values[
            MICRO_OFFSET + metric_index
        ] = result.micro.get_metric(metric_name)

    return validate_metric_vector(values)


def extract_macro_support(result):

    _validate_result(result)

    matrix = result.metric_matrix()

    support = np.isfinite(matrix)

    for metric_index, metric_name in enumerate(
        METRICS
    ):

        expected = tuple(
            class_name
            for class_index, class_name
            in enumerate(CLASSES)
            if support[class_index, metric_index]
        )

        actual = tuple(
            result.get_macro(
                metric_name
            ).defined_classes
        )

        if expected != actual:

            raise MetricVectorError(
                f"Macro support mismatch: {metric_name}"
            )

    support = np.array(
        support,
        dtype=np.bool_,
        copy=True,
        order="C",
    )

    support.setflags(write=False)

    return support


def metric_vector_to_dict(values):

    values = validate_metric_vector(values)

    return {
        position.key: (
            float(values[position.index])
            if math.isfinite(
                values[position.index]
            )
            else None
        )
        for position in METRIC_POSITIONS
    }
