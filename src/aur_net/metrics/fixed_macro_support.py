from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .metric_vector import (
    CLASSES,
    METRICS,
    NUM_CLASSES,
    NUM_METRICS,
    PER_CLASS_SIZE,
    MACRO_OFFSET,
    MICRO_OFFSET,
    extract_metric_vector,
    extract_macro_support,
    validate_metric_vector,
)


class FixedMacroSupportError(ValueError):
    pass


def validate_support(support):

    if not isinstance(support, np.ndarray):
        raise FixedMacroSupportError(
            "Expected numpy support array"
        )

    if support.shape != (
        NUM_CLASSES,
        NUM_METRICS,
    ):
        raise FixedMacroSupportError(
            "Expected support shape (6, 11)"
        )

    if support.dtype != np.dtype(np.bool_):
        raise FixedMacroSupportError(
            "Support must use boolean dtype"
        )

    result = np.array(
        support,
        dtype=np.bool_,
        copy=True,
        order="C",
    )

    result.setflags(write=False)

    return result


@dataclass(frozen=True)
class FixedMacroSupport:

    support_rows: tuple[tuple[bool, ...], ...]

    def __post_init__(self):

        if not isinstance(self.support_rows, tuple):
            raise FixedMacroSupportError(
                "Support rows must be a tuple"
            )

        if len(self.support_rows) != NUM_CLASSES:
            raise FixedMacroSupportError(
                "Expected six support rows"
            )

        for row in self.support_rows:

            if (
                not isinstance(row, tuple)
                or len(row) != NUM_METRICS
            ):
                raise FixedMacroSupportError(
                    "Invalid support row"
                )

            if any(type(value) is not bool for value in row):
                raise FixedMacroSupportError(
                    "Support entries must be boolean"
                )

    @property
    def support(self):

        return validate_support(
            np.asarray(
                self.support_rows,
                dtype=np.bool_,
            )
        )

    def classes_for(self, metric_name):

        if metric_name not in METRICS:
            raise FixedMacroSupportError(
                "Unknown metric"
            )

        j = METRICS.index(metric_name)

        return tuple(
            disease
            for i, disease in enumerate(CLASSES)
            if self.support_rows[i][j]
        )

    def to_dict(self):

        return {
            "policy": "fixed_original_defined_classes",
            "classes": list(CLASSES),
            "metrics": list(METRICS),
            "defined_classes": {
                name: list(self.classes_for(name))
                for name in METRICS
            },
            "defined_class_counts": {
                name: len(self.classes_for(name))
                for name in METRICS
            },
        }


def build_fixed_macro_support(original_result):

    support = extract_macro_support(
        original_result
    )

    return FixedMacroSupport(
        support_rows=tuple(
            tuple(bool(value) for value in row)
            for row in support
        )
    )


def compute_fixed_macro_values(
    metric_vector,
    fixed_support,
):

    if not isinstance(
        fixed_support,
        FixedMacroSupport,
    ):
        raise FixedMacroSupportError(
            "Expected FixedMacroSupport"
        )

    vector = validate_metric_vector(
        metric_vector
    )

    matrix = vector[:PER_CLASS_SIZE].reshape(
        NUM_CLASSES,
        NUM_METRICS,
    )

    support = fixed_support.support

    values = np.full(
        NUM_METRICS,
        np.nan,
        dtype=np.float64,
    )

    for j in range(NUM_METRICS):

        selected = matrix[support[:, j], j]

        if selected.size == 0:
            continue

        if not np.isfinite(selected).all():
            continue

        count = int(selected.size)

        values[j] = math.fsum(
            float(value) / count
            for value in selected
        )

    values.setflags(write=False)

    return values


def apply_fixed_macro_support(
    metric_vector,
    fixed_support,
):

    original = validate_metric_vector(
        metric_vector
    )

    fixed_values = compute_fixed_macro_values(
        original,
        fixed_support,
    )

    result = original.copy()

    result[MACRO_OFFSET:MICRO_OFFSET] = (
        fixed_values
    )

    return validate_metric_vector(result)


def extract_fixed_metric_vector(
    replicate_result,
    fixed_support,
):

    vector = extract_metric_vector(
        replicate_result
    )

    return apply_fixed_macro_support(
        vector,
        fixed_support,
    )
