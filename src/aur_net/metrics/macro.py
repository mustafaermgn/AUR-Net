from __future__ import annotations

import math

from dataclasses import dataclass
from collections.abc import Mapping

import numpy as np


CLASSES = (
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Pneumonia",
    "Pneumothorax",
    "Pleural Effusion",
)

METRICS = (
    "auroc",
    "average_precision",
    "f1",
    "precision",
    "sensitivity",
    "specificity",
    "accuracy",
    "balanced_accuracy",
    "brier_score",
    "ece",
    "nll",
)

NUM_CLASSES = len(CLASSES)


class MacroMetricsError(ValueError):
    pass


def _validate_metric_name(metric_name):

    if metric_name not in METRICS:

        raise MacroMetricsError(
            f"Unsupported metric: {metric_name}"
        )


def _normalize_values(metric_name, values):

    _validate_metric_name(metric_name)

    if not isinstance(values, np.ndarray):

        raise MacroMetricsError(
            "Metric values must be a numpy array"
        )

    if values.shape != (NUM_CLASSES,):

        raise MacroMetricsError(
            "Expected exactly six class values"
        )

    if values.dtype.kind not in "fiu":

        raise MacroMetricsError(
            "Metric values must be real numeric values"
        )

    result = np.array(
        values,
        dtype=np.float64,
        copy=True,
    )

    if np.isinf(result).any():

        raise MacroMetricsError(
            "Infinite metric values are invalid"
        )

    defined = result[~np.isnan(result)]

    if np.any(defined < 0.0):

        raise MacroMetricsError(
            "Negative metric values are invalid"
        )

    if metric_name != "nll":

        if np.any(defined > 1.0):

            raise MacroMetricsError(
                "Metric values must be in [0, 1]"
            )

    result.setflags(write=False)

    return result


@dataclass(frozen=True)
class MacroMetricResult:

    metric_name: str

    value: float

    class_values: tuple[float, ...]

    defined_classes: tuple[str, ...]

    undefined_classes: tuple[str, ...]

    @property
    def defined(self):

        return math.isfinite(self.value)

    @property
    def defined_class_count(self):

        return len(self.defined_classes)

    @property
    def undefined_class_count(self):

        return len(self.undefined_classes)

    @property
    def undefined_reason(self):

        return (
            None
            if self.defined
            else "no_defined_classes"
        )

    def to_dict(self):

        return {
            "metric_name": self.metric_name,
            "value": (
                self.value
                if self.defined
                else None
            ),
            "defined": self.defined,
            "defined_classes": list(
                self.defined_classes
            ),
            "undefined_classes": list(
                self.undefined_classes
            ),
            "defined_class_count":
                self.defined_class_count,
            "undefined_class_count":
                self.undefined_class_count,
            "undefined_reason":
                self.undefined_reason,
            "class_values": {
                name: (
                    value
                    if math.isfinite(value)
                    else None
                )
                for name, value in zip(
                    CLASSES,
                    self.class_values
                )
            },
        }


@dataclass(frozen=True)
class CommonSupportMacroResult:

    metric_name: str

    left_value: float

    right_value: float

    difference: float

    common_classes: tuple[str, ...]

    excluded_classes: tuple[str, ...]

    @property
    def defined(self):

        return bool(self.common_classes)

    @property
    def common_class_count(self):

        return len(self.common_classes)

    def to_dict(self):

        return {
            "metric_name": self.metric_name,
            "left_value": (
                self.left_value
                if self.defined
                else None
            ),
            "right_value": (
                self.right_value
                if self.defined
                else None
            ),
            "difference": (
                self.difference
                if self.defined
                else None
            ),
            "difference_direction":
                "left_minus_right",
            "defined": self.defined,
            "common_classes": list(
                self.common_classes
            ),
            "excluded_classes": list(
                self.excluded_classes
            ),
            "common_class_count":
                self.common_class_count,
        }


def compute_macro_metric(
    metric_name,
    values,
):

    values = _normalize_values(
        metric_name,
        values
    )

    valid = ~np.isnan(values)

    defined_classes = tuple(
        name
        for name, active in zip(
            CLASSES, valid
        )
        if active
    )

    undefined_classes = tuple(
        name
        for name, active in zip(
            CLASSES, valid
        )
        if not active
    )

    count = len(defined_classes)

    value = (
        math.fsum(
            float(v) / count
            for v in values[valid]
        )
        if count
        else math.nan
    )

    return MacroMetricResult(
        metric_name=metric_name,
        value=value,
        class_values=tuple(
            float(v) for v in values
        ),
        defined_classes=defined_classes,
        undefined_classes=undefined_classes,
    )


def compute_macro_metrics(
    metric_values,
):

    if not isinstance(
        metric_values, Mapping
    ):

        raise MacroMetricsError(
            "Expected a metric mapping"
        )

    if not metric_values:

        raise MacroMetricsError(
            "Metric mapping must not be empty"
        )

    for name in metric_values:

        _validate_metric_name(name)

    return {
        name: compute_macro_metric(
            name,
            metric_values[name]
        )
        for name in METRICS
        if name in metric_values
    }


def compare_common_support_macro(
    metric_name,
    left_values,
    right_values,
):

    left = _normalize_values(
        metric_name,
        left_values
    )

    right = _normalize_values(
        metric_name,
        right_values
    )

    common = (
        ~np.isnan(left)
        & ~np.isnan(right)
    )

    common_classes = tuple(
        name
        for name, active in zip(
            CLASSES, common
        )
        if active
    )

    excluded_classes = tuple(
        name
        for name, active in zip(
            CLASSES, common
        )
        if not active
    )

    count = len(common_classes)

    if count:

        left_value = math.fsum(
            float(v) / count
            for v in left[common]
        )

        right_value = math.fsum(
            float(v) / count
            for v in right[common]
        )

        difference = (
            left_value - right_value
        )

    else:

        left_value = math.nan
        right_value = math.nan
        difference = math.nan

    return CommonSupportMacroResult(
        metric_name=metric_name,
        left_value=left_value,
        right_value=right_value,
        difference=difference,
        common_classes=common_classes,
        excluded_classes=excluded_classes,
    )
