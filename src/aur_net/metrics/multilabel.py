"""Integrated masked multi-label evaluation for AUR-Net."""

from dataclasses import dataclass
import math

import numpy as np

from .masked import (
    CLASSES,
    NUM_CLASSES,
    ClassSupport,
    MaskedMetricsError,
    prepare_masked_multilabel
)

from .ranking import (
    compute_ranking_metrics
)

from .threshold import (
    compute_multilabel_threshold_metrics
)


METRICS = (
    "auroc",
    "average_precision",
    "f1",
    "precision",
    "sensitivity",
    "specificity",
    "accuracy",
    "balanced_accuracy"
)


class MultilabelMetricsError(MaskedMetricsError):
    """Raised when integrated evaluation is inconsistent."""


def _json_float(value):
    value = float(value)

    if math.isnan(value):
        return None

    if not math.isfinite(value):
        raise MultilabelMetricsError(
            "Unexpected infinite metric value"
        )

    return value


@dataclass(frozen=True)
class PerClassMetricsResult:

    class_name: str
    class_index: int
    support: ClassSupport
    threshold: float

    auroc: float
    average_precision: float

    f1: float
    precision: float
    sensitivity: float
    specificity: float
    accuracy: float
    balanced_accuracy: float

    tp: int
    tn: int
    fp: int
    fn: int

    ranking_defined: bool
    ranking_undefined_reason: str | None

    @property
    def confusion_matrix(self):
        return np.array(
            [
                [self.tn, self.fp],
                [self.fn, self.tp]
            ],
            dtype=np.int64
        )

    @property
    def undefined_metrics(self):
        return tuple(
            name
            for name in METRICS
            if math.isnan(
                getattr(self, name)
            )
        )

    def to_dict(self):
        return {
            "class_name": self.class_name,
            "class_index": self.class_index,
            "support": self.support.to_dict(),
            "threshold": float(self.threshold),

            "metrics": {
                name: _json_float(
                    getattr(self, name)
                )
                for name in METRICS
            },

            "confusion_counts": {
                "tp": self.tp,
                "tn": self.tn,
                "fp": self.fp,
                "fn": self.fn
            },

            "confusion_matrix":
                self.confusion_matrix.tolist(),

            "ranking_defined":
                self.ranking_defined,

            "ranking_undefined_reason":
                self.ranking_undefined_reason,

            "undefined_metrics":
                list(self.undefined_metrics)
        }


@dataclass(frozen=True)
class MaskedMultilabelMetricsResult:

    sample_count: int
    total_label_positions: int
    valid_label_positions: int
    ignored_label_positions: int

    per_class: tuple[PerClassMetricsResult, ...]

    @property
    def classes(self):
        return tuple(
            result.class_name
            for result in self.per_class
        )

    @property
    def metric_names(self):
        return METRICS

    @property
    def thresholds(self):
        return tuple(
            result.threshold
            for result in self.per_class
        )

    def get_class(self, class_name):
        if (
            not isinstance(class_name, str)
            or class_name not in CLASSES
        ):
            raise MultilabelMetricsError(
                f"Unknown disease class: {class_name!r}"
            )

        return self.per_class[
            CLASSES.index(class_name)
        ]

    def metric_matrix(self):
        return np.array([
            [
                getattr(result, name)
                for name in METRICS
            ]
            for result in self.per_class
        ], dtype=np.float64)

    def to_dict(self):
        return {
            "sample_count":
                self.sample_count,

            "total_label_positions":
                self.total_label_positions,

            "valid_label_positions":
                self.valid_label_positions,

            "ignored_label_positions":
                self.ignored_label_positions,

            "classes":
                list(self.classes),

            "metric_names":
                list(self.metric_names),

            "thresholds":
                list(self.thresholds),

            "per_class": {
                result.class_name:
                    result.to_dict()
                for result in self.per_class
            }
        }


def _verify_support(
    class_data,
    ranking,
    threshold
):
    support = class_data.support
    counts = threshold.counts

    if ranking.class_name != class_data.class_name:
        raise MultilabelMetricsError(
            "Ranking disease order mismatch"
        )

    expected = (
        support.valid_samples,
        support.positive_support,
        support.negative_support,
        support.ignored_samples
    )

    ranking_support = (
        ranking.valid_support,
        ranking.positive_support,
        ranking.negative_support,
        ranking.ignored_support
    )

    threshold_support = (
        counts.valid_samples,
        counts.positive_support,
        counts.negative_support,
        counts.ignored_samples
    )

    if not (
        expected
        == ranking_support
        == threshold_support
    ):
        raise MultilabelMetricsError(
            "Support mismatch for "
            + class_data.class_name
        )

    if counts.total_samples != support.total_samples:
        raise MultilabelMetricsError(
            "Total sample count mismatch"
        )

    if counts.tp + counts.fn != support.positive_support:
        raise MultilabelMetricsError(
            "Positive confusion count mismatch"
        )

    if counts.tn + counts.fp != support.negative_support:
        raise MultilabelMetricsError(
            "Negative confusion count mismatch"
        )

    if threshold.threshold != class_data.threshold:
        raise MultilabelMetricsError(
            "Threshold mismatch"
        )

    for prevalence in (
        ranking.prevalence,
        counts.prevalence
    ):
        expected_prevalence = support.prevalence

        if math.isnan(expected_prevalence):
            if not math.isnan(prevalence):
                raise MultilabelMetricsError(
                    "Undefined prevalence mismatch"
                )
        elif not math.isclose(
            prevalence,
            expected_prevalence,
            rel_tol=1e-10,
            abs_tol=1e-12
        ):
            raise MultilabelMetricsError(
                "Prevalence mismatch"
            )


def compute_masked_multilabel_metrics(
    targets,
    probabilities,
    evaluation_mask,
    thresholds=0.5
):
    """Compute eight metrics for each of six disease classes.

    All probabilities are validated globally.
    Only explicitly active targets contribute to metrics.

    Thresholds are supplied by the caller.
    This function does not fit thresholds, calibrate
    probabilities or perform macro/micro aggregation.
    """

    prepared = prepare_masked_multilabel(
        targets,
        probabilities,
        evaluation_mask,
        thresholds
    )

    ranking_results = tuple(
        compute_ranking_metrics(
            prepared.probabilities,
            prepared.targets,
            prepared.evaluation_mask
        )
    )

    threshold_results = (
        compute_multilabel_threshold_metrics(
            prepared.targets,
            prepared.probabilities,
            prepared.evaluation_mask,
            prepared.thresholds
        )
    )

    if len(ranking_results) != NUM_CLASSES:
        raise MultilabelMetricsError(
            "Unexpected ranking result count"
        )

    if tuple(threshold_results) != CLASSES:
        raise MultilabelMetricsError(
            "Unexpected threshold class order"
        )

    results = []

    for c, class_data in enumerate(
        prepared.iter_classes()
    ):
        ranking = ranking_results[c]

        threshold = threshold_results[
            class_data.class_name
        ]

        _verify_support(
            class_data,
            ranking,
            threshold
        )

        counts = threshold.counts

        result = PerClassMetricsResult(
            class_name=class_data.class_name,
            class_index=c,
            support=class_data.support,
            threshold=class_data.threshold,

            auroc=float(ranking.auroc),

            average_precision=float(
                ranking.average_precision
            ),

            f1=float(threshold.f1),
            precision=float(threshold.precision),
            sensitivity=float(threshold.sensitivity),
            specificity=float(threshold.specificity),
            accuracy=float(threshold.accuracy),

            balanced_accuracy=float(
                threshold.balanced_accuracy
            ),

            tp=int(counts.tp),
            tn=int(counts.tn),
            fp=int(counts.fp),
            fn=int(counts.fn),

            ranking_defined=bool(
                ranking.defined
            ),

            ranking_undefined_reason=(
                ranking.undefined_reason
            )
        )

        for name in METRICS:
            value = getattr(result, name)

            if not (
                math.isnan(value)
                or (
                    math.isfinite(value)
                    and 0.0 <= value <= 1.0
                )
            ):
                raise MultilabelMetricsError(
                    f"Invalid metric {name}"
                )

        results.append(result)

    valid_total = sum(
        item.support.valid_samples
        for item in results
    )

    ignored_total = sum(
        item.support.ignored_samples
        for item in results
    )

    if (
        valid_total != prepared.valid_label_positions
        or ignored_total != prepared.ignored_label_positions
    ):
        raise MultilabelMetricsError(
            "Global support mismatch"
        )

    return MaskedMultilabelMetricsResult(
        sample_count=prepared.sample_count,

        total_label_positions=(
            prepared.total_label_positions
        ),

        valid_label_positions=valid_total,
        ignored_label_positions=ignored_total,

        per_class=tuple(results)
    )
