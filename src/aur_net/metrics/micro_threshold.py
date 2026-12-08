from __future__ import annotations

import math

from dataclasses import dataclass

import numpy as np

from .masked import (
    CLASSES,
    MaskedMetricsError,
    prepare_masked_multilabel,
)

from .threshold import (
    ConfusionCounts,
    metrics_from_counts,
)


METRICS = (
    "f1",
    "precision",
    "sensitivity",
    "specificity",
    "accuracy",
    "balanced_accuracy",
)


class MicroThresholdError(ValueError):
    pass


@dataclass(frozen=True)
class MicroThresholdResult:

    counts: ConfusionCounts

    thresholds: tuple[float, ...]

    sample_count: int

    f1: float

    precision: float

    sensitivity: float

    specificity: float

    accuracy: float

    balanced_accuracy: float

    @property
    def aggregation(self):

        return "micro"

    @property
    def classes(self):

        return tuple(CLASSES)

    @property
    def total_label_positions(self):

        return self.counts.total_samples

    @property
    def valid_support(self):

        return self.counts.valid_samples

    @property
    def ignored_support(self):

        return self.counts.ignored_samples

    @property
    def positive_support(self):

        return self.counts.positive_support

    @property
    def negative_support(self):

        return self.counts.negative_support

    @property
    def prevalence(self):

        return (
            self.positive_support
            / self.valid_support
            if self.valid_support
            else math.nan
        )

    @property
    def undefined_metrics(self):

        return tuple(
            name
            for name in METRICS
            if not math.isfinite(
                getattr(self, name)
            )
        )

    @property
    def confusion_matrix(self):

        return np.array(
            [
                [self.counts.tn, self.counts.fp],
                [self.counts.fn, self.counts.tp],
            ],
            dtype=np.int64,
        )

    def to_dict(self):

        metrics = {}

        for name in METRICS:

            value = getattr(self, name)

            metrics[name] = (
                value
                if math.isfinite(value)
                else None
            )

        return {
            "aggregation": self.aggregation,
            "classes": list(self.classes),
            "thresholds": list(self.thresholds),
            "sample_count": self.sample_count,
            "total_label_positions":
                self.total_label_positions,
            "valid_support": self.valid_support,
            "ignored_support": self.ignored_support,
            "positive_support": self.positive_support,
            "negative_support": self.negative_support,
            "prevalence": (
                self.prevalence
                if math.isfinite(self.prevalence)
                else None
            ),
            "confusion_counts": {
                "tp": self.counts.tp,
                "tn": self.counts.tn,
                "fp": self.counts.fp,
                "fn": self.counts.fn,
            },
            "confusion_matrix":
                self.confusion_matrix.tolist(),
            "metrics": metrics,
            "undefined_metrics":
                list(self.undefined_metrics),
        }


def compute_micro_threshold_metrics(
    targets,
    probabilities,
    evaluation_mask,
    thresholds=0.5,
):

    try:

        data = prepare_masked_multilabel(
            targets,
            probabilities,
            evaluation_mask,
            thresholds=thresholds,
        )

    except MaskedMetricsError as error:

        raise MicroThresholdError(
            str(error)
        ) from error

    decisions = (
        data.probabilities
        >= data.thresholds[None, :]
    )

    y = data.targets[
        data.evaluation_mask
    ].astype(bool)

    predicted = decisions[
        data.evaluation_mask
    ]

    tp = int(
        np.count_nonzero(y & predicted)
    )

    tn = int(
        np.count_nonzero(~y & ~predicted)
    )

    fp = int(
        np.count_nonzero(~y & predicted)
    )

    fn = int(
        np.count_nonzero(y & ~predicted)
    )

    counts = ConfusionCounts(
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
        total_samples=data.total_label_positions,
    )

    # Only the confusion counts are used here.
    # The default threshold metadata returned by
    # metrics_from_counts is not propagated.

    result = metrics_from_counts(counts)

    return MicroThresholdResult(
        counts=counts,
        thresholds=tuple(
            float(value)
            for value in data.thresholds
        ),
        sample_count=data.sample_count,
        f1=float(result.f1),
        precision=float(result.precision),
        sensitivity=float(result.sensitivity),
        specificity=float(result.specificity),
        accuracy=float(result.accuracy),
        balanced_accuracy=float(
            result.balanced_accuracy
        ),
    )
