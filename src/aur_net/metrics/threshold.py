from dataclasses import dataclass, asdict
import math
import numbers

import numpy as np


CLASSES = (
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Pneumonia",
    "Pneumothorax",
    "Pleural Effusion"
)


class ThresholdMetricsError(ValueError):
    pass


def _safe_divide(numerator, denominator):
    if denominator == 0:
        return math.nan

    return float(numerator / denominator)


def _json_float(value):
    value = float(value)

    if not math.isfinite(value):
        return None

    return value


def _validate_threshold(value):

    if isinstance(value, (bool, np.bool_)):
        raise ThresholdMetricsError(
            "Boolean threshold is not allowed."
        )

    if not isinstance(value, numbers.Real):
        raise ThresholdMetricsError(
            "Threshold must be a real scalar."
        )

    value = float(value)

    if not math.isfinite(value):
        raise ThresholdMetricsError(
            "Threshold must be finite."
        )

    if not 0.0 <= value <= 1.0:
        raise ThresholdMetricsError(
            "Threshold must be in [0, 1]."
        )

    return value


def _validate_thresholds(thresholds):

    if isinstance(thresholds, np.ndarray):

        if thresholds.shape != (6,):
            raise ThresholdMetricsError(
                "Threshold vector must have shape (6,)."
            )

        if thresholds.dtype.kind not in "iuf":
            raise ThresholdMetricsError(
                "Threshold vector must be real numeric."
            )

        return tuple(
            _validate_threshold(value)
            for value in thresholds
        )

    value = _validate_threshold(thresholds)

    return (value,) * 6


def _validate_arrays(
    targets,
    probabilities,
    evaluation_mask,
    ndim
):

    for name, value in (
        ("targets", targets),
        ("probabilities", probabilities),
        ("evaluation_mask", evaluation_mask)
    ):

        if not isinstance(value, np.ndarray):
            raise ThresholdMetricsError(
                f"{name} must be a NumPy array."
            )

        if value.ndim != ndim:
            raise ThresholdMetricsError(
                f"{name} must have {ndim} dimensions."
            )

    if not (
        targets.shape
        == probabilities.shape
        == evaluation_mask.shape
    ):
        raise ThresholdMetricsError(
            "Input shapes must match."
        )

    if ndim == 2 and targets.shape[1] != 6:
        raise ThresholdMetricsError(
            "Multilabel inputs must have shape (N, 6)."
        )

    if targets.dtype.kind not in "biuf":
        raise ThresholdMetricsError(
            "Targets must be real numeric or boolean."
        )

    if probabilities.dtype.kind != "f":
        raise ThresholdMetricsError(
            "Probabilities must have a floating dtype."
        )

    if evaluation_mask.dtype != np.dtype(bool):
        raise ThresholdMetricsError(
            "Evaluation mask must have boolean dtype."
        )


@dataclass(frozen=True)
class ConfusionCounts:

    tp: int
    tn: int
    fp: int
    fn: int
    total_samples: int

    def __post_init__(self):

        names = (
            "tp", "tn", "fp", "fn",
            "total_samples"
        )

        for name in names:

            value = getattr(self, name)

            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, numbers.Integral)
                or value < 0
                or value > np.iinfo(np.int64).max
            ):
                raise ThresholdMetricsError(
                    f"Invalid confusion count: {name}."
                )

            object.__setattr__(
                self,
                name,
                int(value)
            )

        if self.valid_samples > self.total_samples:
            raise ThresholdMetricsError(
                "Confusion counts exceed total samples."
            )

    @property
    def valid_samples(self):
        return self.tp + self.tn + self.fp + self.fn

    @property
    def ignored_samples(self):
        return self.total_samples - self.valid_samples

    @property
    def positive_support(self):
        return self.tp + self.fn

    @property
    def negative_support(self):
        return self.tn + self.fp

    @property
    def predicted_positive(self):
        return self.tp + self.fp

    @property
    def predicted_negative(self):
        return self.tn + self.fn

    @property
    def prevalence(self):
        return _safe_divide(
            self.positive_support,
            self.valid_samples
        )

    @property
    def matrix(self):
        return np.array(
            [
                [self.tn, self.fp],
                [self.fn, self.tp]
            ],
            dtype=np.int64
        )

    def to_dict(self):

        return {
            **asdict(self),
            "valid_samples": self.valid_samples,
            "ignored_samples": self.ignored_samples,
            "positive_support": self.positive_support,
            "negative_support": self.negative_support,
            "predicted_positive": self.predicted_positive,
            "predicted_negative": self.predicted_negative,
            "prevalence": _json_float(self.prevalence),
            "matrix": self.matrix.tolist()
        }


@dataclass(frozen=True)
class ThresholdMetricsResult:

    counts: ConfusionCounts
    threshold: float

    f1: float
    precision: float
    sensitivity: float
    specificity: float
    accuracy: float
    balanced_accuracy: float

    def to_dict(self):

        metrics = {
            name: _json_float(getattr(self, name))
            for name in (
                "f1",
                "precision",
                "sensitivity",
                "specificity",
                "accuracy",
                "balanced_accuracy"
            )
        }

        return {
            "threshold": float(self.threshold),
            **self.counts.to_dict(),
            **metrics,
            "undefined_metrics": [
                name
                for name, value in metrics.items()
                if value is None
            ]
        }


def compute_confusion_counts(
    targets,
    probabilities,
    evaluation_mask,
    threshold=0.5
):

    threshold = _validate_threshold(threshold)

    _validate_arrays(
        targets,
        probabilities,
        evaluation_mask,
        ndim=1
    )

    active_targets = targets[evaluation_mask]

    active_probabilities = probabilities[
        evaluation_mask
    ]

    if not np.all(
        (active_targets == 0)
        | (active_targets == 1)
    ):
        raise ThresholdMetricsError(
            "Active targets must be binary."
        )

    if not np.all(
        np.isfinite(active_probabilities)
    ):
        raise ThresholdMetricsError(
            "Active probabilities must be finite."
        )

    if np.any(
        (active_probabilities < 0)
        | (active_probabilities > 1)
    ):
        raise ThresholdMetricsError(
            "Active probabilities must be in [0, 1]."
        )

    active_probabilities = active_probabilities.astype(
        np.float64,
        copy=False
    )

    actual_positive = active_targets == 1

    predicted_positive = (
        active_probabilities >= threshold
    )

    tp = int(np.count_nonzero(
        actual_positive & predicted_positive
    ))

    tn = int(np.count_nonzero(
        ~actual_positive & ~predicted_positive
    ))

    fp = int(np.count_nonzero(
        ~actual_positive & predicted_positive
    ))

    fn = int(np.count_nonzero(
        actual_positive & ~predicted_positive
    ))

    return ConfusionCounts(
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
        total_samples=int(targets.size)
    )


def metrics_from_counts(
    counts,
    threshold=0.5
):

    if not isinstance(counts, ConfusionCounts):
        raise ThresholdMetricsError(
            "Expected ConfusionCounts."
        )

    threshold = _validate_threshold(threshold)

    tp = counts.tp
    tn = counts.tn
    fp = counts.fp
    fn = counts.fn

    sensitivity = _safe_divide(
        tp,
        tp + fn
    )

    specificity = _safe_divide(
        tn,
        tn + fp
    )

    precision = _safe_divide(
        tp,
        tp + fp
    )

    f1 = _safe_divide(
        2 * tp,
        2 * tp + fp + fn
    )

    accuracy = _safe_divide(
        tp + tn,
        counts.valid_samples
    )

    balanced_accuracy = (
        sensitivity + specificity
    ) / 2.0

    return ThresholdMetricsResult(
        counts=counts,
        threshold=threshold,
        f1=f1,
        precision=precision,
        sensitivity=sensitivity,
        specificity=specificity,
        accuracy=accuracy,
        balanced_accuracy=balanced_accuracy
    )


def compute_binary_threshold_metrics(
    targets,
    probabilities,
    evaluation_mask,
    threshold=0.5
):

    counts = compute_confusion_counts(
        targets,
        probabilities,
        evaluation_mask,
        threshold
    )

    return metrics_from_counts(
        counts,
        threshold
    )


def compute_multilabel_threshold_metrics(
    targets,
    probabilities,
    evaluation_mask,
    thresholds=0.5
):

    _validate_arrays(
        targets,
        probabilities,
        evaluation_mask,
        ndim=2
    )

    thresholds = _validate_thresholds(
        thresholds
    )

    return {
        disease: compute_binary_threshold_metrics(
            targets[:, index],
            probabilities[:, index],
            evaluation_mask[:, index],
            thresholds[index]
        )
        for index, disease in enumerate(CLASSES)
    }
