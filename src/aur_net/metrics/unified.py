from __future__ import annotations

import math

from dataclasses import dataclass

import numpy as np

from .masked import (
    CLASSES,
    ClassSupport,
    MaskedMetricsError,
    prepare_masked_multilabel,
)

from .multilabel import (
    PerClassMetricsResult,
    compute_masked_multilabel_metrics,
)

from .macro import (
    METRICS,
    MacroMetricResult,
    compute_macro_metrics,
)

from .micro_ranking import (
    MicroRankingResult,
    compute_micro_ranking_metrics,
)

from .micro_threshold import (
    MicroThresholdResult,
    compute_micro_threshold_metrics,
)

from .calibration import (
    PerClassCalibrationResult,
    MultilabelCalibrationResult,
    compute_multilabel_calibration,
)


RANKING_METRICS = (
    "auroc",
    "average_precision",
)

THRESHOLD_METRICS = (
    "f1",
    "precision",
    "sensitivity",
    "specificity",
    "accuracy",
    "balanced_accuracy",
)

CALIBRATION_METRICS = (
    "brier_score",
    "ece",
    "nll",
)

PRIMARY_METRIC = "macro_average_precision"

SECONDARY_METRIC = "macro_auroc"


class UnifiedMetricsError(ValueError):
    pass


def _finite_or_none(value):
    value = float(value)

    return value if math.isfinite(value) else None


def _same_metric(left, right):
    if math.isnan(left) and math.isnan(right):
        return True

    return math.isclose(
        left,
        right,
        rel_tol=1e-12,
        abs_tol=1e-12,
    )


@dataclass(frozen=True)
class UnifiedPerClassResult:

    classification: PerClassMetricsResult

    calibration: PerClassCalibrationResult

    @property
    def class_name(self):
        return self.classification.class_name

    @property
    def class_index(self):
        return self.classification.class_index

    @property
    def support(self) -> ClassSupport:
        return self.classification.support

    @property
    def threshold(self):
        return self.classification.threshold

    def get_metric(self, name):

        if name in RANKING_METRICS + THRESHOLD_METRICS:
            return float(
                getattr(self.classification, name)
            )

        if name in CALIBRATION_METRICS:
            return float(
                getattr(self.calibration.values, name)
            )

        raise UnifiedMetricsError(
            f"Unknown metric: {name}"
        )

    @property
    def undefined_metrics(self):
        return tuple(
            name
            for name in METRICS
            if not math.isfinite(
                self.get_metric(name)
            )
        )

    @property
    def undefined_reasons(self):

        reasons = {}

        for name in self.undefined_metrics:

            if name in RANKING_METRICS:

                reasons[name] = (
                    self.classification
                    .ranking_undefined_reason
                )

            elif name in CALIBRATION_METRICS:

                reasons[name] = "zero_valid_support"

            elif name == "balanced_accuracy":

                reasons[name] = (
                    "requires_positive_and_negative_support"
                )

            else:

                reasons[name] = "zero_denominator"

        return reasons

    def to_dict(self):

        payload = self.classification.to_dict()

        payload["metrics"] = {
            name: _finite_or_none(
                self.get_metric(name)
            )
            for name in METRICS
        }

        payload["undefined_metrics"] = list(
            self.undefined_metrics
        )

        payload["undefined_reasons"] = (
            self.undefined_reasons
        )

        payload["calibration_details"] = (
            self.calibration.result.to_dict()
        )

        return payload


@dataclass(frozen=True)
class UnifiedMicroResult:

    ranking: MicroRankingResult

    threshold: MicroThresholdResult

    calibration: MultilabelCalibrationResult

    def get_metric(self, name):

        if name in RANKING_METRICS:
            return float(
                getattr(self.ranking, name)
            )

        if name in THRESHOLD_METRICS:
            return float(
                getattr(self.threshold, name)
            )

        if name in CALIBRATION_METRICS:
            return float(
                getattr(
                    self.calibration.micro.values,
                    name
                )
            )

        raise UnifiedMetricsError(
            f"Unknown metric: {name}"
        )

    @property
    def valid_support(self):
        return self.ranking.valid_support

    @property
    def ignored_support(self):
        return self.ranking.ignored_support

    @property
    def positive_support(self):
        return self.ranking.positive_support

    @property
    def negative_support(self):
        return self.ranking.negative_support

    @property
    def undefined_metrics(self):
        return tuple(
            name
            for name in METRICS
            if not math.isfinite(
                self.get_metric(name)
            )
        )

    def to_dict(self):
        return {
            "aggregation": "micro",
            "metrics": {
                name: _finite_or_none(
                    self.get_metric(name)
                )
                for name in METRICS
            },
            "valid_support": self.valid_support,
            "ignored_support": self.ignored_support,
            "positive_support": self.positive_support,
            "negative_support": self.negative_support,
            "undefined_metrics": list(
                self.undefined_metrics
            ),
            "ranking_details":
                self.ranking.to_dict(),
            "threshold_details":
                self.threshold.to_dict(),
            "calibration_details":
                self.calibration.micro.to_dict(),
        }


@dataclass(frozen=True)
class UnifiedMetricsResult:

    sample_count: int

    total_label_positions: int

    valid_label_positions: int

    ignored_label_positions: int

    thresholds: tuple[float, ...]

    per_class: tuple[UnifiedPerClassResult, ...]

    macro: tuple[MacroMetricResult, ...]

    micro: UnifiedMicroResult

    @property
    def classes(self):
        return CLASSES

    @property
    def metric_names(self):
        return METRICS

    @property
    def primary_metric_name(self):
        return PRIMARY_METRIC

    @property
    def primary_metric(self):
        return self.get_macro(
            "average_precision"
        ).value

    @property
    def secondary_metric(self):
        return self.get_macro("auroc").value

    def get_class(self, class_name):

        for result in self.per_class:

            if result.class_name == class_name:
                return result

        raise UnifiedMetricsError(
            f"Unknown class: {class_name}"
        )

    def get_macro(self, metric_name):

        for result in self.macro:

            if result.metric_name == metric_name:
                return result

        raise UnifiedMetricsError(
            f"Unknown metric: {metric_name}"
        )

    def metric_matrix(self):

        result = np.array(
            [
                [
                    item.get_metric(name)
                    for name in METRICS
                ]
                for item in self.per_class
            ],
            dtype=np.float64,
        )

        result.setflags(write=False)

        return result

    def flat_metrics(self):

        values = {}

        for name in METRICS:

            values[f"macro_{name}"] = (
                self.get_macro(name).value
            )

            values[f"micro_{name}"] = (
                self.micro.get_metric(name)
            )

        return values

    def to_dict(self):

        return {
            "schema_version": "unified_metrics_v1",
            "classes": list(self.classes),
            "metric_names": list(METRICS),
            "sample_count": self.sample_count,
            "total_label_positions":
                self.total_label_positions,
            "valid_label_positions":
                self.valid_label_positions,
            "ignored_label_positions":
                self.ignored_label_positions,
            "thresholds": list(self.thresholds),
            "primary_metric": {
                "name": PRIMARY_METRIC,
                "value": _finite_or_none(
                    self.primary_metric
                ),
                "direction": "maximize",
            },
            "secondary_metric": {
                "name": SECONDARY_METRIC,
                "value": _finite_or_none(
                    self.secondary_metric
                ),
                "direction": "maximize",
            },
            "per_class": {
                item.class_name: item.to_dict()
                for item in self.per_class
            },
            "macro": {
                item.metric_name: item.to_dict()
                for item in self.macro
            },
            "micro": self.micro.to_dict(),
            "flat_metrics": {
                name: _finite_or_none(value)
                for name, value
                in self.flat_metrics().items()
            },
        }


def _check(condition, message):

    if not condition:
        raise UnifiedMetricsError(message)


def compute_unified_metrics(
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
            thresholds,
        )

    except MaskedMetricsError as error:

        raise UnifiedMetricsError(
            str(error)
        ) from error

    y = data.targets
    p = data.probabilities
    m = data.evaluation_mask
    t = data.thresholds

    classification = (
        compute_masked_multilabel_metrics(
            y, p, m, t
        )
    )

    calibration = compute_multilabel_calibration(
        y, p, m
    )

    ranking = compute_micro_ranking_metrics(
        y, p, m
    )

    threshold = compute_micro_threshold_metrics(
        y, p, m, t
    )

    _check(
        classification.classes
        == calibration.classes
        == CLASSES,
        "Disease class order mismatch"
    )

    _check(
        tuple(threshold.classes) == CLASSES,
        "Micro threshold class order mismatch"
    )

    _check(
        tuple(classification.thresholds)
        == tuple(threshold.thresholds)
        == tuple(t),
        "Threshold consistency mismatch"
    )

    _check(
        classification.sample_count
        == calibration.sample_count
        == ranking.sample_count
        == threshold.sample_count
        == data.sample_count,
        "Sample count mismatch"
    )

    _check(
        classification.total_label_positions
        == calibration.total_label_positions
        == ranking.total_label_positions
        == threshold.total_label_positions
        == calibration.micro.total_samples
        == data.total_label_positions,
        "Total label count mismatch"
    )

    _check(
        classification.valid_label_positions
        == calibration.valid_label_positions
        == ranking.valid_support
        == threshold.valid_support
        == calibration.micro.valid_samples
        == data.valid_label_positions,
        "Valid support mismatch"
    )

    _check(
        classification.ignored_label_positions
        == calibration.ignored_label_positions
        == ranking.ignored_support
        == threshold.ignored_support
        == calibration.micro.ignored_samples
        == data.ignored_label_positions,
        "Ignored support mismatch"
    )

    _check(
        ranking.positive_support
        == threshold.positive_support
        == calibration.micro.positive_support,
        "Positive support mismatch"
    )

    _check(
        ranking.negative_support
        == threshold.negative_support
        == calibration.micro.negative_support,
        "Negative support mismatch"
    )

    per_class = []

    for cls, cal in zip(
        classification.per_class,
        calibration.per_class,
        strict=True,
    ):

        _check(
            cls.class_name == cal.class_name,
            "Per-class name mismatch"
        )

        _check(
            cls.class_index == cal.class_index,
            "Per-class index mismatch"
        )

        for field in (
            "total_samples",
            "valid_samples",
            "ignored_samples",
            "positive_support",
            "negative_support",
        ):

            _check(
                getattr(cls.support, field)
                == getattr(cal.result, field),
                f"Per-class support mismatch: {field}"
            )

        per_class.append(
            UnifiedPerClassResult(
                classification=cls,
                calibration=cal,
            )
        )

    per_class = tuple(per_class)

    for field in ("tp", "tn", "fp", "fn"):

        expected = sum(
            getattr(item.classification, field)
            for item in per_class
        )

        _check(
            expected == getattr(
                threshold.counts,
                field
            ),
            f"Pooled confusion mismatch: {field}"
        )

    metric_values = {
        name: np.array(
            [
                item.get_metric(name)
                for item in per_class
            ],
            dtype=np.float64,
        )
        for name in METRICS
    }

    macro_mapping = compute_macro_metrics(
        metric_values
    )

    for name in CALIBRATION_METRICS:

        _check(
            _same_metric(
                macro_mapping[name].value,
                getattr(
                    calibration.macro.values,
                    name
                )
            ),
            f"Macro calibration mismatch: {name}"
        )

    return UnifiedMetricsResult(
        sample_count=data.sample_count,
        total_label_positions=
            data.total_label_positions,
        valid_label_positions=
            data.valid_label_positions,
        ignored_label_positions=
            data.ignored_label_positions,
        thresholds=tuple(float(v) for v in t),
        per_class=per_class,
        macro=tuple(
            macro_mapping[name]
            for name in METRICS
        ),
        micro=UnifiedMicroResult(
            ranking=ranking,
            threshold=threshold,
            calibration=calibration,
        ),
    )
