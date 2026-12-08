from __future__ import annotations

import math

from dataclasses import dataclass

import numpy as np

from .masked import (
    CLASSES,
    MaskedMetricsError,
    prepare_masked_multilabel,
)

from .brier import compute_binary_brier_score
from .ece import compute_binary_ece
from .nll import compute_binary_nll


METRIC_NAMES = (
    "brier_score",
    "ece",
    "nll",
)


class CalibrationMetricsError(ValueError):
    pass


def finite_or_none(value):

    return (
        float(value)
        if math.isfinite(value)
        else None
    )


@dataclass(frozen=True)
class CalibrationValues:

    brier_score: float
    ece: float
    nll: float

    def to_dict(self):

        return {
            name: finite_or_none(
                getattr(self, name)
            )
            for name in METRIC_NAMES
        }


@dataclass(frozen=True)
class CalibrationGroupResult:

    values: CalibrationValues

    total_samples: int
    valid_samples: int
    ignored_samples: int

    positive_support: int
    negative_support: int

    brier: object
    ece: object
    nll: object

    @property
    def defined(self):

        return self.valid_samples > 0

    @property
    def prevalence(self):

        if not self.defined:
            return math.nan

        return (
            self.positive_support /
            self.valid_samples
        )

    def to_dict(self):

        return {
            "metrics": self.values.to_dict(),
            "total_samples": self.total_samples,
            "valid_samples": self.valid_samples,
            "ignored_samples": self.ignored_samples,
            "positive_support": self.positive_support,
            "negative_support": self.negative_support,
            "prevalence": finite_or_none(
                self.prevalence
            ),
            "defined": self.defined,
            "details": {
                "brier": self.brier.to_dict(),
                "ece": self.ece.to_dict(),
                "nll": self.nll.to_dict(),
            },
        }


@dataclass(frozen=True)
class PerClassCalibrationResult:

    class_name: str
    class_index: int
    result: CalibrationGroupResult

    @property
    def values(self):

        return self.result.values

    def to_dict(self):

        return {
            "class_name": self.class_name,
            "class_index": self.class_index,
            **self.result.to_dict(),
        }


@dataclass(frozen=True)
class MacroCalibrationResult:

    values: CalibrationValues

    defined_classes: tuple[str, ...]
    undefined_classes: tuple[str, ...]

    @property
    def defined_class_count(self):

        return len(self.defined_classes)

    def to_dict(self):

        return {
            "metrics": self.values.to_dict(),
            "defined_classes": list(
                self.defined_classes
            ),
            "undefined_classes": list(
                self.undefined_classes
            ),
            "defined_class_count":
                self.defined_class_count,
        }


@dataclass(frozen=True)
class MultilabelCalibrationResult:

    sample_count: int
    total_label_positions: int
    valid_label_positions: int
    ignored_label_positions: int

    per_class: tuple[PerClassCalibrationResult, ...]

    macro: MacroCalibrationResult
    micro: CalibrationGroupResult

    @property
    def classes(self):

        return tuple(
            item.class_name
            for item in self.per_class
        )

    def get_class(self, class_name):

        for item in self.per_class:

            if item.class_name == class_name:
                return item

        raise CalibrationMetricsError(
            f"Unknown class: {class_name}"
        )

    def metric_matrix(self):

        result = np.array(
            [
                [
                    getattr(item.values, name)
                    for name in METRIC_NAMES
                ]
                for item in self.per_class
            ],
            dtype=np.float64,
        )

        result.setflags(write=False)

        return result

    def to_dict(self):

        return {
            "classes": list(self.classes),
            "metric_names": list(METRIC_NAMES),
            "sample_count": self.sample_count,
            "total_label_positions":
                self.total_label_positions,
            "valid_label_positions":
                self.valid_label_positions,
            "ignored_label_positions":
                self.ignored_label_positions,
            "per_class": [
                item.to_dict()
                for item in self.per_class
            ],
            "macro": self.macro.to_dict(),
            "micro": self.micro.to_dict(),
        }


def compute_calibration_group(
    targets,
    probabilities,
    evaluation_mask,
):

    brier = compute_binary_brier_score(
        targets,
        probabilities,
        evaluation_mask,
    )

    ece = compute_binary_ece(
        targets,
        probabilities,
        evaluation_mask,
    )

    nll = compute_binary_nll(
        targets,
        probabilities,
        evaluation_mask,
    )

    return CalibrationGroupResult(
        values=CalibrationValues(
            brier_score=float(brier.score),
            ece=float(ece.score),
            nll=float(nll.score),
        ),
        total_samples=nll.total_samples,
        valid_samples=nll.valid_samples,
        ignored_samples=nll.ignored_samples,
        positive_support=nll.positive_support,
        negative_support=nll.negative_support,
        brier=brier,
        ece=ece,
        nll=nll,
    )


def compute_macro_calibration(per_class):

    defined = tuple(
        item
        for item in per_class
        if item.result.defined
    )

    undefined = tuple(
        item.class_name
        for item in per_class
        if not item.result.defined
    )

    def mean_metric(name):

        if not defined:
            return math.nan

        return (
            math.fsum(
                getattr(item.values, name)
                for item in defined
            ) / len(defined)
        )

    return MacroCalibrationResult(
        values=CalibrationValues(
            brier_score=mean_metric(
                "brier_score"
            ),
            ece=mean_metric("ece"),
            nll=mean_metric("nll"),
        ),
        defined_classes=tuple(
            item.class_name
            for item in defined
        ),
        undefined_classes=undefined,
    )


def compute_multilabel_calibration(
    targets: np.ndarray,
    probabilities: np.ndarray,
    evaluation_mask: np.ndarray,
) -> MultilabelCalibrationResult:

    try:

        data = prepare_masked_multilabel(
            targets,
            probabilities,
            evaluation_mask,
        )

    except MaskedMetricsError as error:

        raise CalibrationMetricsError(
            str(error)
        ) from error

    per_class = tuple(
        PerClassCalibrationResult(
            class_name=class_name,
            class_index=index,
            result=compute_calibration_group(
                data.targets[:, index],
                data.probabilities[:, index],
                data.evaluation_mask[:, index],
            ),
        )
        for index, class_name
        in enumerate(CLASSES)
    )

    macro = compute_macro_calibration(
        per_class
    )

    micro = compute_calibration_group(
        data.targets.reshape(-1),
        data.probabilities.reshape(-1),
        data.evaluation_mask.reshape(-1),
    )

    return MultilabelCalibrationResult(
        sample_count=data.sample_count,
        total_label_positions=
            data.total_label_positions,
        valid_label_positions=
            data.valid_label_positions,
        ignored_label_positions=
            data.ignored_label_positions,
        per_class=per_class,
        macro=macro,
        micro=micro,
    )
