from __future__ import annotations

import math

from dataclasses import dataclass

import numpy as np

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)


CLASSES = (
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Pneumonia",
    "Pneumothorax",
    "Pleural Effusion",
)

NUM_CLASSES = len(CLASSES)


class RankingMetricsError(ValueError):
    pass


@dataclass(frozen=True)
class RankingMetricResult:

    class_name: str

    auroc: float
    average_precision: float

    valid_support: int
    positive_support: int
    negative_support: int
    ignored_support: int

    prevalence: float

    defined: bool
    undefined_reason: str | None

    def to_dict(self) -> dict:

        def json_float(value):

            if math.isfinite(value):
                return float(value)

            return None

        return {
            "class_name": self.class_name,
            "auroc": json_float(self.auroc),
            "average_precision":
                json_float(self.average_precision),
            "valid_support": self.valid_support,
            "positive_support": self.positive_support,
            "negative_support": self.negative_support,
            "ignored_support": self.ignored_support,
            "prevalence": json_float(self.prevalence),
            "defined": self.defined,
            "undefined_reason": self.undefined_reason,
        }


def _require_numpy_array(name, value):

    if not isinstance(value, np.ndarray):

        raise RankingMetricsError(
            f"{name} must be a NumPy array."
        )


def _validate_probabilities(probabilities):

    if not np.issubdtype(
        probabilities.dtype,
        np.floating
    ):

        raise RankingMetricsError(
            "Probabilities must have a floating dtype."
        )

    if not np.isfinite(probabilities).all():

        raise RankingMetricsError(
            "Probabilities contain NaN or infinity."
        )

    if (
        np.any(probabilities < 0.0)
        or np.any(probabilities > 1.0)
    ):

        raise RankingMetricsError(
            "Probabilities must be within [0, 1]."
        )


def _validate_targets(targets, evaluation_mask):

    numeric_target = (
        np.issubdtype(targets.dtype, np.integer)
        or np.issubdtype(targets.dtype, np.floating)
        or targets.dtype == np.bool_
    )

    if not numeric_target:

        raise RankingMetricsError(
            "Targets must have a real numeric or boolean dtype."
        )

    active_targets = targets[evaluation_mask]

    if not np.isfinite(active_targets).all():

        raise RankingMetricsError(
            "Active targets contain NaN or infinity."
        )

    if not np.isin(active_targets, [0, 1]).all():

        raise RankingMetricsError(
            "Active targets must be binary."
        )


def validate_ranking_inputs(
    probabilities,
    targets,
    evaluation_mask,
):

    _require_numpy_array(
        "probabilities",
        probabilities
    )

    _require_numpy_array(
        "targets",
        targets
    )

    _require_numpy_array(
        "evaluation_mask",
        evaluation_mask
    )

    if (
        probabilities.ndim != 2
        or probabilities.shape[1] != NUM_CLASSES
    ):

        raise RankingMetricsError(
            "Probabilities must have shape (N, 6)."
        )

    if (
        targets.shape != probabilities.shape
        or evaluation_mask.shape != probabilities.shape
    ):

        raise RankingMetricsError(
            "All input shapes must match."
        )

    if evaluation_mask.dtype != np.bool_:

        raise RankingMetricsError(
            "Evaluation mask must have boolean dtype."
        )

    _validate_probabilities(probabilities)

    _validate_targets(
        targets,
        evaluation_mask
    )


def _compute_validated_binary(
    probabilities,
    targets,
    evaluation_mask,
    class_name,
):

    total_support = int(probabilities.size)

    p = probabilities[evaluation_mask].astype(
        np.float64,
        copy=False
    )

    y = targets[evaluation_mask].astype(
        np.uint8,
        copy=False
    )

    valid_support = int(y.size)

    positive_support = int(
        np.count_nonzero(y == 1)
    )

    negative_support = int(
        np.count_nonzero(y == 0)
    )

    ignored_support = (
        total_support - valid_support
    )

    prevalence = (
        positive_support / valid_support
        if valid_support > 0
        else float("nan")
    )

    undefined_reason = None

    if valid_support == 0:
        undefined_reason = "no_valid_labels"

    elif positive_support == 0:
        undefined_reason = "no_positive_labels"

    elif negative_support == 0:
        undefined_reason = "no_negative_labels"

    if undefined_reason is not None:

        auroc = float("nan")
        average_precision = float("nan")
        defined = False

    else:

        auroc = float(
            roc_auc_score(y, p)
        )

        average_precision = float(
            average_precision_score(y, p)
        )

        # Floating-point integration can round a perfect ranking just above one.
        tolerance = 8 * math.ulp(1.0)
        if not all(
            math.isfinite(value) and -tolerance <= value <= 1.0 + tolerance
            for value in (auroc, average_precision)
        ):

            raise RankingMetricsError(
                "Metric backend returned an invalid result."
            )

        auroc = min(1.0, max(0.0, auroc))
        average_precision = min(1.0, max(0.0, average_precision))
        defined = True

    return RankingMetricResult(
        class_name=class_name,
        auroc=auroc,
        average_precision=average_precision,
        valid_support=valid_support,
        positive_support=positive_support,
        negative_support=negative_support,
        ignored_support=ignored_support,
        prevalence=prevalence,
        defined=defined,
        undefined_reason=undefined_reason,
    )


def compute_binary_ranking(
    probabilities,
    targets,
    evaluation_mask,
    *,
    class_name,
):

    _require_numpy_array(
        "probabilities",
        probabilities
    )

    _require_numpy_array(
        "targets",
        targets
    )

    _require_numpy_array(
        "evaluation_mask",
        evaluation_mask
    )

    if probabilities.ndim != 1:

        raise RankingMetricsError(
            "Binary probabilities must be one-dimensional."
        )

    if (
        targets.shape != probabilities.shape
        or evaluation_mask.shape != probabilities.shape
    ):

        raise RankingMetricsError(
            "Binary input shapes must match."
        )

    if evaluation_mask.dtype != np.bool_:

        raise RankingMetricsError(
            "Evaluation mask must have boolean dtype."
        )

    if (
        not isinstance(class_name, str)
        or not class_name.strip()
    ):

        raise RankingMetricsError(
            "class_name must be a nonempty string."
        )

    _validate_probabilities(probabilities)

    _validate_targets(
        targets,
        evaluation_mask
    )

    return _compute_validated_binary(
        probabilities,
        targets,
        evaluation_mask,
        class_name,
    )


def compute_ranking_metrics(
    probabilities,
    targets,
    evaluation_mask,
):

    validate_ranking_inputs(
        probabilities,
        targets,
        evaluation_mask,
    )

    return tuple(
        _compute_validated_binary(
            probabilities[:, index],
            targets[:, index],
            evaluation_mask[:, index],
            class_name,
        )
        for index, class_name in enumerate(CLASSES)
    )
