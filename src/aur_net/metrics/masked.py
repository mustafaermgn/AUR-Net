"""Shared masked evaluation data for six-class AUR-Net metrics."""

from dataclasses import dataclass
from numbers import Real

import numpy as np


CLASSES = (
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Pneumonia",
    "Pneumothorax",
    "Pleural Effusion"
)

NUM_CLASSES = len(CLASSES)


class MaskedMetricsError(ValueError):
    """Raised when masked evaluation inputs violate the contract."""


def validate_multilabel_inputs(
    targets,
    probabilities,
    evaluation_mask
):
    """Validate inputs without modifying the caller's arrays."""

    arrays = {
        "targets": targets,
        "probabilities": probabilities,
        "evaluation_mask": evaluation_mask
    }

    for name, value in arrays.items():
        if not isinstance(value, np.ndarray):
            raise MaskedMetricsError(
                f"{name} must be a NumPy array"
            )

    if (
        targets.ndim != 2
        or targets.shape[1] != NUM_CLASSES
    ):
        raise MaskedMetricsError(
            "targets must have shape (N, 6)"
        )

    if probabilities.shape != targets.shape:
        raise MaskedMetricsError(
            "probabilities shape mismatch"
        )

    if evaluation_mask.shape != targets.shape:
        raise MaskedMetricsError(
            "evaluation_mask shape mismatch"
        )

    if targets.dtype.kind not in "biuf":
        raise MaskedMetricsError(
            "targets must be real numeric or boolean"
        )

    if probabilities.dtype.kind != "f":
        raise MaskedMetricsError(
            "probabilities must have floating dtype"
        )

    if evaluation_mask.dtype != np.dtype(bool):
        raise MaskedMetricsError(
            "evaluation_mask must have boolean dtype"
        )

    if not np.isfinite(probabilities).all():
        raise MaskedMetricsError(
            "All probabilities must be finite"
        )

    if (
        np.any(probabilities < 0)
        or np.any(probabilities > 1)
    ):
        raise MaskedMetricsError(
            "All probabilities must be in [0, 1]"
        )

    active_targets = targets[evaluation_mask]

    if not np.isin(
        active_targets,
        [0, 1]
    ).all():
        raise MaskedMetricsError(
            "Active targets must be binary"
        )


def normalize_thresholds(thresholds=0.5):
    """Return an independent read-only float64 vector."""

    if isinstance(thresholds, np.ndarray):

        if thresholds.shape != (NUM_CLASSES,):
            raise MaskedMetricsError(
                "Threshold vector must have shape (6,)"
            )

        if thresholds.dtype.kind not in "iuf":
            raise MaskedMetricsError(
                "Threshold vector must be real numeric"
            )

        if not np.isfinite(thresholds).all():
            raise MaskedMetricsError(
                "Thresholds must be finite"
            )

        if (
            np.any(thresholds < 0)
            or np.any(thresholds > 1)
        ):
            raise MaskedMetricsError(
                "Thresholds must be in [0, 1]"
            )

        result = np.array(
            thresholds,
            dtype=np.float64,
            copy=True
        )

    else:

        if (
            isinstance(thresholds, (bool, np.bool_))
            or not isinstance(thresholds, Real)
        ):
            raise MaskedMetricsError(
                "Expected a real scalar or NumPy vector"
            )

        if not 0 <= thresholds <= 1:
            raise MaskedMetricsError(
                "Threshold must be finite and in [0, 1]"
            )

        value = float(thresholds)

        if not np.isfinite(value):
            raise MaskedMetricsError(
                "Threshold must be finite"
            )

        result = np.full(
            NUM_CLASSES,
            value,
            dtype=np.float64
        )

    result.setflags(write=False)

    return result


@dataclass(frozen=True)
class ClassSupport:

    class_name: str
    total_samples: int
    valid_samples: int
    ignored_samples: int
    positive_support: int
    negative_support: int

    @property
    def prevalence(self):
        if self.valid_samples == 0:
            return float("nan")

        return (
            self.positive_support /
            self.valid_samples
        )

    def to_dict(self):
        return {
            "class_name": self.class_name,
            "total_samples": self.total_samples,
            "valid_samples": self.valid_samples,
            "ignored_samples": self.ignored_samples,
            "positive_support": self.positive_support,
            "negative_support": self.negative_support,
            "prevalence": (
                self.prevalence
                if self.valid_samples > 0
                else None
            )
        }


@dataclass(frozen=True, eq=False)
class MaskedClassData:

    class_name: str
    class_index: int
    sample_indices: np.ndarray
    targets: np.ndarray
    probabilities: np.ndarray
    threshold: float
    support: ClassSupport


@dataclass(frozen=True, eq=False)
class MaskedMultilabelData:

    targets: np.ndarray
    probabilities: np.ndarray
    evaluation_mask: np.ndarray
    thresholds: np.ndarray

    @property
    def sample_count(self):
        return int(self.targets.shape[0])

    @property
    def total_label_positions(self):
        return self.sample_count * NUM_CLASSES

    @property
    def valid_label_positions(self):
        return int(
            np.count_nonzero(self.evaluation_mask)
        )

    @property
    def ignored_label_positions(self):
        return (
            self.total_label_positions -
            self.valid_label_positions
        )

    def get_class(self, class_name):
        if (
            not isinstance(class_name, str)
            or class_name not in CLASSES
        ):
            raise MaskedMetricsError(
                f"Unknown disease class: {class_name!r}"
            )

        c = CLASSES.index(class_name)

        active = self.evaluation_mask[:, c]

        indices = np.flatnonzero(active).astype(
            np.int64,
            copy=False
        )

        targets = self.targets[active, c]
        probabilities = self.probabilities[active, c]

        valid = int(indices.size)
        positive = int(
            np.count_nonzero(targets == 1)
        )
        negative = valid - positive

        support = ClassSupport(
            class_name=class_name,
            total_samples=self.sample_count,
            valid_samples=valid,
            ignored_samples=self.sample_count - valid,
            positive_support=positive,
            negative_support=negative
        )

        indices.setflags(write=False)
        targets.setflags(write=False)
        probabilities.setflags(write=False)

        return MaskedClassData(
            class_name=class_name,
            class_index=c,
            sample_indices=indices,
            targets=targets,
            probabilities=probabilities,
            threshold=float(self.thresholds[c]),
            support=support
        )

    def iter_classes(self):
        for class_name in CLASSES:
            yield self.get_class(class_name)

    def support_summary(self):
        return {
            "sample_count": self.sample_count,
            "total_label_positions":
                self.total_label_positions,
            "valid_label_positions":
                self.valid_label_positions,
            "ignored_label_positions":
                self.ignored_label_positions,
            "classes": {
                item.class_name: item.support.to_dict()
                for item in self.iter_classes()
            }
        }


def prepare_masked_multilabel(
    targets,
    probabilities,
    evaluation_mask,
    thresholds=0.5
):
    """Validate and prepare independent evaluation arrays.

    The explicit mask is authoritative. Inactive targets
    are replaced with zero only as storage placeholders.
    All model probabilities must remain valid.
    """

    validate_multilabel_inputs(
        targets,
        probabilities,
        evaluation_mask
    )

    threshold_vector = normalize_thresholds(
        thresholds
    )

    mask_copy = np.array(
        evaluation_mask,
        dtype=bool,
        copy=True,
        order="C"
    )

    target_copy = np.zeros(
        targets.shape,
        dtype=np.uint8
    )

    target_copy[mask_copy] = targets[
        mask_copy
    ].astype(np.uint8)

    probability_copy = np.array(
        probabilities,
        dtype=np.float64,
        copy=True,
        order="C"
    )

    target_copy.setflags(write=False)
    probability_copy.setflags(write=False)
    mask_copy.setflags(write=False)

    return MaskedMultilabelData(
        targets=target_copy,
        probabilities=probability_copy,
        evaluation_mask=mask_copy,
        thresholds=threshold_vector
    )
