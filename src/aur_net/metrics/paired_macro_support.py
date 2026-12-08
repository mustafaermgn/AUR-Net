from dataclasses import dataclass

import numpy as np

from aur_net.metrics.metric_vector import (
    CLASSES,
    METRICS,
    METRIC_POSITIONS,
    NUM_CLASSES,
    NUM_METRICS,
    VECTOR_SIZE,
    MetricVectorError,
    validate_metric_vector,
    extract_metric_vector,
    extract_macro_support,
)

from aur_net.metrics.fixed_macro_support import (
    FixedMacroSupport,
    apply_fixed_macro_support,
)

from aur_net.metrics.unified import (
    UnifiedMetricsResult,
)


class PairedMacroSupportError(ValueError):
    pass


def _validate_support(support):
    if not isinstance(support, np.ndarray):
        raise PairedMacroSupportError(
            "Support must be a NumPy array."
        )

    if support.dtype != np.bool_:
        raise PairedMacroSupportError(
            "Support must be boolean."
        )

    if support.shape != (
        NUM_CLASSES,
        NUM_METRICS,
    ):
        raise PairedMacroSupportError(
            "Invalid support shape."
        )

    return support


def _support_tuple(support):
    return tuple(
        tuple(bool(value) for value in row)
        for row in support
    )


def _immutable(array):
    array = np.ascontiguousarray(array)

    return np.frombuffer(
        array.tobytes(),
        dtype=array.dtype,
    ).reshape(array.shape)


def _vector(values):
    try:
        return validate_metric_vector(values)

    except MetricVectorError as error:
        raise PairedMacroSupportError(
            str(error)
        ) from error


@dataclass(frozen=True)
class PairedMacroSupport:
    candidate_support: FixedMacroSupport
    reference_support: FixedMacroSupport

    def __post_init__(self):
        for value in (
            self.candidate_support,
            self.reference_support,
        ):
            if not isinstance(
                value,
                FixedMacroSupport,
            ):
                raise PairedMacroSupportError(
                    "FixedMacroSupport required."
                )

    @property
    def common_support(self):
        common = (
            self.candidate_support.support
            & self.reference_support.support
        )

        return FixedMacroSupport(
            _support_tuple(common)
        )

    def classes_for(self, metric_name):
        if metric_name not in METRICS:
            raise PairedMacroSupportError(
                "Unknown metric."
            )

        return self.common_support.classes_for(
            metric_name
        )

    def to_dict(self):
        candidate = self.candidate_support.support
        reference = self.reference_support.support
        common = candidate & reference

        details = {}

        for col, metric in enumerate(METRICS):
            details[metric] = {
                "candidate_classes": [
                    name
                    for row, name in enumerate(CLASSES)
                    if candidate[row, col]
                ],
                "reference_classes": [
                    name
                    for row, name in enumerate(CLASSES)
                    if reference[row, col]
                ],
                "common_classes": [
                    name
                    for row, name in enumerate(CLASSES)
                    if common[row, col]
                ],
                "excluded_classes": [
                    name
                    for row, name in enumerate(CLASSES)
                    if not common[row, col]
                ],
                "common_class_count": int(
                    common[:, col].sum()
                ),
            }

        return {
            "schema": "paired_macro_support_v1",
            "policy": "fixed_original_common_support",
            "classes": list(CLASSES),
            "metrics": details,
        }


def build_paired_macro_support_from_masks(
    candidate_support,
    reference_support,
):
    candidate = _validate_support(
        candidate_support
    )

    reference = _validate_support(
        reference_support
    )

    return PairedMacroSupport(
        candidate_support=FixedMacroSupport(
            _support_tuple(candidate)
        ),
        reference_support=FixedMacroSupport(
            _support_tuple(reference)
        ),
    )


def _validate_result_pair(
    candidate_result,
    reference_result,
):
    if not isinstance(
        candidate_result,
        UnifiedMetricsResult,
    ) or not isinstance(
        reference_result,
        UnifiedMetricsResult,
    ):
        raise PairedMacroSupportError(
            "Unified metric results required."
        )

    if (
        candidate_result.sample_count
        != reference_result.sample_count
    ):
        raise PairedMacroSupportError(
            "Sample count mismatch."
        )

    for disease in CLASSES:
        candidate = candidate_result.get_class(
            disease
        ).support

        reference = reference_result.get_class(
            disease
        ).support

        if candidate != reference:
            raise PairedMacroSupportError(
                f"Class support mismatch: {disease}"
            )


def build_paired_macro_support(
    candidate_result,
    reference_result,
):
    _validate_result_pair(
        candidate_result,
        reference_result,
    )

    return build_paired_macro_support_from_masks(
        extract_macro_support(candidate_result),
        extract_macro_support(reference_result),
    )


@dataclass(frozen=True, eq=False)
class PairedMetricDifference:
    candidate: np.ndarray
    reference: np.ndarray
    difference: np.ndarray
    support: PairedMacroSupport

    @property
    def jointly_defined(self):
        return _immutable(
            np.isfinite(self.difference)
        )

    def to_dict(self):
        def serialize(values):
            return {
                position.key: (
                    float(values[position.index])
                    if np.isfinite(
                        values[position.index]
                    )
                    else None
                )
                for position in METRIC_POSITIONS
            }

        return {
            "schema": "paired_metric_difference_v1",
            "direction": "candidate_minus_reference",
            "candidate": serialize(self.candidate),
            "reference": serialize(self.reference),
            "difference": serialize(self.difference),
            "jointly_defined_count": int(
                self.jointly_defined.sum()
            ),
            "common_macro_support":
                self.support.to_dict(),
        }


def compute_paired_metric_difference(
    candidate_vector,
    reference_vector,
    support,
):
    if not isinstance(
        support,
        PairedMacroSupport,
    ):
        raise PairedMacroSupportError(
            "PairedMacroSupport required."
        )

    candidate = _vector(candidate_vector)
    reference = _vector(reference_vector)

    common = support.common_support

    candidate = apply_fixed_macro_support(
        candidate,
        common,
    )

    reference = apply_fixed_macro_support(
        reference,
        common,
    )

    jointly_valid = (
        np.isfinite(candidate)
        & np.isfinite(reference)
    )

    difference = np.full(
        VECTOR_SIZE,
        np.nan,
        dtype=np.float64,
    )

    difference[jointly_valid] = (
        candidate[jointly_valid]
        - reference[jointly_valid]
    )

    if np.isinf(difference).any():
        raise PairedMacroSupportError(
            "Non-finite metric difference."
        )

    return PairedMetricDifference(
        candidate=_immutable(candidate),
        reference=_immutable(reference),
        difference=_immutable(difference),
        support=support,
    )


def compare_paired_metric_results(
    candidate_result,
    reference_result,
    support=None,
):
    if support is None:
        support = build_paired_macro_support(
            candidate_result,
            reference_result,
        )

    else:
        _validate_result_pair(
            candidate_result,
            reference_result,
        )

    return compute_paired_metric_difference(
        extract_metric_vector(candidate_result),
        extract_metric_vector(reference_result),
        support,
    )
