from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from .paired_alignment import (
    AlignedPairedData,
    AlignedPrediction,
    CanonicalRecords,
    build_canonical_records,
    align_paired_predictions,
)

from .paired_prediction_validation import (
    canonical_records_sha256,
    validate_paired_predictions,
)

from .paired_macro_support import (
    PairedMacroSupport,
    build_paired_macro_support,
    compare_paired_metric_results,
)

from .cluster_sampling import (
    build_cluster_index,
    iter_cluster_samples,
)

from .metric_vector import (
    VECTOR_SIZE,
    METRIC_POSITIONS,
    validate_metric_vector,
    metric_vector_to_dict,
)

from .unified import compute_unified_metrics


DEFAULT_REPLICATES = 2000
DEFAULT_SEED = 42


class PairedBootstrapEngineError(ValueError):
    pass


def _immutable(array, dtype=None):
    value = np.ascontiguousarray(
        array,
        dtype=dtype,
    )

    return np.frombuffer(
        value.tobytes(order="C"),
        dtype=value.dtype,
    ).reshape(value.shape)


def _validate_integer(
    value,
    name,
    minimum,
    maximum=None,
):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
    ):
        raise PairedBootstrapEngineError(
            f"{name} must be an integer."
        )

    value = int(value)

    if value < minimum:
        raise PairedBootstrapEngineError(
            f"{name} below minimum."
        )

    if maximum is not None and value > maximum:
        raise PairedBootstrapEngineError(
            f"{name} above maximum."
        )

    return value


def _signed_vector(values):
    if (
        not isinstance(values, np.ndarray)
        or values.shape != (VECTOR_SIZE,)
        or values.dtype != np.float64
    ):
        raise PairedBootstrapEngineError(
            "Invalid signed metric vector."
        )

    if np.isinf(values).any():
        raise PairedBootstrapEngineError(
            "Infinite metric difference."
        )

    for position in METRIC_POSITIONS:
        value = values[position.index]

        if np.isnan(value):
            continue

        if (
            position.metric_name != "nll"
            and abs(value) > 1.0
        ):
            raise PairedBootstrapEngineError(
                f"Invalid bounded difference: "
                f"{position.key}"
            )

    return _immutable(values, np.float64)


def _signed_to_dict(values):
    values = _signed_vector(values)

    return {
        position.key: (
            None
            if np.isnan(values[position.index])
            else float(values[position.index])
        )
        for position in METRIC_POSITIONS
    }


def _validate_difference(
    candidate,
    reference,
    difference,
):
    c = validate_metric_vector(candidate)
    r = validate_metric_vector(reference)
    d = _signed_vector(difference)

    expected = c - r

    if not np.array_equal(
        d,
        expected,
        equal_nan=True,
    ):
        raise PairedBootstrapEngineError(
            "Candidate-reference difference mismatch."
        )

    return c, r, d


def _prediction_payload(prediction):
    if not isinstance(
        prediction,
        AlignedPrediction,
    ):
        raise PairedBootstrapEngineError(
            "Aligned prediction required."
        )

    records = prediction.records

    return {
        "dataset_id": records.dataset_id,
        "evaluation_policy": records.evaluation_policy,
        "classes": records.classes,
        "record_ids": records.record_ids,
        "patient_ids": records.patient_ids,
        "targets": records.targets,
        "evaluation_mask": records.evaluation_mask,
        "probabilities": prediction.probabilities,
        "thresholds": prediction.thresholds,
    }


def _prepare_pair(aligned_data):
    if not isinstance(
        aligned_data,
        AlignedPairedData,
    ):
        raise PairedBootstrapEngineError(
            "AlignedPairedData required."
        )

    records = aligned_data.records

    if not isinstance(records, CanonicalRecords):
        raise PairedBootstrapEngineError(
            "Canonical records required."
        )

    canonical = build_canonical_records(
        dataset_id=records.dataset_id,
        evaluation_policy=records.evaluation_policy,
        classes=records.classes,
        record_ids=records.record_ids,
        patient_ids=records.patient_ids,
        targets=records.targets,
        evaluation_mask=records.evaluation_mask,
    )

    return align_paired_predictions(
        canonical,
        candidate=_prediction_payload(
            aligned_data.candidate
        ),
        reference=_prediction_payload(
            aligned_data.reference
        ),
    )


@dataclass(frozen=True, eq=False)
class PairedBootstrapEngineResult:

    candidate_point_estimates: np.ndarray
    reference_point_estimates: np.ndarray
    point_differences: np.ndarray

    candidate_replicate_metrics: np.ndarray
    reference_replicate_metrics: np.ndarray
    replicate_differences: np.ndarray

    fixed_macro_support: PairedMacroSupport

    sample_sizes: np.ndarray
    unique_cluster_counts: np.ndarray
    valid_label_counts: np.ndarray

    original_sample_count: int
    original_cluster_count: int
    original_valid_label_count: int

    candidate_thresholds: tuple[float, ...]
    reference_thresholds: tuple[float, ...]

    n_replicates: int
    seed: int

    sampling_sha256: str
    canonical_records_sha256: str

    dataset_id: str
    evaluation_policy: str

    candidate_record_sha256: str | None
    reference_record_sha256: str | None

    artifact_integrity_verified: bool
    research_fixture: bool | None

    @property
    def valid_replicate_counts(self):
        return _immutable(
            np.isfinite(
                self.replicate_differences
            ).sum(axis=0),
            np.int64,
        )

    @property
    def undefined_replicate_counts(self):
        return _immutable(
            self.n_replicates
            - self.valid_replicate_counts,
            np.int64,
        )

    @property
    def valid_fractions(self):
        return _immutable(
            self.valid_replicate_counts
            / self.n_replicates,
            np.float64,
        )

    def to_dict(self):
        return {
            "schema":
                "paired_bootstrap_engine_v1",

            "comparison_direction":
                "candidate_minus_reference",

            "dataset_id": self.dataset_id,
            "evaluation_policy":
                self.evaluation_policy,

            "n_replicates": self.n_replicates,
            "seed": self.seed,

            "original_sample_count":
                self.original_sample_count,

            "original_cluster_count":
                self.original_cluster_count,

            "original_valid_label_count":
                self.original_valid_label_count,

            "candidate_thresholds":
                list(self.candidate_thresholds),

            "reference_thresholds":
                list(self.reference_thresholds),

            "candidate_point_estimates":
                metric_vector_to_dict(
                    self.candidate_point_estimates
                ),

            "reference_point_estimates":
                metric_vector_to_dict(
                    self.reference_point_estimates
                ),

            "point_differences":
                _signed_to_dict(
                    self.point_differences
                ),

            "fixed_macro_support":
                self.fixed_macro_support.to_dict(),

            "replicate_shape":
                list(self.replicate_differences.shape),

            "replicate_dtype":
                str(self.replicate_differences.dtype),

            "sample_size_summary": {
                "minimum":
                    int(self.sample_sizes.min()),
                "maximum":
                    int(self.sample_sizes.max()),
                "mean":
                    float(self.sample_sizes.mean()),
            },

            "valid_replicate_counts": {
                position.key: int(count)
                for position, count in zip(
                    METRIC_POSITIONS,
                    self.valid_replicate_counts,
                )
            },

            "undefined_replicate_counts": {
                position.key: int(count)
                for position, count in zip(
                    METRIC_POSITIONS,
                    self.undefined_replicate_counts,
                )
            },

            "sampling_sha256":
                self.sampling_sha256,

            "canonical_records_sha256":
                self.canonical_records_sha256,

            "candidate_record_sha256":
                self.candidate_record_sha256,

            "reference_record_sha256":
                self.reference_record_sha256,

            "artifact_integrity_verified":
                self.artifact_integrity_verified,

            "research_fixture":
                self.research_fixture,

            "prediction_origin_attested": False,
            "threshold_refitting": False,
            "calibration_refitting": False,
            "undefined_redrawing": False,
        }


def _run_engine(
    aligned_data,
    *,
    n_replicates,
    seed,
    progress_callback,
    candidate_record_sha256=None,
    reference_record_sha256=None,
    artifact_integrity_verified=False,
    research_fixture=None,
):
    n_replicates = _validate_integer(
        n_replicates,
        "n_replicates",
        1,
    )

    seed = _validate_integer(
        seed,
        "seed",
        0,
        2**32 - 1,
    )

    if (
        progress_callback is not None
        and not callable(progress_callback)
    ):
        raise PairedBootstrapEngineError(
            "Progress callback must be callable."
        )

    pair = _prepare_pair(aligned_data)

    records = pair.records

    targets = records.targets
    mask = records.evaluation_mask

    candidate = pair.candidate
    reference = pair.reference

    cluster_index = build_cluster_index(
        records.patient_ids
    )

    if cluster_index.cluster_count < 2:
        raise PairedBootstrapEngineError(
            "At least two patient clusters required."
        )

    if (
        cluster_index.sample_count
        != records.sample_count
    ):
        raise PairedBootstrapEngineError(
            "Cluster and record counts differ."
        )

    original_candidate = compute_unified_metrics(
        targets,
        candidate.probabilities,
        mask,
        candidate.thresholds,
    )

    original_reference = compute_unified_metrics(
        targets,
        reference.probabilities,
        mask,
        reference.thresholds,
    )

    support = build_paired_macro_support(
        original_candidate,
        original_reference,
    )

    point = compare_paired_metric_results(
        original_candidate,
        original_reference,
        support=support,
    )

    c_point, r_point, d_point = (
        _validate_difference(
            point.candidate,
            point.reference,
            point.difference,
        )
    )

    shape = (n_replicates, VECTOR_SIZE)

    candidate_matrix = np.empty(
        shape,
        dtype=np.float64,
    )

    reference_matrix = np.empty(
        shape,
        dtype=np.float64,
    )

    difference_matrix = np.empty(
        shape,
        dtype=np.float64,
    )

    sample_sizes = np.empty(
        n_replicates,
        dtype=np.int64,
    )

    unique_counts = np.empty(
        n_replicates,
        dtype=np.int64,
    )

    valid_counts = np.empty(
        n_replicates,
        dtype=np.int64,
    )

    digest = hashlib.sha256()

    completed = 0

    for sample in iter_cluster_samples(
        cluster_index,
        n_replicates=n_replicates,
        seed=seed,
    ):
        if sample.replicate_index != completed:
            raise PairedBootstrapEngineError(
                "Unexpected replicate order."
            )

        rows = sample.row_indices

        sampled_targets = targets[rows]
        sampled_mask = mask[rows]

        c_result = compute_unified_metrics(
            sampled_targets,
            candidate.probabilities[rows],
            sampled_mask,
            candidate.thresholds,
        )

        r_result = compute_unified_metrics(
            sampled_targets,
            reference.probabilities[rows],
            sampled_mask,
            reference.thresholds,
        )

        comparison = compare_paired_metric_results(
            c_result,
            r_result,
            support=support,
        )

        c_vector, r_vector, d_vector = (
            _validate_difference(
                comparison.candidate,
                comparison.reference,
                comparison.difference,
            )
        )

        if not np.array_equal(
            comparison.support.common_support.support,
            support.common_support.support,
        ):
            raise PairedBootstrapEngineError(
                "Fixed common support changed."
            )

        expected_valid = int(sampled_mask.sum())

        if (
            c_result.valid_label_positions
            != expected_valid
            or r_result.valid_label_positions
            != expected_valid
        ):
            raise PairedBootstrapEngineError(
                "Paired label support mismatch."
            )

        candidate_matrix[completed] = c_vector
        reference_matrix[completed] = r_vector
        difference_matrix[completed] = d_vector

        sample_sizes[completed] = sample.sample_count

        unique_counts[completed] = (
            sample.unique_cluster_count
        )

        valid_counts[completed] = expected_valid

        digest.update(
            np.asarray(
                [len(rows)],
                dtype="<i8",
            ).tobytes()
        )

        digest.update(
            np.asarray(
                rows,
                dtype="<i8",
            ).tobytes()
        )

        completed += 1

        if progress_callback is not None:
            progress_callback(
                completed,
                n_replicates,
            )

    if completed != n_replicates:
        raise PairedBootstrapEngineError(
            "Incomplete paired bootstrap stream."
        )

    return PairedBootstrapEngineResult(
        candidate_point_estimates=_immutable(
            c_point, np.float64
        ),

        reference_point_estimates=_immutable(
            r_point, np.float64
        ),

        point_differences=_immutable(
            d_point, np.float64
        ),

        candidate_replicate_metrics=_immutable(
            candidate_matrix, np.float64
        ),

        reference_replicate_metrics=_immutable(
            reference_matrix, np.float64
        ),

        replicate_differences=_immutable(
            difference_matrix, np.float64
        ),

        fixed_macro_support=support,

        sample_sizes=_immutable(
            sample_sizes, np.int64
        ),

        unique_cluster_counts=_immutable(
            unique_counts, np.int64
        ),

        valid_label_counts=_immutable(
            valid_counts, np.int64
        ),

        original_sample_count=records.sample_count,

        original_cluster_count=(
            cluster_index.cluster_count
        ),

        original_valid_label_count=(
            records.valid_label_positions
        ),

        candidate_thresholds=tuple(
            float(x)
            for x in candidate.thresholds
        ),

        reference_thresholds=tuple(
            float(x)
            for x in reference.thresholds
        ),

        n_replicates=n_replicates,
        seed=seed,

        sampling_sha256=digest.hexdigest(),

        canonical_records_sha256=(
            canonical_records_sha256(records)
        ),

        dataset_id=records.dataset_id,

        evaluation_policy=(
            records.evaluation_policy
        ),

        candidate_record_sha256=(
            candidate_record_sha256
        ),

        reference_record_sha256=(
            reference_record_sha256
        ),

        artifact_integrity_verified=(
            artifact_integrity_verified
        ),

        research_fixture=research_fixture,
    )


def run_paired_bootstrap(
    aligned_data,
    *,
    n_replicates=DEFAULT_REPLICATES,
    seed=DEFAULT_SEED,
    progress_callback=None,
):
    """Low-level numerical engine.

    Does not attest prediction origin.
    Supports smaller synthetic test configurations.
    """

    return _run_engine(
        aligned_data,
        n_replicates=n_replicates,
        seed=seed,
        progress_callback=progress_callback,
    )


def run_validated_paired_bootstrap(
    canonical,
    *,
    candidate,
    reference,
    allow_fixture=False,
    progress_callback=None,
):
    """Artifact-verified research entry point.

    Uses the fixed research repetition count and seed.
    Does not attest actual model inference origin.
    """

    verified = validate_paired_predictions(
        canonical,
        candidate=candidate,
        reference=reference,
        allow_fixture=allow_fixture,
    )

    return _run_engine(
        verified.aligned_data,
        n_replicates=DEFAULT_REPLICATES,
        seed=DEFAULT_SEED,
        progress_callback=progress_callback,
        candidate_record_sha256=(
            verified.candidate.record_sha256
        ),
        reference_record_sha256=(
            verified.reference.record_sha256
        ),
        artifact_integrity_verified=True,
        research_fixture=(
            verified.candidate.identity.research_fixture
        ),
    )
