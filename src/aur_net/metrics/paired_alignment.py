from dataclasses import dataclass

import numpy as np

from aur_net.metrics.masked import (
    CLASSES,
    MaskedMetricsError,
    prepare_masked_multilabel,
)


class PairedAlignmentError(ValueError):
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


def _validate_ids(
    values,
    name,
    *,
    unique=False,
):
    if not isinstance(values, np.ndarray):
        raise PairedAlignmentError(
            f"{name} must be a NumPy array."
        )

    if (
        values.ndim != 1
        or values.size == 0
        or values.dtype.kind != "U"
    ):
        raise PairedAlignmentError(
            f"{name} must be a nonempty "
            "one-dimensional Unicode array."
        )

    identifiers = values.tolist()

    if any(
        not value
        or value != value.strip()
        or "\x00" in value
        for value in identifiers
    ):
        raise PairedAlignmentError(
            f"Invalid identifier in {name}."
        )

    if unique and len(set(identifiers)) != len(
        identifiers
    ):
        raise PairedAlignmentError(
            f"Duplicate identifier in {name}."
        )

    return _immutable(values)


def _validate_context(
    dataset_id,
    evaluation_policy,
    classes,
):
    for name, value in (
        ("dataset_id", dataset_id),
        ("evaluation_policy", evaluation_policy),
    ):
        if (
            type(value) is not str
            or not value
            or value != value.strip()
            or "\x00" in value
        ):
            raise PairedAlignmentError(
                f"Invalid {name}."
            )

    if (
        type(classes) is not tuple
        or classes != tuple(CLASSES)
    ):
        raise PairedAlignmentError(
            "Disease class order mismatch."
        )


@dataclass(frozen=True, eq=False)
class CanonicalRecords:
    dataset_id: str
    evaluation_policy: str
    classes: tuple
    record_ids: np.ndarray
    patient_ids: np.ndarray
    targets: np.ndarray
    evaluation_mask: np.ndarray

    @property
    def sample_count(self):
        return int(self.record_ids.size)

    @property
    def patient_count(self):
        return len(set(self.patient_ids.tolist()))

    @property
    def valid_label_positions(self):
        return int(self.evaluation_mask.sum())


@dataclass(frozen=True, eq=False)
class AlignedPrediction:
    records: CanonicalRecords
    probabilities: np.ndarray
    thresholds: np.ndarray
    source_positions: np.ndarray

    @property
    def sample_count(self):
        return self.records.sample_count

    @property
    def reordered(self):
        return not np.array_equal(
            self.source_positions,
            np.arange(self.sample_count),
        )


@dataclass(frozen=True, eq=False)
class AlignedPairedData:
    records: CanonicalRecords
    candidate: AlignedPrediction
    reference: AlignedPrediction

    @property
    def sample_count(self):
        return self.records.sample_count

    @property
    def patient_count(self):
        return self.records.patient_count

    def to_dict(self):
        return {
            "schema": "paired_alignment_v1",
            "dataset_id": self.records.dataset_id,
            "evaluation_policy":
                self.records.evaluation_policy,
            "classes": list(self.records.classes),
            "sample_count": self.sample_count,
            "patient_count": self.patient_count,
            "valid_label_positions":
                self.records.valid_label_positions,
            "candidate_reordered":
                self.candidate.reordered,
            "reference_reordered":
                self.reference.reordered,
            "candidate_thresholds":
                self.candidate.thresholds.tolist(),
            "reference_thresholds":
                self.reference.thresholds.tolist(),
            "prediction_origin_verified": False,
        }


def build_canonical_records(
    *,
    dataset_id,
    evaluation_policy,
    record_ids,
    patient_ids,
    targets,
    evaluation_mask,
    classes=tuple(CLASSES),
):
    _validate_context(
        dataset_id,
        evaluation_policy,
        classes,
    )

    ids = _validate_ids(
        record_ids,
        "record_ids",
        unique=True,
    )

    patients = _validate_ids(
        patient_ids,
        "patient_ids",
    )

    if ids.size != patients.size:
        raise PairedAlignmentError(
            "Record and patient counts differ."
        )

    try:
        prepared = prepare_masked_multilabel(
            targets,
            np.zeros(
                (ids.size, len(CLASSES)),
                dtype=np.float64,
            ),
            evaluation_mask,
        )

    except MaskedMetricsError as error:
        raise PairedAlignmentError(
            str(error)
        ) from error

    if prepared.sample_count != ids.size:
        raise PairedAlignmentError(
            "Record and target counts differ."
        )

    return CanonicalRecords(
        dataset_id=dataset_id,
        evaluation_policy=evaluation_policy,
        classes=classes,
        record_ids=ids,
        patient_ids=patients,
        targets=_immutable(
            prepared.targets,
            np.uint8,
        ),
        evaluation_mask=_immutable(
            prepared.evaluation_mask,
            np.bool_,
        ),
    )


def align_prediction(
    canonical,
    *,
    dataset_id,
    evaluation_policy,
    record_ids,
    patient_ids,
    targets,
    probabilities,
    evaluation_mask,
    thresholds,
    classes=tuple(CLASSES),
):
    if not isinstance(
        canonical,
        CanonicalRecords,
    ):
        raise PairedAlignmentError(
            "Canonical records required."
        )

    canonical = build_canonical_records(
        dataset_id=canonical.dataset_id,
        evaluation_policy=canonical.evaluation_policy,
        record_ids=canonical.record_ids,
        patient_ids=canonical.patient_ids,
        targets=canonical.targets,
        evaluation_mask=canonical.evaluation_mask,
        classes=canonical.classes,
    )

    _validate_context(
        dataset_id,
        evaluation_policy,
        classes,
    )

    if dataset_id != canonical.dataset_id:
        raise PairedAlignmentError(
            "Dataset identity mismatch."
        )

    if evaluation_policy != (
        canonical.evaluation_policy
    ):
        raise PairedAlignmentError(
            "Evaluation policy mismatch."
        )

    ids = _validate_ids(
        record_ids,
        "record_ids",
        unique=True,
    )

    patients = _validate_ids(
        patient_ids,
        "patient_ids",
    )

    if patients.size != ids.size:
        raise PairedAlignmentError(
            "Record and patient counts differ."
        )

    expected = set(
        canonical.record_ids.tolist()
    )

    actual = set(ids.tolist())

    if actual != expected:
        raise PairedAlignmentError(
            "Record coverage mismatch: "
            f"missing={len(expected - actual)}, "
            f"unexpected={len(actual - expected)}."
        )

    try:
        prepared = prepare_masked_multilabel(
            targets,
            probabilities,
            evaluation_mask,
            thresholds,
        )

    except MaskedMetricsError as error:
        raise PairedAlignmentError(
            str(error)
        ) from error

    if prepared.sample_count != ids.size:
        raise PairedAlignmentError(
            "Prediction and record counts differ."
        )

    positions = {
        identifier: position
        for position, identifier
        in enumerate(ids.tolist())
    }

    order = np.array(
        [
            positions[identifier]
            for identifier
            in canonical.record_ids.tolist()
        ],
        dtype=np.int64,
    )

    if not np.array_equal(
        patients[order],
        canonical.patient_ids,
    ):
        raise PairedAlignmentError(
            "Patient identity mismatch."
        )

    if not np.array_equal(
        prepared.evaluation_mask[order],
        canonical.evaluation_mask,
    ):
        raise PairedAlignmentError(
            "Evaluation mask mismatch."
        )

    if not np.array_equal(
        prepared.targets[order],
        canonical.targets,
    ):
        raise PairedAlignmentError(
            "Active target mismatch."
        )

    return AlignedPrediction(
        records=canonical,
        probabilities=_immutable(
            prepared.probabilities[order],
            np.float64,
        ),
        thresholds=_immutable(
            prepared.thresholds,
            np.float64,
        ),
        source_positions=_immutable(
            order,
            np.int64,
        ),
    )


def align_paired_predictions(
    canonical,
    *,
    candidate,
    reference,
):
    if not isinstance(candidate, dict):
        raise PairedAlignmentError(
            "Candidate input must be a dictionary."
        )

    if not isinstance(reference, dict):
        raise PairedAlignmentError(
            "Reference input must be a dictionary."
        )

    required = {
        "dataset_id",
        "evaluation_policy",
        "record_ids",
        "patient_ids",
        "targets",
        "probabilities",
        "evaluation_mask",
        "thresholds",
        "classes",
    }

    for name, payload in (
        ("candidate", candidate),
        ("reference", reference),
    ):
        if set(payload) != required:
            raise PairedAlignmentError(
                f"Invalid {name} input fields."
            )

    aligned_candidate = align_prediction(
        canonical,
        **candidate,
    )

    aligned_reference = align_prediction(
        canonical,
        **reference,
    )

    return AlignedPairedData(
        records=aligned_candidate.records,
        candidate=aligned_candidate,
        reference=aligned_reference,
    )
