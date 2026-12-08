from dataclasses import dataclass
import hashlib

import numpy as np

from aur_net.metrics.prediction_provenance import (
    PredictionIdentity,
    PredictionProvenanceError,
    canonical_sha256,
    validate_digest,
    file_sha256,
)

from aur_net.metrics.threshold_freezing import (
    FrozenThresholdArtifact,
    ThresholdFreezingError,
    verify_frozen_thresholds,
)

from aur_net.metrics.paired_alignment import (
    CanonicalRecords,
    AlignedPrediction,
    AlignedPairedData,
    PairedAlignmentError,
    align_prediction,
)


class PairedPredictionValidationError(ValueError):
    pass


def _validate_digest(value, name):
    try:
        validate_digest(value, name)

    except PredictionProvenanceError as error:
        raise PairedPredictionValidationError(
            str(error)
        ) from error


def _array_digest(array):
    value = np.ascontiguousarray(array)

    return canonical_sha256({
        "dtype": value.dtype.str,
        "shape": list(value.shape),
        "bytes_sha256": hashlib.sha256(
            value.tobytes(order="C")
        ).hexdigest(),
    })


def _records_payload(records):
    return {
        "dataset_id": records.dataset_id,
        "evaluation_policy":
            records.evaluation_policy,
        "classes": list(records.classes),
        "record_ids":
            records.record_ids.tolist(),
        "patient_ids":
            records.patient_ids.tolist(),
        "targets_sha256":
            _array_digest(records.targets),
        "mask_sha256":
            _array_digest(records.evaluation_mask),
    }


def canonical_records_sha256(records):
    if not isinstance(records, CanonicalRecords):
        raise PairedPredictionValidationError(
            "Canonical records required."
        )

    return canonical_sha256(
        _records_payload(records)
    )


@dataclass(frozen=True)
class ExpectedPrediction:
    identity: PredictionIdentity
    threshold_policy_sha256: str
    validation_record_sha256: str
    threshold_artifact_sha256: str
    evaluation_record_sha256: str

    def __post_init__(self):
        if not isinstance(
            self.identity,
            PredictionIdentity,
        ):
            raise PairedPredictionValidationError(
                "Prediction identity required."
            )

        for name in (
            "threshold_policy_sha256",
            "validation_record_sha256",
            "threshold_artifact_sha256",
            "evaluation_record_sha256",
        ):
            _validate_digest(
                getattr(self, name),
                name,
            )


@dataclass(frozen=True, eq=False)
class EvaluationPredictionRecord:
    identity: PredictionIdentity
    prediction: AlignedPrediction
    threshold_artifact_sha256: str
    record_sha256: str

    def to_dict(self):
        return {
            **_prediction_payload(
                self.identity,
                self.prediction,
                self.threshold_artifact_sha256,
            ),
            "record_sha256": self.record_sha256,
        }


def _prediction_payload(
    identity,
    prediction,
    threshold_artifact_sha256,
):
    return {
        "schema":
            "evaluation_prediction_record_v1",
        "identity": identity.to_dict(),
        "identity_sha256": identity.sha256,
        "canonical_records_sha256":
            canonical_records_sha256(
                prediction.records
            ),
        "probabilities_sha256":
            _array_digest(
                prediction.probabilities
            ),
        "thresholds_sha256":
            _array_digest(
                prediction.thresholds
            ),
        "threshold_artifact_sha256":
            threshold_artifact_sha256,
        "prediction_origin_attested": False,
    }


def create_evaluation_prediction_record(
    canonical,
    *,
    identity,
    payload,
    threshold_artifact,
):
    if not isinstance(
        identity,
        PredictionIdentity,
    ):
        raise PairedPredictionValidationError(
            "Prediction identity required."
        )

    if not isinstance(
        threshold_artifact,
        FrozenThresholdArtifact,
    ):
        raise PairedPredictionValidationError(
            "Frozen threshold artifact required."
        )

    if (
        threshold_artifact.identity_sha256
        != identity.sha256
    ):
        raise PairedPredictionValidationError(
            "Threshold identity mismatch."
        )

    try:
        prediction = align_prediction(
            canonical,
            **payload,
        )

    except (PairedAlignmentError, TypeError) as error:
        raise PairedPredictionValidationError(
            str(error)
        ) from error

    if not np.array_equal(
        prediction.thresholds,
        np.asarray(
            threshold_artifact.thresholds,
            dtype=np.float64,
        ),
    ):
        raise PairedPredictionValidationError(
            "Frozen threshold values mismatch."
        )

    artifact_digest = (
        threshold_artifact.artifact_sha256
    )

    digest = canonical_sha256(
        _prediction_payload(
            identity,
            prediction,
            artifact_digest,
        )
    )

    return EvaluationPredictionRecord(
        identity=identity,
        prediction=prediction,
        threshold_artifact_sha256=artifact_digest,
        record_sha256=digest,
    )


def verify_evaluation_prediction(
    canonical,
    *,
    record,
    expected,
    threshold_artifact,
    checkpoint_path,
    configuration_path,
    calibration_path=None,
    allow_fixture=False,
):
    if not isinstance(
        record,
        EvaluationPredictionRecord,
    ):
        raise PairedPredictionValidationError(
            "Evaluation prediction record required."
        )

    if not isinstance(
        expected,
        ExpectedPrediction,
    ):
        raise PairedPredictionValidationError(
            "Independent expected identity required."
        )

    if type(allow_fixture) is not bool:
        raise PairedPredictionValidationError(
            "Invalid fixture permission."
        )

    if record.identity != expected.identity:
        raise PairedPredictionValidationError(
            "Prediction identity mismatch."
        )

    if (
        record.identity.research_fixture
        and not allow_fixture
    ):
        raise PairedPredictionValidationError(
            "Synthetic fixture is not allowed."
        )

    identity = expected.identity

    try:
        if (
            file_sha256(checkpoint_path)
            != identity.checkpoint_sha256
        ):
            raise PairedPredictionValidationError(
                "Checkpoint hash mismatch."
            )

        if (
            file_sha256(configuration_path)
            != identity.configuration_sha256
        ):
            raise PairedPredictionValidationError(
                "Configuration hash mismatch."
            )

        if (
            identity.pipeline.calibration_mode
            == "temperature_scaling"
        ):
            if calibration_path is None:
                raise PairedPredictionValidationError(
                    "Calibration file required."
                )

            if (
                file_sha256(calibration_path)
                != identity.pipeline.calibration_sha256
            ):
                raise PairedPredictionValidationError(
                    "Calibration hash mismatch."
                )

        elif calibration_path is not None:
            raise PairedPredictionValidationError(
                "Unexpected calibration file."
            )

        verify_frozen_thresholds(
            threshold_artifact,
            expected_identity=identity,
            expected_policy_sha256=(
                expected.threshold_policy_sha256
            ),
            expected_record_sha256=(
                expected.validation_record_sha256
            ),
            expected_artifact_sha256=(
                expected.threshold_artifact_sha256
            ),
            allow_fixture=allow_fixture,
        )

    except (
        PredictionProvenanceError,
        ThresholdFreezingError,
        OSError,
    ) as error:
        raise PairedPredictionValidationError(
            str(error)
        ) from error

    if (
        record.threshold_artifact_sha256
        != expected.threshold_artifact_sha256
    ):
        raise PairedPredictionValidationError(
            "Threshold artifact digest mismatch."
        )

    prediction = record.prediction

    if not isinstance(
        prediction,
        AlignedPrediction,
    ):
        raise PairedPredictionValidationError(
            "Invalid aligned prediction."
        )

    records = prediction.records

    if (
        canonical_records_sha256(records)
        != canonical_records_sha256(canonical)
    ):
        raise PairedPredictionValidationError(
            "Canonical evaluation digest mismatch."
        )

    rebuilt = create_evaluation_prediction_record(
        canonical,
        identity=identity,
        payload={
            "dataset_id": records.dataset_id,
            "evaluation_policy":
                records.evaluation_policy,
            "classes": records.classes,
            "record_ids": records.record_ids,
            "patient_ids": records.patient_ids,
            "targets": records.targets,
            "evaluation_mask":
                records.evaluation_mask,
            "probabilities":
                prediction.probabilities,
            "thresholds":
                prediction.thresholds,
        },
        threshold_artifact=threshold_artifact,
    )

    if (
        rebuilt.record_sha256
        != record.record_sha256
        or rebuilt.record_sha256
        != expected.evaluation_record_sha256
    ):
        raise PairedPredictionValidationError(
            "Evaluation prediction digest mismatch."
        )

    return rebuilt


@dataclass(frozen=True, eq=False)
class ValidatedPairedPredictions:
    candidate: EvaluationPredictionRecord
    reference: EvaluationPredictionRecord

    @property
    def aligned_data(self):
        return AlignedPairedData(
            records=self.candidate.prediction.records,
            candidate=self.candidate.prediction,
            reference=self.reference.prediction,
        )

    def to_dict(self):
        return {
            "schema":
                "validated_paired_predictions_v1",
            "candidate": self.candidate.to_dict(),
            "reference": self.reference.to_dict(),
            "alignment": self.aligned_data.to_dict(),
            "prediction_origin_attested": False,
        }


def validate_paired_predictions(
    canonical,
    *,
    candidate,
    reference,
    allow_fixture=False,
):
    if type(allow_fixture) is not bool:
        raise PairedPredictionValidationError(
            "Invalid fixture permission."
        )

    required = {
        "record",
        "expected",
        "threshold_artifact",
        "checkpoint_path",
        "configuration_path",
        "calibration_path",
    }

    for name, payload in (
        ("candidate", candidate),
        ("reference", reference),
    ):
        if (
            not isinstance(payload, dict)
            or set(payload) != required
        ):
            raise PairedPredictionValidationError(
                f"Invalid {name} verification payload."
            )

    c = verify_evaluation_prediction(
        canonical,
        **candidate,
        allow_fixture=allow_fixture,
    )

    r = verify_evaluation_prediction(
        canonical,
        **reference,
        allow_fixture=allow_fixture,
    )

    if (
        c.identity.research_fixture
        != r.identity.research_fixture
    ):
        raise PairedPredictionValidationError(
            "Fixture and research records cannot be mixed."
        )

    return ValidatedPairedPredictions(
        candidate=c,
        reference=r,
    )
