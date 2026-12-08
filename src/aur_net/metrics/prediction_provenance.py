import hashlib
import json
import re

from pathlib import Path
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np

from aur_net.metrics.masked import CLASSES

from aur_net.metrics.validation_guard import (
    ValidationSplitGuard,
    VerifiedValidationData,
    ValidationGuardError
)


class PredictionProvenanceError(ValueError):
    pass


def file_sha256(path):

    path = Path(path)

    if not path.is_file():
        raise PredictionProvenanceError(
            f"Missing file: {path}"
        )

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def canonical_json_bytes(payload):

    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False
    ).encode("utf-8")


def canonical_sha256(payload):

    return hashlib.sha256(
        canonical_json_bytes(payload)
    ).hexdigest()


def validate_digest(value, name):

    if (
        not isinstance(value, str)
        or re.fullmatch(
            r"[0-9a-f]{64}",
            value
        ) is None
    ):
        raise PredictionProvenanceError(
            f"Invalid SHA256: {name}"
        )


@dataclass(frozen=True)
class PredictionPipeline:

    prediction_mode: str
    calibration_mode: str
    mc_samples: int
    seed: int
    calibration_sha256: str | None = None

    def __post_init__(self):

        if self.prediction_mode not in (
            "deterministic",
            "mc_dropout"
        ):
            raise PredictionProvenanceError(
                "Unsupported prediction mode."
            )

        if self.calibration_mode not in (
            "uncalibrated",
            "temperature_scaling"
        ):
            raise PredictionProvenanceError(
                "Unsupported calibration mode."
            )

        if type(self.mc_samples) is not int:
            raise PredictionProvenanceError(
                "MC sample count must be an integer."
            )

        if (
            self.prediction_mode == "deterministic"
            and self.mc_samples != 1
        ):
            raise PredictionProvenanceError(
                "Deterministic prediction requires one pass."
            )

        if (
            self.prediction_mode == "mc_dropout"
            and self.mc_samples < 2
        ):
            raise PredictionProvenanceError(
                "MC Dropout requires multiple passes."
            )

        if (
            type(self.seed) is not int
            or not 0 <= self.seed <= 4294967295
        ):
            raise PredictionProvenanceError(
                "Invalid random seed."
            )

        if self.calibration_mode == "uncalibrated":

            if self.calibration_sha256 is not None:
                raise PredictionProvenanceError(
                    "Unexpected calibration digest."
                )

        else:

            validate_digest(
                self.calibration_sha256,
                "calibration"
            )

    def to_dict(self):

        return {
            "prediction_mode": self.prediction_mode,
            "calibration_mode": self.calibration_mode,
            "mc_samples": self.mc_samples,
            "seed": self.seed,
            "calibration_sha256":
                self.calibration_sha256
        }

    @property
    def sha256(self):
        return canonical_sha256(
            self.to_dict()
        )


@dataclass(frozen=True)
class PredictionIdentity:

    experiment_id: str
    checkpoint_sha256: str
    configuration_sha256: str
    pipeline: PredictionPipeline
    research_fixture: bool = False

    def __post_init__(self):

        if (
            not isinstance(self.experiment_id, str)
            or re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}",
                self.experiment_id
            ) is None
        ):
            raise PredictionProvenanceError(
                "Invalid experiment ID."
            )

        validate_digest(
            self.checkpoint_sha256,
            "checkpoint"
        )

        validate_digest(
            self.configuration_sha256,
            "configuration"
        )

        if not isinstance(
            self.pipeline,
            PredictionPipeline
        ):
            raise PredictionProvenanceError(
                "Invalid prediction pipeline."
            )

        if type(self.research_fixture) is not bool:
            raise PredictionProvenanceError(
                "Invalid fixture flag."
            )

    def to_dict(self):

        return {
            "experiment_id": self.experiment_id,
            "checkpoint_sha256":
                self.checkpoint_sha256,
            "configuration_sha256":
                self.configuration_sha256,
            "pipeline": self.pipeline.to_dict(),
            "pipeline_sha256": self.pipeline.sha256,
            "research_fixture": self.research_fixture
        }

    @property
    def sha256(self):
        return canonical_sha256(
            self.to_dict()
        )


def build_prediction_identity(
    *,
    experiment_id,
    checkpoint_path,
    configuration_path,
    pipeline,
    calibration_path=None,
    research_fixture=False
):

    if not isinstance(
        pipeline,
        PredictionPipeline
    ):
        raise PredictionProvenanceError(
            "Invalid prediction pipeline."
        )

    if pipeline.calibration_mode == "temperature_scaling":

        if calibration_path is None:
            raise PredictionProvenanceError(
                "Calibration file required."
            )

        if file_sha256(
            calibration_path
        ) != pipeline.calibration_sha256:
            raise PredictionProvenanceError(
                "Calibration hash mismatch."
            )

    elif calibration_path is not None:

        raise PredictionProvenanceError(
            "Unexpected calibration file."
        )

    return PredictionIdentity(
        experiment_id=experiment_id,

        checkpoint_sha256=
            file_sha256(checkpoint_path),

        configuration_sha256=
            file_sha256(configuration_path),

        pipeline=pipeline,

        research_fixture=research_fixture
    )


def _record_payload(identity, data):

    return {
        "schema_version": 1,
        "identity": identity.to_dict(),
        "identity_sha256": identity.sha256,
        "validation_data": data.to_dict(),
        "prediction_origin_attested": False
    }


@dataclass(frozen=True, eq=False)
class VerifiedPredictionRecord:

    identity: PredictionIdentity
    data: VerifiedValidationData
    record_sha256: str
    created_at_utc: str

    def to_dict(self):

        return {
            **_record_payload(
                self.identity,
                self.data
            ),

            "record_sha256":
                self.record_sha256,

            "created_at_utc":
                self.created_at_utc
        }


def create_prediction_record(
    *,
    guard,
    identity,
    split,
    indices,
    targets,
    probabilities,
    evaluation_mask
):

    if not isinstance(
        guard,
        ValidationSplitGuard
    ):
        raise PredictionProvenanceError(
            "Validation guard required."
        )

    if not isinstance(
        identity,
        PredictionIdentity
    ):
        raise PredictionProvenanceError(
            "Prediction identity required."
        )

    try:

        data = guard.verify(
            split=split,
            indices=indices,
            targets=targets,
            probabilities=probabilities,
            evaluation_mask=evaluation_mask
        )

    except ValidationGuardError as error:

        raise PredictionProvenanceError(
            str(error)
        ) from error

    return VerifiedPredictionRecord(
        identity=identity,
        data=data,

        record_sha256=canonical_sha256(
            _record_payload(
                identity,
                data
            )
        ),

        created_at_utc=
            datetime.now(timezone.utc).isoformat()
    )


def verify_prediction_record(
    record,
    *,
    guard,
    expected_identity,
    allow_fixture=False
):

    if not isinstance(
        record,
        VerifiedPredictionRecord
    ):
        raise PredictionProvenanceError(
            "Invalid prediction record."
        )

    if not isinstance(
        expected_identity,
        PredictionIdentity
    ):
        raise PredictionProvenanceError(
            "Expected identity required."
        )

    if type(allow_fixture) is not bool:
        raise PredictionProvenanceError(
            "Invalid fixture permission."
        )

    if record.identity != expected_identity:
        raise PredictionProvenanceError(
            "Prediction identity mismatch."
        )

    if (
        record.identity.research_fixture
        and not allow_fixture
    ):
        raise PredictionProvenanceError(
            "Synthetic fixture is not allowed."
        )

    rebuilt = create_prediction_record(
        guard=guard,
        identity=expected_identity,
        split=record.data.split,
        indices=record.data.indices,
        targets=record.data.targets,
        probabilities=record.data.probabilities,
        evaluation_mask=record.data.evaluation_mask
    )

    if rebuilt.data.to_dict() != record.data.to_dict():
        raise PredictionProvenanceError(
            "Validation data digest mismatch."
        )

    if rebuilt.record_sha256 != record.record_sha256:
        raise PredictionProvenanceError(
            "Prediction record digest mismatch."
        )

    return rebuilt
