import json
import math
import re

from pathlib import Path
from dataclasses import dataclass

from aur_net.metrics.masked import CLASSES

from aur_net.metrics.prediction_provenance import (
    PredictionIdentity,
    PredictionProvenanceError,
    canonical_sha256,
    validate_digest,
    verify_prediction_record
)

from aur_net.metrics.threshold_optimization import (
    optimize_multilabel_thresholds
)


class ThresholdFreezingError(ValueError):
    pass


SCHEMA_VERSION = 1

FIT_SPLIT = "validate"

EVALUATION_POLICY = (
    "explicit_positive_negative_only"
)

ALLOWED_THRESHOLD_CENTS = tuple(
    range(1, 100)
)


def _reject_duplicate_keys(pairs):

    result = {}

    for key, value in pairs:

        if key in result:
            raise ThresholdFreezingError(
                f"Duplicate JSON key: {key}"
            )

        result[key] = value

    return result


def _reject_json_constant(value):

    raise ThresholdFreezingError(
        f"Invalid JSON constant: {value}"
    )


def _validate_hash(value, name):

    try:
        validate_digest(value, name)

    except PredictionProvenanceError as error:

        raise ThresholdFreezingError(
            str(error)
        ) from error


@dataclass(frozen=True)
class FrozenThresholdArtifact:

    experiment_id: str
    identity_sha256: str
    checkpoint_sha256: str
    configuration_sha256: str
    pipeline_sha256: str

    prediction_record_sha256: str
    validation_indices_sha256: str
    validation_targets_sha256: str
    validation_mask_sha256: str
    validation_probabilities_sha256: str

    optimization_policy_sha256: str

    classes: tuple
    threshold_cents: tuple
    optimized: tuple
    fallback_reasons: tuple
    positive_support: tuple
    negative_support: tuple

    validation_samples: int
    valid_label_positions: int

    research_fixture: bool

    def __post_init__(self):

        if (
            not isinstance(self.experiment_id, str)
            or re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}",
                self.experiment_id
            ) is None
        ):

            raise ThresholdFreezingError(
                "Invalid experiment ID."
            )

        digest_fields = (
            "identity_sha256",
            "checkpoint_sha256",
            "configuration_sha256",
            "pipeline_sha256",
            "prediction_record_sha256",
            "validation_indices_sha256",
            "validation_targets_sha256",
            "validation_mask_sha256",
            "validation_probabilities_sha256",
            "optimization_policy_sha256"
        )

        for name in digest_fields:

            _validate_hash(
                getattr(self, name),
                name
            )

        if (
            type(self.classes) is not tuple
            or self.classes != tuple(CLASSES)
        ):

            raise ThresholdFreezingError(
                "Invalid disease class order."
            )

        tuple_fields = (
            self.threshold_cents,
            self.optimized,
            self.fallback_reasons,
            self.positive_support,
            self.negative_support
        )

        if any(
            type(value) is not tuple
            or len(value) != len(CLASSES)
            for value in tuple_fields
        ):

            raise ThresholdFreezingError(
                "Invalid per-class metadata."
            )

        if (
            type(self.validation_samples) is not int
            or self.validation_samples <= 0
        ):

            raise ThresholdFreezingError(
                "Invalid validation sample count."
            )

        if (
            type(self.valid_label_positions) is not int
            or not 0 <= self.valid_label_positions
            <= self.validation_samples * len(CLASSES)
        ):

            raise ThresholdFreezingError(
                "Invalid label support."
            )

        if type(self.research_fixture) is not bool:

            raise ThresholdFreezingError(
                "Invalid fixture flag."
            )

        total_support = 0

        for i in range(len(CLASSES)):

            cents = self.threshold_cents[i]
            optimized = self.optimized[i]
            reason = self.fallback_reasons[i]
            positive = self.positive_support[i]
            negative = self.negative_support[i]

            if (
                type(cents) is not int
                or cents not in ALLOWED_THRESHOLD_CENTS
            ):

                raise ThresholdFreezingError(
                    "Threshold outside the approved grid."
                )

            if type(optimized) is not bool:

                raise ThresholdFreezingError(
                    "Invalid optimization status."
                )

            if (
                type(positive) is not int
                or type(negative) is not int
                or positive < 0
                or negative < 0
                or positive + negative
                > self.validation_samples
            ):

                raise ThresholdFreezingError(
                    "Invalid class support."
                )

            total_support += positive + negative

            if optimized:

                if (
                    positive < 10
                    or negative < 10
                    or reason is not None
                ):

                    raise ThresholdFreezingError(
                        "Invalid optimized class."
                    )

            else:

                if positive < 10:

                    expected_reason = (
                        "insufficient_positive_support"
                    )

                elif negative < 10:

                    expected_reason = (
                        "insufficient_negative_support"
                    )

                else:

                    expected_reason = (
                        "no_defined_candidate"
                    )

                if (
                    cents != 50
                    or reason != expected_reason
                ):

                    raise ThresholdFreezingError(
                        "Invalid fallback policy."
                    )

        if total_support != self.valid_label_positions:

            raise ThresholdFreezingError(
                "Inconsistent total label support."
            )

    @property
    def thresholds(self):

        return tuple(
            value / 100.0
            for value in self.threshold_cents
        )

    @property
    def optimized_class_count(self):

        return sum(self.optimized)

    @property
    def fallback_class_count(self):

        return len(CLASSES) - sum(self.optimized)

    def get_threshold(self, class_name):

        if class_name not in self.classes:

            raise ThresholdFreezingError(
                "Unknown disease class."
            )

        return self.thresholds[
            self.classes.index(class_name)
        ]

    def payload(self):

        return {
            "schema_version": SCHEMA_VERSION,
            "fit_split": FIT_SPLIT,
            "evaluation_policy": EVALUATION_POLICY,
            "frozen": True,

            "experiment_id":
                self.experiment_id,

            "identity_sha256":
                self.identity_sha256,

            "checkpoint_sha256":
                self.checkpoint_sha256,

            "configuration_sha256":
                self.configuration_sha256,

            "pipeline_sha256":
                self.pipeline_sha256,

            "prediction_record_sha256":
                self.prediction_record_sha256,

            "validation_indices_sha256":
                self.validation_indices_sha256,

            "validation_targets_sha256":
                self.validation_targets_sha256,

            "validation_mask_sha256":
                self.validation_mask_sha256,

            "validation_probabilities_sha256":
                self.validation_probabilities_sha256,

            "optimization_policy_sha256":
                self.optimization_policy_sha256,

            "classes":
                list(self.classes),

            "threshold_cents":
                list(self.threshold_cents),

            "thresholds":
                list(self.thresholds),

            "optimized":
                list(self.optimized),

            "fallback_reasons":
                list(self.fallback_reasons),

            "positive_support":
                list(self.positive_support),

            "negative_support":
                list(self.negative_support),

            "validation_samples":
                self.validation_samples,

            "valid_label_positions":
                self.valid_label_positions,

            "research_fixture":
                self.research_fixture,

            "prediction_origin_attested":
                False
        }

    @property
    def artifact_sha256(self):

        return canonical_sha256(
            self.payload()
        )

    def to_dict(self):

        return {
            **self.payload(),

            "artifact_sha256":
                self.artifact_sha256
        }


def freeze_thresholds(
    record,
    *,
    guard,
    expected_identity,
    optimization_policy_sha256,
    allow_fixture=False
):

    _validate_hash(
        optimization_policy_sha256,
        "optimization policy"
    )

    try:

        verified = verify_prediction_record(
            record,
            guard=guard,
            expected_identity=expected_identity,
            allow_fixture=allow_fixture
        )

    except PredictionProvenanceError as error:

        raise ThresholdFreezingError(
            str(error)
        ) from error

    result = optimize_multilabel_thresholds(
        verified.data.targets,
        verified.data.probabilities,
        verified.data.evaluation_mask
    )

    if tuple(result.classes) != tuple(CLASSES):

        raise ThresholdFreezingError(
            "Optimization class order mismatch."
        )

    cents = []

    for value in result.thresholds:

        value = float(value)

        if not math.isfinite(value):

            raise ThresholdFreezingError(
                "Non-finite optimized threshold."
            )

        integer = round(value * 100)

        if not math.isclose(
            value,
            integer / 100.0,
            rel_tol=0.0,
            abs_tol=1e-12
        ):

            raise ThresholdFreezingError(
                "Optimized threshold outside grid."
            )

        cents.append(integer)

    identity = verified.identity
    data = verified.data

    return FrozenThresholdArtifact(
        experiment_id=identity.experiment_id,

        identity_sha256=
            identity.sha256,

        checkpoint_sha256=
            identity.checkpoint_sha256,

        configuration_sha256=
            identity.configuration_sha256,

        pipeline_sha256=
            identity.pipeline.sha256,

        prediction_record_sha256=
            verified.record_sha256,

        validation_indices_sha256=
            data.indices_sha256,

        validation_targets_sha256=
            data.targets_sha256,

        validation_mask_sha256=
            data.evaluation_mask_sha256,

        validation_probabilities_sha256=
            data.probabilities_sha256,

        optimization_policy_sha256=
            optimization_policy_sha256,

        classes=tuple(CLASSES),

        threshold_cents=tuple(cents),

        optimized=tuple(
            bool(item.optimized)
            for item in result.per_class
        ),

        fallback_reasons=tuple(
            item.fallback_reason
            for item in result.per_class
        ),

        positive_support=tuple(
            int(item.search.positive_support)
            for item in result.per_class
        ),

        negative_support=tuple(
            int(item.search.negative_support)
            for item in result.per_class
        ),

        validation_samples=
            data.sample_count,

        valid_label_positions=
            data.valid_label_positions,

        research_fixture=
            identity.research_fixture
    )


def verify_frozen_thresholds(
    artifact,
    *,
    expected_identity,
    expected_policy_sha256,
    expected_record_sha256,
    expected_artifact_sha256,
    allow_fixture=False
):

    if not isinstance(
        artifact,
        FrozenThresholdArtifact
    ):

        raise ThresholdFreezingError(
            "Invalid frozen artifact."
        )

    if not isinstance(
        expected_identity,
        PredictionIdentity
    ):

        raise ThresholdFreezingError(
            "Expected prediction identity required."
        )

    if type(allow_fixture) is not bool:

        raise ThresholdFreezingError(
            "Invalid fixture permission."
        )

    for value, name in (
        (
            expected_policy_sha256,
            "expected policy"
        ),
        (
            expected_record_sha256,
            "expected prediction record"
        ),
        (
            expected_artifact_sha256,
            "expected artifact"
        )
    ):

        _validate_hash(value, name)

    if (
        artifact.research_fixture
        and not allow_fixture
    ):

        raise ThresholdFreezingError(
            "Synthetic artifact is not allowed."
        )

    comparisons = (
        (
            artifact.experiment_id,
            expected_identity.experiment_id
        ),
        (
            artifact.identity_sha256,
            expected_identity.sha256
        ),
        (
            artifact.checkpoint_sha256,
            expected_identity.checkpoint_sha256
        ),
        (
            artifact.configuration_sha256,
            expected_identity.configuration_sha256
        ),
        (
            artifact.pipeline_sha256,
            expected_identity.pipeline.sha256
        ),
        (
            artifact.research_fixture,
            expected_identity.research_fixture
        ),
        (
            artifact.optimization_policy_sha256,
            expected_policy_sha256
        ),
        (
            artifact.prediction_record_sha256,
            expected_record_sha256
        ),
        (
            artifact.artifact_sha256,
            expected_artifact_sha256
        )
    )

    if any(
        actual != expected
        for actual, expected in comparisons
    ):

        raise ThresholdFreezingError(
            "Frozen artifact identity mismatch."
        )

    return artifact


def save_frozen_thresholds(
    artifact,
    path,
    *,
    allow_fixture=False
):

    if not isinstance(
        artifact,
        FrozenThresholdArtifact
    ):

        raise ThresholdFreezingError(
            "Invalid frozen artifact."
        )

    if type(allow_fixture) is not bool:

        raise ThresholdFreezingError(
            "Invalid fixture permission."
        )

    if (
        artifact.research_fixture
        and not allow_fixture
    ):

        raise ThresholdFreezingError(
            "Synthetic artifact is not allowed."
        )

    path = Path(path)

    encoded = json.dumps(
        artifact.to_dict(),
        indent=2,
        sort_keys=True,
        allow_nan=False
    ) + "\n"

    try:

        with path.open(
            "x",
            encoding="utf-8",
            newline="\n"
        ) as file:

            file.write(encoded)

    except FileExistsError as error:

        raise ThresholdFreezingError(
            "Frozen threshold file already exists."
        ) from error

    return path


def load_frozen_thresholds(
    path,
    *,
    expected_identity,
    expected_policy_sha256,
    expected_record_sha256,
    expected_artifact_sha256,
    allow_fixture=False
):

    try:

        payload = json.loads(
            Path(path).read_text(
                encoding="utf-8"
            ),

            object_pairs_hook=
                _reject_duplicate_keys,

            parse_constant=
                _reject_json_constant
        )

        if type(payload) is not dict:

            raise ThresholdFreezingError(
                "Invalid artifact document."
            )

        artifact = FrozenThresholdArtifact(
            experiment_id=
                payload["experiment_id"],

            identity_sha256=
                payload["identity_sha256"],

            checkpoint_sha256=
                payload["checkpoint_sha256"],

            configuration_sha256=
                payload["configuration_sha256"],

            pipeline_sha256=
                payload["pipeline_sha256"],

            prediction_record_sha256=
                payload["prediction_record_sha256"],

            validation_indices_sha256=
                payload["validation_indices_sha256"],

            validation_targets_sha256=
                payload["validation_targets_sha256"],

            validation_mask_sha256=
                payload["validation_mask_sha256"],

            validation_probabilities_sha256=
                payload["validation_probabilities_sha256"],

            optimization_policy_sha256=
                payload["optimization_policy_sha256"],

            classes=tuple(payload["classes"]),

            threshold_cents=tuple(
                payload["threshold_cents"]
            ),

            optimized=tuple(
                payload["optimized"]
            ),

            fallback_reasons=tuple(
                payload["fallback_reasons"]
            ),

            positive_support=tuple(
                payload["positive_support"]
            ),

            negative_support=tuple(
                payload["negative_support"]
            ),

            validation_samples=
                payload["validation_samples"],

            valid_label_positions=
                payload["valid_label_positions"],

            research_fixture=
                payload["research_fixture"]
        )

        if canonical_sha256(payload) != canonical_sha256(
            artifact.to_dict()
        ):

            raise ThresholdFreezingError(
                "Artifact content mismatch."
            )

    except ThresholdFreezingError:
        raise

    except (
        OSError,
        UnicodeError,
        ValueError,
        TypeError,
        KeyError
    ) as error:

        raise ThresholdFreezingError(
            "Invalid frozen threshold file."
        ) from error

    return verify_frozen_thresholds(
        artifact,
        expected_identity=expected_identity,

        expected_policy_sha256=
            expected_policy_sha256,

        expected_record_sha256=
            expected_record_sha256,

        expected_artifact_sha256=
            expected_artifact_sha256,

        allow_fixture=allow_fixture
    )
