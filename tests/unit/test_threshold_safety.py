import json

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

from aur_net.metrics.masked import CLASSES

from aur_net.metrics.validation_guard import (
    ValidationGuardError,
    ValidationSplitGuard
)

from aur_net.metrics.prediction_provenance import (
    PredictionIdentity,
    PredictionPipeline,
    PredictionProvenanceError,
    build_prediction_identity,
    canonical_sha256,
    create_prediction_record,
    file_sha256,
    verify_prediction_record
)

from aur_net.metrics.threshold_freezing import (
    ThresholdFreezingError,
    freeze_thresholds,
    load_frozen_thresholds,
    save_frozen_thresholds,
    verify_frozen_thresholds
)

from aur_net.metrics.threshold_optimization import (
    optimize_multilabel_thresholds
)

from aur_net.metrics.multilabel import (
    compute_masked_multilabel_metrics
)


@pytest.fixture
def research(tmp_path):

    labels_root = tmp_path / "labels"
    labels_root.mkdir()

    rng = np.random.default_rng(42)

    n = 60

    indices = np.arange(
        20, 20 + n,
        dtype=np.int32
    )

    all_targets = np.zeros(
        (100, 6),
        dtype=np.uint8
    )

    all_mask = np.zeros(
        (100, 6),
        dtype=bool
    )

    targets = np.tile(
        np.array(
            [0] * 30 + [1] * 30,
            dtype=np.uint8
        )[:, None],
        (1, 6)
    )

    mask = np.ones(
        (n, 6),
        dtype=bool
    )

    mask[9:30, 0] = False

    targets[~mask] = 0

    all_targets[indices] = targets
    all_mask[indices] = mask

    probabilities = rng.random(
        (n, 6)
    ).astype(np.float64)

    paths = {
        "indices":
            labels_root / "validate_indices.npy",

        "targets":
            labels_root / "evaluation_targets.npy",

        "mask":
            labels_root / "evaluation_mask.npy"
    }

    np.save(paths["indices"], indices)
    np.save(paths["targets"], all_targets)
    np.save(paths["mask"], all_mask)

    hashes = {
        name: file_sha256(path)
        for name, path in paths.items()
    }

    guard = ValidationSplitGuard(
        labels_root,
        expected_hashes=hashes,
        expected_count=n
    )

    checkpoint = tmp_path / "checkpoint.fixture"
    checkpoint.write_bytes(b"synthetic-checkpoint")

    configuration = tmp_path / "configuration.json"

    configuration.write_text(
        '{"experiment":"synthetic"}',
        encoding="utf-8"
    )

    pipeline = PredictionPipeline(
        prediction_mode="deterministic",
        calibration_mode="uncalibrated",
        mc_samples=1,
        seed=42
    )

    identity = build_prediction_identity(
        experiment_id="synthetic_baseline",
        checkpoint_path=checkpoint,
        configuration_path=configuration,
        pipeline=pipeline,
        research_fixture=True
    )

    data = {
        "split": "validate",
        "indices": indices,
        "targets": targets,
        "probabilities": probabilities,
        "evaluation_mask": mask
    }

    record = create_prediction_record(
        guard=guard,
        identity=identity,
        **data
    )

    policy_hash = canonical_sha256({
        "objective": "f1",
        "minimum_positive_support": 10,
        "minimum_negative_support": 10,
        "grid": list(range(1, 100))
    })

    return {
        "root": labels_root,
        "paths": paths,
        "hashes": hashes,
        "guard": guard,
        "identity": identity,
        "pipeline": pipeline,
        "checkpoint": checkpoint,
        "configuration": configuration,
        "data": data,
        "record": record,
        "policy_hash": policy_hash
    }


def freeze(research):

    return freeze_thresholds(
        research["record"],
        guard=research["guard"],
        expected_identity=research["identity"],
        optimization_policy_sha256=research["policy_hash"],
        allow_fixture=True
    )


def verification_arguments(research, artifact):

    return {
        "expected_identity": research["identity"],
        "expected_policy_sha256": research["policy_hash"],
        "expected_record_sha256":
            research["record"].record_sha256,
        "expected_artifact_sha256":
            artifact.to_dict()["artifact_sha256"],
        "allow_fixture": True
    }


def test_valid_validation_record(research):

    verified = research["guard"].verify(
        **research["data"]
    )

    assert verified.split == "validate"
    assert verified.sample_count == 60
    assert verified.valid_label_positions == 339
    assert tuple(verified.classes) == tuple(CLASSES)


@pytest.mark.parametrize(
    "split",
    [
        "train",
        "test",
        "external_test",
        "expert_test",
        "validation",
        "val",
        "Validate",
        "",
        None
    ]
)
def test_forbidden_validation_split(research, split):

    data = dict(research["data"])
    data["split"] = split

    with pytest.raises(ValidationGuardError):
        research["guard"].verify(**data)


@pytest.mark.parametrize(
    "kind",
    [
        "missing",
        "duplicate",
        "foreign",
        "negative",
        "float",
        "boolean",
        "matrix"
    ]
)
def test_invalid_validation_indices(research, kind):

    data = dict(research["data"])
    indices = data["indices"].copy()

    if kind == "missing":
        indices = indices[:-1]

    elif kind == "duplicate":
        indices[0] = indices[1]

    elif kind == "foreign":
        indices[0] = 0

    elif kind == "negative":
        indices[0] = -1

    elif kind == "float":
        indices = indices.astype(np.float64)

    elif kind == "boolean":
        indices = indices.astype(bool)

    elif kind == "matrix":
        indices = indices[:, None]

    data["indices"] = indices

    with pytest.raises(ValidationGuardError):
        research["guard"].verify(**data)


@pytest.mark.parametrize("seed", range(10))
def test_canonical_validation_order(research, seed):

    data = research["data"]

    original = research["guard"].verify(**data)

    order = np.random.default_rng(
        seed
    ).permutation(60)

    shuffled = {
        "split": "validate",
        "indices": data["indices"][order],
        "targets": data["targets"][order],
        "probabilities": data["probabilities"][order],
        "evaluation_mask":
            data["evaluation_mask"][order]
    }

    verified = research["guard"].verify(
        **shuffled
    )

    assert verified.to_dict() == original.to_dict()

    np.testing.assert_array_equal(
        verified.probabilities,
        original.probabilities
    )


@pytest.mark.parametrize(
    "field",
    [
        "indices",
        "targets",
        "probabilities",
        "evaluation_mask"
    ]
)
def test_verified_array_immutability(research, field):

    verified = research["guard"].verify(
        **research["data"]
    )

    array = getattr(verified, field)

    assert not array.flags.writeable

    with pytest.raises(ValueError):
        array.setflags(write=True)


@pytest.mark.parametrize(
    "field",
    ["indices", "targets", "mask"]
)
def test_reference_file_hash_mismatch(research, field):

    path = research["paths"][field]

    with path.open("ab") as file:
        file.write(b"tampered")

    with pytest.raises(ValidationGuardError):

        ValidationSplitGuard(
            research["root"],
            expected_hashes=research["hashes"],
            expected_count=60
        )


def test_validation_mask_tampering(research):

    data = dict(research["data"])

    mask = data["evaluation_mask"].copy()

    mask[0, 0] = not mask[0, 0]

    data["evaluation_mask"] = mask

    with pytest.raises(ValidationGuardError):
        research["guard"].verify(**data)


def test_active_validation_target_tampering(research):

    data = dict(research["data"])

    targets = data["targets"].copy()

    targets[0, 0] = 1 - targets[0, 0]

    data["targets"] = targets

    with pytest.raises(ValidationGuardError):
        research["guard"].verify(**data)


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf, -0.1, 1.1]
)
def test_invalid_validation_probability(research, value):

    data = dict(research["data"])

    probabilities = data["probabilities"].copy()

    probabilities[0, 0] = value

    data["probabilities"] = probabilities

    with pytest.raises(ValidationGuardError):
        research["guard"].verify(**data)


@pytest.mark.parametrize(
    "mode,calibration,samples,seed,digest",
    [
        ("unknown", "uncalibrated", 1, 42, None),
        ("deterministic", "unknown", 1, 42, None),
        ("deterministic", "uncalibrated", 2, 42, None),
        ("mc_dropout", "uncalibrated", 1, 42, None),
        ("mc_dropout", "uncalibrated", 0, 42, None),
        ("deterministic", "uncalibrated", 1, -1, None),
        ("deterministic", "uncalibrated", 1, 2**32, None),
        ("deterministic", "temperature_scaling", 1, 42, None),
        ("deterministic", "uncalibrated", 1, 42, "a" * 64),
        ("deterministic", "temperature_scaling", 1, 42, "bad")
    ]
)
def test_invalid_prediction_pipeline(
    mode,
    calibration,
    samples,
    seed,
    digest
):

    with pytest.raises(PredictionProvenanceError):

        PredictionPipeline(
            prediction_mode=mode,
            calibration_mode=calibration,
            mc_samples=samples,
            seed=seed,
            calibration_sha256=digest
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("experiment_id", ""),
        ("experiment_id", "../experiment"),
        ("experiment_id", "a b"),
        ("checkpoint_sha256", "invalid"),
        ("configuration_sha256", "invalid"),
        ("checkpoint_sha256", "A" * 64),
        ("research_fixture", 1)
    ]
)
def test_invalid_prediction_identity(
    research,
    field,
    value
):

    with pytest.raises(PredictionProvenanceError):

        replace(
            research["identity"],
            **{field: value}
        )


def test_prediction_pipeline_identity_separation():

    digest = "a" * 64

    pipelines = [
        PredictionPipeline(
            "deterministic", "uncalibrated", 1, 42
        ),

        PredictionPipeline(
            "mc_dropout", "uncalibrated", 20, 42
        ),

        PredictionPipeline(
            "deterministic",
            "temperature_scaling",
            1, 42, digest
        ),

        PredictionPipeline(
            "mc_dropout",
            "temperature_scaling",
            20, 42, digest
        )
    ]

    assert len({
        pipeline.sha256
        for pipeline in pipelines
    }) == 4


@pytest.mark.parametrize(
    "field",
    ["checkpoint", "configuration"]
)
def test_model_file_change_detected(research, field):

    path = research[field]

    with path.open("ab") as file:
        file.write(b"changed")

    changed = build_prediction_identity(
        experiment_id="synthetic_baseline",
        checkpoint_path=research["checkpoint"],
        configuration_path=research["configuration"],
        pipeline=research["pipeline"],
        research_fixture=True
    )

    assert changed.sha256 != research["identity"].sha256


def test_calibration_file_integrity(research, tmp_path):

    path = tmp_path / "calibration.json"

    path.write_text(
        '{"temperature":1.5}',
        encoding="utf-8"
    )

    pipeline = PredictionPipeline(
        "deterministic",
        "temperature_scaling",
        1,
        42,
        file_sha256(path)
    )

    arguments = {
        "experiment_id": "synthetic_calibrated",
        "checkpoint_path": research["checkpoint"],
        "configuration_path": research["configuration"],
        "pipeline": pipeline,
        "calibration_path": path,
        "research_fixture": True
    }

    identity = build_prediction_identity(**arguments)

    assert identity.pipeline == pipeline

    path.write_text(
        '{"temperature":2.0}',
        encoding="utf-8"
    )

    with pytest.raises(PredictionProvenanceError):
        build_prediction_identity(**arguments)


def test_prediction_record_verification(research):

    verified = verify_prediction_record(
        research["record"],
        guard=research["guard"],
        expected_identity=research["identity"],
        allow_fixture=True
    )

    assert (
        verified.record_sha256
        == research["record"].record_sha256
    )


def test_prediction_fixture_rejected_by_default(research):

    with pytest.raises(PredictionProvenanceError):

        verify_prediction_record(
            research["record"],
            guard=research["guard"],
            expected_identity=research["identity"]
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("experiment_id", "other_experiment"),
        ("checkpoint_sha256", "b" * 64),
        ("configuration_sha256", "c" * 64),
        ("research_fixture", False)
    ]
)
def test_cross_identity_record_rejection(
    research,
    field,
    value
):

    changed = replace(
        research["identity"],
        **{field: value}
    )

    with pytest.raises(PredictionProvenanceError):

        verify_prediction_record(
            research["record"],
            guard=research["guard"],
            expected_identity=changed,
            allow_fixture=True
        )


def test_prediction_record_digest_tampering(research):

    changed = replace(
        research["record"],
        record_sha256="0" * 64
    )

    with pytest.raises(PredictionProvenanceError):

        verify_prediction_record(
            changed,
            guard=research["guard"],
            expected_identity=research["identity"],
            allow_fixture=True
        )


@pytest.mark.parametrize("seed", range(10))
def test_prediction_record_permutation(research, seed):

    data = research["data"]

    order = np.random.default_rng(
        seed
    ).permutation(60)

    shuffled = create_prediction_record(
        guard=research["guard"],
        identity=research["identity"],
        split="validate",
        indices=data["indices"][order],
        targets=data["targets"][order],
        probabilities=data["probabilities"][order],
        evaluation_mask=data["evaluation_mask"][order]
    )

    assert (
        shuffled.record_sha256
        == research["record"].record_sha256
    )


@pytest.mark.parametrize("row", range(10))
def test_prediction_digest_change(research, row):

    data = dict(research["data"])

    probabilities = data["probabilities"].copy()

    probabilities[row, 1] = (
        1.0 - probabilities[row, 1]
    )

    data["probabilities"] = probabilities

    changed = create_prediction_record(
        guard=research["guard"],
        identity=research["identity"],
        **data
    )

    assert (
        changed.record_sha256
        != research["record"].record_sha256
    )


def test_frozen_threshold_optimization_agreement(research):

    artifact = freeze(research)

    data = research["data"]

    direct = optimize_multilabel_thresholds(
        data["targets"],
        data["probabilities"],
        data["evaluation_mask"]
    )

    np.testing.assert_array_equal(
        np.asarray(
            artifact.threshold_cents,
            dtype=np.float64
        ) / 100,
        direct.thresholds
    )

    assert artifact.optimized[0] is False
    assert artifact.threshold_cents[0] == 50

    assert artifact.fallback_reasons[0] == (
        "insufficient_negative_support"
    )

    assert artifact.validation_samples == 60
    assert artifact.valid_label_positions == 339


def test_frozen_artifact_immutability(research):

    artifact = freeze(research)

    assert isinstance(
        artifact.threshold_cents,
        tuple
    )

    with pytest.raises(FrozenInstanceError):

        artifact.threshold_cents = (50,) * 6


def test_frozen_artifact_payload_independence(research):

    artifact = freeze(research)

    original = artifact.to_dict()

    changed = artifact.to_dict()

    changed["threshold_cents"][0] = 99

    assert artifact.to_dict() == original


def test_frozen_threshold_roundtrip(research, tmp_path):

    artifact = freeze(research)

    path = tmp_path / "thresholds.json"

    save_frozen_thresholds(
        artifact,
        path,
        allow_fixture=True
    )

    loaded = load_frozen_thresholds(
        path,
        **verification_arguments(
            research,
            artifact
        )
    )

    assert loaded.to_dict() == artifact.to_dict()


def test_frozen_threshold_overwrite_rejected(
    research,
    tmp_path
):

    artifact = freeze(research)

    path = tmp_path / "thresholds.json"

    save_frozen_thresholds(
        artifact,
        path,
        allow_fixture=True
    )

    before = path.read_bytes()

    with pytest.raises(ThresholdFreezingError):

        save_frozen_thresholds(
            artifact,
            path,
            allow_fixture=True
        )

    assert path.read_bytes() == before


def test_freezing_fixture_rejected_by_default(research):

    with pytest.raises(ThresholdFreezingError):

        freeze_thresholds(
            research["record"],
            guard=research["guard"],
            expected_identity=research["identity"],
            optimization_policy_sha256=research["policy_hash"]
        )


def test_saving_fixture_rejected_by_default(
    research,
    tmp_path
):

    artifact = freeze(research)

    path = tmp_path / "thresholds.json"

    with pytest.raises(ThresholdFreezingError):

        save_frozen_thresholds(
            artifact,
            path
        )

    assert not path.exists()


def test_loading_fixture_rejected_by_default(
    research,
    tmp_path
):

    artifact = freeze(research)

    path = tmp_path / "thresholds.json"

    save_frozen_thresholds(
        artifact,
        path,
        allow_fixture=True
    )

    arguments = verification_arguments(
        research,
        artifact
    )

    arguments.pop("allow_fixture")

    with pytest.raises(ThresholdFreezingError):

        load_frozen_thresholds(
            path,
            **arguments
        )


@pytest.mark.parametrize(
    "field",
    [
        "expected_policy_sha256",
        "expected_record_sha256",
        "expected_artifact_sha256"
    ]
)
def test_external_digest_mismatch(research, field):

    artifact = freeze(research)

    arguments = verification_arguments(
        research,
        artifact
    )

    arguments[field] = "0" * 64

    with pytest.raises(ThresholdFreezingError):

        verify_frozen_thresholds(
            artifact,
            **arguments
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("experiment_id", "another_experiment"),
        ("checkpoint_sha256", "b" * 64),
        ("configuration_sha256", "c" * 64)
    ]
)
def test_cross_experiment_artifact_rejection(
    research,
    field,
    value
):

    artifact = freeze(research)

    arguments = verification_arguments(
        research,
        artifact
    )

    arguments["expected_identity"] = replace(
        research["identity"],
        **{field: value}
    )

    with pytest.raises(ThresholdFreezingError):

        verify_frozen_thresholds(
            artifact,
            **arguments
        )


def test_calibration_pipeline_artifact_mismatch(research):

    artifact = freeze(research)

    arguments = verification_arguments(
        research,
        artifact
    )

    pipeline = PredictionPipeline(
        "deterministic",
        "temperature_scaling",
        1,
        42,
        "a" * 64
    )

    arguments["expected_identity"] = replace(
        research["identity"],
        pipeline=pipeline
    )

    with pytest.raises(ThresholdFreezingError):

        verify_frozen_thresholds(
            artifact,
            **arguments
        )


@pytest.mark.parametrize(
    "content",
    [
        "",
        "{",
        "[]",
        "null",
        '{"artifact_sha256":NaN}',
        '{"artifact_sha256":Infinity}',
        '{"artifact_sha256":"a","artifact_sha256":"b"}'
    ]
)
def test_malformed_artifact_json(
    research,
    tmp_path,
    content
):

    artifact = freeze(research)

    path = tmp_path / "malformed.json"

    path.write_text(
        content,
        encoding="utf-8"
    )

    with pytest.raises(ThresholdFreezingError):

        load_frozen_thresholds(
            path,
            **verification_arguments(
                research,
                artifact
            )
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("experiment_id", "tampered"),
        ("checkpoint_sha256", "0" * 64),
        ("configuration_sha256", "0" * 64),
        ("pipeline_sha256", "0" * 64),
        ("prediction_record_sha256", "0" * 64),
        ("optimization_policy_sha256", "0" * 64),
        ("validation_samples", 999),
        ("threshold_cents", [99] * 6)
    ]
)
def test_artifact_json_tampering(
    research,
    tmp_path,
    field,
    value
):

    artifact = freeze(research)

    payload = artifact.to_dict()

    payload[field] = value

    path = tmp_path / "tampered.json"

    path.write_text(
        json.dumps(payload, allow_nan=False),
        encoding="utf-8"
    )

    with pytest.raises(ThresholdFreezingError):

        load_frozen_thresholds(
            path,
            **verification_arguments(
                research,
                artifact
            )
        )


def test_recomputed_artifact_hash_rejected(
    research,
    tmp_path
):

    artifact = freeze(research)

    changed = replace(
        artifact,
        threshold_cents=(
            artifact.threshold_cents[0],
            99 if artifact.threshold_cents[1] != 99 else 98,
            *artifact.threshold_cents[2:]
        )
    )

    path = tmp_path / "recomputed.json"

    save_frozen_thresholds(
        changed,
        path,
        allow_fixture=True
    )

    assert (
        changed.to_dict()["artifact_sha256"]
        != artifact.to_dict()["artifact_sha256"]
    )

    with pytest.raises(ThresholdFreezingError):

        load_frozen_thresholds(
            path,
            **verification_arguments(
                research,
                artifact
            )
        )


def test_frozen_evaluation_without_refit(
    research,
    monkeypatch
):

    artifact = freeze(research)

    before = artifact.to_dict()

    import aur_net.metrics.threshold_optimization as module

    def forbidden(*args, **kwargs):

        raise AssertionError(
            "Threshold refitting during evaluation"
        )

    monkeypatch.setattr(
        module,
        "optimize_multilabel_thresholds",
        forbidden
    )

    rng = np.random.default_rng(2027)

    targets = rng.integers(
        0, 2,
        size=(100, 6),
        dtype=np.uint8
    )

    probabilities = rng.random((100, 6))

    mask = np.ones(
        (100, 6),
        dtype=bool
    )

    thresholds = np.asarray(
        artifact.threshold_cents,
        dtype=np.float64
    ) / 100

    result = compute_masked_multilabel_metrics(
        targets,
        probabilities,
        mask,
        thresholds
    )

    np.testing.assert_array_equal(
        np.asarray(result.thresholds),
        thresholds
    )

    assert artifact.to_dict() == before


def test_strict_json_serialization(research):

    artifact = freeze(research)

    for payload in (
        research["identity"].to_dict(),
        research["record"].to_dict(),
        artifact.to_dict()
    ):

        serialized = json.dumps(
            payload,
            allow_nan=False
        )

        assert json.loads(serialized) == payload


def test_artifact_repeatability(research):

    first = freeze(research)
    second = freeze(research)

    assert first.to_dict() == second.to_dict()
