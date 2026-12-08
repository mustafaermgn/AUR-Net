import json
import math
from dataclasses import replace
from pathlib import Path
from statistics import quantiles

import numpy as np
import pytest

from aur_net.metrics.bootstrap_intervals import BootstrapIntervalsError
from aur_net.metrics.confidence_intervals import compute_percentile_interval
from aur_net.metrics.metric_vector import CLASSES, METRIC_POSITIONS
from aur_net.metrics.paired_alignment import build_canonical_records
from aur_net.metrics.paired_bootstrap_engine import run_validated_paired_bootstrap
from aur_net.metrics.paired_comparison import (
    _contrast_role,
    build_paired_comparison_report,
    interpret_difference_interval,
)
from aur_net.metrics.paired_prediction_validation import ExpectedPrediction, create_evaluation_prediction_record
from aur_net.metrics.prediction_provenance import (
    PredictionPipeline, build_prediction_identity, create_prediction_record, file_sha256,
)
from aur_net.metrics.threshold_freezing import freeze_thresholds
from aur_net.metrics.validation_guard import ValidationSplitGuard


CONFIGS = Path(__file__).resolve().parents[2] / "configs"
CONTRACT = json.loads((CONFIGS / "paired_bootstrap_contract_v1.json").read_text("utf-8"))
PREFERRED = CONTRACT["comparison"]["metric_directions"]


@pytest.mark.parametrize("metric", PREFERRED)
def test_nominal_direction_in_both_model_orders(metric):
    # The original point may lie outside its percentile interval.
    interval = compute_percentile_interval(-0.1, np.full(2000, 0.2))
    reverse = compute_percentile_interval(0.1, np.full(2000, -0.2))
    higher = PREFERRED[metric] == "higher"
    assert interpret_difference_interval(metric, interval) == ("favors_candidate" if higher else "favors_reference")
    assert interpret_difference_interval(metric, reverse) == ("favors_reference" if higher else "favors_candidate")


@pytest.mark.parametrize("low,high", [(-0.3, 0.1), (0, 0.3), (-0.3, 0), (0, 0)])
def test_zero_inclusive(low, high):
    interval = compute_percentile_interval(0.1, np.repeat([low, high], 1000))
    assert interpret_difference_interval("nll", interval) == "unresolved"


def test_undefined_and_unknown_metric():
    for point, draws in [(np.nan, np.ones(2000)), (0.3, np.full(2000, np.nan))]:
        interval = compute_percentile_interval(point, draws)
        assert interpret_difference_interval("average_precision", interval) == "undefined"
    with pytest.raises(ValueError, match="Unknown metric"):
        interpret_difference_interval("ap_typo", interval)


@pytest.mark.parametrize("pair", [
    ("e07_aur_net", "e00_baseline"), ("e00_baseline", "e07_aur_net"),
    ("e01_anatomy", "e00_baseline"), ("e07_aur_net", "e02_uncertainty"),
])
def test_prespecified_family(pair):
    spec = CONTRACT["comparison"]
    primary_pair = pair == (spec["primary_candidate"], spec["primary_reference"])
    for position in METRIC_POSITIONS:
        name = f"{position.aggregation}_{position.metric_name}"
        expected = "exploratory"
        if primary_pair and name == spec["primary_metric"]:
            expected = "primary"
        elif primary_pair and name == spec["secondary_metric"]:
            expected = "secondary"
        assert _contrast_role(pair, position) == expected


def make_verified_run(work):
    # Freeze thresholds on synthetic validation records, separate from evaluation.
    validation_targets = np.tile(np.arange(8, dtype=np.uint8)[:, None] % 2, (1, len(CLASSES)))
    indices = np.arange(len(validation_targets), dtype=np.int32)
    validation_mask = np.ones_like(validation_targets, dtype=bool)
    hashes = {}
    for key, filename, values in [
        ("indices", "validate_indices", indices),
        ("targets", "evaluation_targets", validation_targets),
        ("mask", "evaluation_mask", validation_mask),
    ]:
        path = work / f"{filename}.npy"
        np.save(path, values)
        hashes[key] = file_sha256(path)
    guard = ValidationSplitGuard(work, expected_hashes=hashes, expected_count=len(indices))
    policy_sha = file_sha256(CONFIGS / "threshold_optimization_contract_v1.json")

    sizes = [2, 3, 4, 2, 3, 4]
    cluster = np.repeat(np.arange(len(sizes)), sizes)
    within_cluster = np.concatenate([np.arange(n) for n in sizes])
    targets = ((within_cluster[:, None] + np.arange(len(CLASSES))) % 2).astype(np.uint8)
    targets[:, -1] = 0
    mask = np.ones_like(targets, dtype=bool)
    mask[:, -1] = False
    records = dict(
        dataset_id="paired_comparison_research_fixture",
        evaluation_policy="explicit_positive_negative_only",
        classes=tuple(CLASSES),
        record_ids=np.array([f"r{i:02d}" for i in range(len(targets))]),
        patient_ids=np.array([f"p{i}" for i in cluster]),
        targets=targets, evaluation_mask=mask,
    )
    canonical = build_canonical_records(**records)
    rng = np.random.default_rng(17)
    candidate, reference = rng.uniform(0.03, 0.97, (2, *targets.shape))
    error = 0.1 + cluster * 0.04
    candidate[:, 0] = np.where(targets[:, 0], 1 - error, error)
    reference[:, 0] = np.where(targets[:, 0], 0.25, 0.75)
    candidate[:, 1] = 0.1
    candidate[0, 1] = 0.9  # A predicted positive for class 1 exists in just one cluster.

    def artifact(name, scores):
        checkpoint = work / f"{name}.fixture"
        checkpoint.write_bytes(name.encode("ascii"))
        config = CONFIGS / "experiments" / f"{name}.json"
        identity = build_prediction_identity(
            experiment_id=name, checkpoint_path=checkpoint, configuration_path=config,
            pipeline=PredictionPipeline("deterministic", "uncalibrated", 1, 42), research_fixture=True,
        )
        validation = create_prediction_record(
            guard=guard, identity=identity, split="validate", indices=indices,
            targets=validation_targets, evaluation_mask=validation_mask,
            probabilities=rng.random(validation_targets.shape),
        )
        frozen = freeze_thresholds(
            validation, guard=guard, expected_identity=identity,
            optimization_policy_sha256=policy_sha, allow_fixture=True,
        )
        record = create_evaluation_prediction_record(
            canonical, identity=identity, threshold_artifact=frozen,
            payload=dict(**records, probabilities=scores, thresholds=np.array(frozen.thresholds)),
        )
        expected = ExpectedPrediction(
            identity=identity, threshold_policy_sha256=policy_sha,
            validation_record_sha256=validation.record_sha256,
            threshold_artifact_sha256=frozen.artifact_sha256, evaluation_record_sha256=record.record_sha256,
        )
        return dict(record=record, expected=expected, threshold_artifact=frozen, checkpoint_path=checkpoint,
                    configuration_path=config, calibration_path=None)

    left = artifact("e07_aur_net", candidate)
    right = artifact("e00_baseline", reference)
    engine = run_validated_paired_bootstrap(canonical, candidate=left, reference=right, allow_fixture=True)
    return engine, left["record"], right["record"]


@pytest.fixture(scope="module")
def verified_run(tmp_path_factory):
    return make_verified_run(tmp_path_factory.mktemp("paired-inputs"))


def test_verified_report_and_independent_patient_draws(verified_run, tmp_path):
    engine, candidate, reference = verified_run
    report = build_paired_comparison_report(engine, candidate=candidate, reference=reference)
    path = tmp_path / "paired_comparison_fixture_v1.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    report = json.loads(path.read_text("utf-8"))
    rows = report["intervals"]
    assert len(rows) == 88
    assert [r["key"] for r in rows] == [p.key for p in METRIC_POSITIONS]
    assert [r["key"] for r in rows if r["contrast_role"] == "primary"] == ["macro/average_precision"]
    assert [r["key"] for r in rows if r["contrast_role"] == "secondary"] == ["macro/auroc"]
    assert report["research_fixture"] and report["artifact_integrity_verified"]
    assert report["candidate"] == candidate.to_dict() and report["reference"] == reference.to_dict()
    assert report["fixed_macro_support"] == engine.fixed_macro_support.to_dict()
    assert report["sampling_sha256"] == engine.sampling_sha256
    assert report["prediction_origin_attested"] is False
    assert report["multiplicity_adjusted"] is CONTRACT["multiplicity"]["nominal_intervals_are_adjusted"]
    for key in ("includes_training_seed_variability", "equivalence_claim_allowed", "clinical_superiority_claim_allowed"):
        assert report[key] is False

    for i, row in enumerate(rows):
        c, r = engine.candidate_point_estimates[i], engine.reference_point_estimates[i]
        assert row["candidate_estimate"] == (float(c) if math.isfinite(c) else None)
        assert row["reference_estimate"] == (float(r) if math.isfinite(r) else None)
        delta = c - r
        interval = row["interval"]
        assert interval["point_estimate"] == (float(delta) if math.isfinite(delta) else None)
        values = [float(a - b) for a, b in zip(
            engine.candidate_replicate_metrics[:, i], engine.reference_replicate_metrics[:, i]
        ) if math.isfinite(a) and math.isfinite(b)]
        assert interval["valid_replicates"] == len(values)
        assert row["better_value"] == PREFERRED[row["metric_name"]]
        if interval["point_estimate"] is None or len(values) < 1900:
            assert row["nominal_direction"] == "undefined"
            assert interval["lower"] is None and interval["upper"] is None
        else:
            cutoffs = quantiles(values, n=40, method="inclusive")
            np.testing.assert_allclose([interval["lower"], interval["upper"]],
                                       [cutoffs[0], cutoffs[-1]], rtol=0, atol=1e-12)

    # Reconstruct one metric from original predictions and independent cluster draws.
    records = candidate.prediction.records
    patients, counts = np.unique(records.patient_ids, return_counts=True)
    label = records.targets[:, 0]
    loss_delta = (candidate.prediction.probabilities[:, 0] - label) ** 2
    loss_delta -= (reference.prediction.probabilities[:, 0] - label) ** 2
    sums = np.array([loss_delta[records.patient_ids == patient].sum() for patient in patients])
    draws = np.random.Generator(np.random.PCG64(42)).integers(len(patients), size=(2000, len(patients)))
    independent = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    cutoffs = quantiles(independent.tolist(), n=40, method="inclusive")
    keyed = {row["key"]: row for row in rows}
    brier = keyed["per_class/Atelectasis/brier_score"]
    assert brier["nominal_direction"] == "favors_candidate"
    np.testing.assert_allclose(
        [brier["interval"][k] for k in ("point_estimate", "lower", "upper")],
        [loss_delta.mean(), cutoffs[0], cutoffs[-1]], rtol=0, atol=1e-12,
    )
    assert keyed["per_class/Cardiomegaly/precision"]["interval"]["undefined_reason"] == "insufficient_valid_replicates"
    assert keyed["per_class/Pleural Effusion/nll"]["interval"]["undefined_reason"] == "undefined_point_estimate"


def test_model_labels_are_bound_to_verified_records(verified_run):
    engine, candidate, reference = verified_run
    for wrong in (reference, replace(candidate, identity=reference.identity)):
        with pytest.raises(BootstrapIntervalsError, match="record does not match"):
            build_paired_comparison_report(engine, candidate=wrong, reference=reference)
    with pytest.raises(BootstrapIntervalsError, match="artifact-verified"):
        build_paired_comparison_report(replace(engine, artifact_integrity_verified=False),
                                      candidate=candidate, reference=reference)
