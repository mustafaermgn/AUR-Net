import json
import math
from dataclasses import replace
from statistics import quantiles

import numpy as np
import pytest

from aur_net.metrics.bootstrap_intervals import BootstrapIntervalsError
from aur_net.metrics.metric_vector import CLASSES, METRIC_POSITIONS, VECTOR_SIZE, metric_position
from aur_net.metrics.paired_alignment import align_paired_predictions, build_canonical_records
from aur_net.metrics.paired_bootstrap_engine import run_paired_bootstrap
from aur_net.metrics.paired_bootstrap_intervals import (
    compute_paired_difference_intervals,
    integrate_paired_bootstrap_intervals,
)


def arrays():
    return np.zeros(VECTOR_SIZE), np.zeros((2000, VECTOR_SIZE))


@pytest.mark.parametrize("valid", [0, 1899, 1900, 2000])
def test_validity_is_per_difference(valid):
    points, draws = arrays()
    draws[:valid, 0] = -0.25
    draws[valid:, 0] = np.nan
    points[1] = np.nan

    result = compute_paired_difference_intervals(points, draws)
    interval = result.get_position(0).interval
    assert interval.valid_replicates == valid
    assert interval.undefined_replicates == 2000 - valid
    assert interval.minimum_required_replicates == 1900
    if valid >= 1900:
        assert (interval.lower, interval.upper) == (-0.25, -0.25)
        assert not interval.contains_point_estimate
        assert interval.point_estimate == 0
    else:
        assert interval.undefined_reason == "insufficient_valid_replicates"
        assert math.isnan(interval.lower) and math.isnan(interval.upper)

    undefined = result.get_position(1).interval
    assert undefined.undefined_reason == "undefined_point_estimate"
    assert undefined.valid_replicates == 2000
    assert undefined.to_dict()["point_estimate"] is None
    assert undefined.to_dict()["lower"] is None and undefined.to_dict()["upper"] is None
    identical = result.get_position(2).interval
    assert (identical.lower, identical.upper) == (0, 0)
    json.dumps(result.to_dict(), allow_nan=False)


def test_signed_intervals_reverse_including_unbounded_nll():
    rng = np.random.default_rng(17)
    points = rng.uniform(-1, 1, VECTOR_SIZE)
    draws = rng.uniform(-1, 1, (2000, VECTOR_SIZE))
    points[0] = -1.0
    draws[0, 0] = 1.0
    for position in METRIC_POSITIONS:
        if position.metric_name == "nll":
            points[position.index] = -2.5
            draws[:, position.index] -= 3
    draws[::25] = np.nan

    forward = compute_paired_difference_intervals(points, draws)
    backward = compute_paired_difference_intervals(-points, -draws)
    for position in METRIC_POSITIONS:
        col = position.index
        interval = forward.get_position(col).interval
        reverse = backward.get_position(col).interval
        assert interval.defined and reverse.defined
        assert interval.point_estimate == -reverse.point_estimate
        assert interval.valid_replicates == reverse.valid_replicates == 1920
        np.testing.assert_allclose(
            [interval.lower, interval.upper], [-reverse.upper, -reverse.lower],
            atol=1e-12, rtol=0,
        )
        if position.metric_name == "nll":
            assert interval.upper < -1 and reverse.lower > 1


@pytest.mark.parametrize("value", [-1.00001, 1.00001])
@pytest.mark.parametrize("which", ["point", "replicate"])
def test_rejects_out_of_range_bounded_differences(value, which):
    points, draws = arrays()
    col = metric_position("macro", "average_precision")
    if which == "point":
        points[col] = value
    else:
        draws[0, col] = value
    with pytest.raises(BootstrapIntervalsError, match="macro/average_precision"):
        compute_paired_difference_intervals(points, draws)


@pytest.mark.parametrize("invalid", ["count", "size", "dtype", "infinity"])
def test_rejects_invalid_difference_arrays(invalid):
    points, draws = arrays()
    if invalid == "count":
        draws = draws[:-1]
    elif invalid == "size":
        points = points[:-1]
    elif invalid == "dtype":
        draws = draws.astype(np.float32)
    else:
        draws[0, -1] = np.inf
    with pytest.raises(BootstrapIntervalsError):
        compute_paired_difference_intervals(points, draws)


def synthetic_pair():
    # Class 0 has positives in just one cluster. The final class is unlabelled.
    targets = np.tile(np.arange(12, dtype=np.uint8)[:, None] % 2, (1, len(CLASSES)))
    targets[:, 0] = 0
    targets[1, 0] = 1
    targets[:, -1] = 0
    mask = np.ones_like(targets, dtype=bool)
    mask[:, -1] = False
    records = dict(
        dataset_id="paired_interval_test",
        evaluation_policy="explicit_positive_negative_only",
        classes=tuple(CLASSES),
        record_ids=np.array([f"r{i:02d}" for i in range(len(targets))]),
        patient_ids=np.array([f"p{i // 2}" for i in range(len(targets))]),
        targets=targets,
        evaluation_mask=mask,
    )
    rng = np.random.default_rng(19)
    return align_paired_predictions(
        build_canonical_records(**records),
        candidate=dict(**records, probabilities=rng.random(targets.shape),
                       thresholds=np.full(len(CLASSES), 0.45)),
        reference=dict(**records, probabilities=rng.random(targets.shape),
                       thresholds=np.full(len(CLASSES), 0.65)),
    )


def test_full_paired_engine_against_independent_percentiles():
    engine = run_paired_bootstrap(synthetic_pair())
    result = integrate_paired_bootstrap_intervals(engine)
    assert result.metric_count == 88
    assert 0 < result.defined_count < result.metric_count
    for position in METRIC_POSITIONS:
        interval = result.get_metric(
            position.aggregation, position.metric_name, position.class_name
        ).interval
        col = position.index
        expected_point = engine.candidate_point_estimates[col] - engine.reference_point_estimates[col]
        np.testing.assert_equal(interval.point_estimate, expected_point)
        # Build paired differences from the two model columns before ranking them.
        paired = [
            float(a - b) for a, b in zip(
                engine.candidate_replicate_metrics[:, col], engine.reference_replicate_metrics[:, col]
            ) if math.isfinite(a) and math.isfinite(b)
        ]
        assert interval.valid_replicates == len(paired)
        assert interval.undefined_replicates == 2000 - len(paired)
        if math.isnan(expected_point):
            assert interval.undefined_reason == "undefined_point_estimate"
        elif len(paired) < 1900:
            assert interval.undefined_reason == "insufficient_valid_replicates"
        else:
            assert interval.defined
            cutoffs = quantiles(paired, n=40, method="inclusive")
            np.testing.assert_allclose(
                [interval.lower, interval.upper], [cutoffs[0], cutoffs[-1]],
                atol=1e-12, rtol=0,
            )

    macro = result.get_metric("macro", "auroc").interval
    assert macro.undefined_reason == "insufficient_valid_replicates"
    assert 0 < macro.valid_replicates < 1900
    assert result.get_metric("micro", "auroc").defined
    payload = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert payload["comparison_direction"] == "candidate_minus_reference"
    assert payload["fixed_macro_support"] == engine.fixed_macro_support.to_dict()
    for key in (
        "seed", "dataset_id", "evaluation_policy", "sampling_sha256", "canonical_records_sha256",
        "candidate_record_sha256", "reference_record_sha256", "research_fixture",
        "artifact_integrity_verified",
    ):
        assert payload[key] == getattr(engine, key)


def test_integration_requires_paired_protocol():
    with pytest.raises(BootstrapIntervalsError, match="paired bootstrap engine"):
        integrate_paired_bootstrap_intervals(object())
    short_run = run_paired_bootstrap(synthetic_pair(), n_replicates=1)
    with pytest.raises(BootstrapIntervalsError, match="2000 replicates"):
        integrate_paired_bootstrap_intervals(short_run)
    with pytest.raises(BootstrapIntervalsError, match="seed 42"):
        integrate_paired_bootstrap_intervals(replace(short_run, n_replicates=2000, seed=43))
