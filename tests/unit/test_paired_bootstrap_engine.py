
import numpy as np
import pytest

from aur_net.metrics.masked import CLASSES

from aur_net.metrics.paired_alignment import (
    build_canonical_records,
    align_paired_predictions,
)

from aur_net.metrics.paired_bootstrap_engine import (
    run_paired_bootstrap,
)


ATOL = 1e-12


def make_data(seed=42, rare=False):

    rng = np.random.default_rng(seed)

    n = 48

    records = np.asarray(
        [f"record_{i:03d}" for i in range(n)],
        dtype=str,
    )

    patients = np.asarray(
        [f"patient_{i // 4:03d}" for i in range(n)],
        dtype=str,
    )

    targets = np.tile(
        np.arange(n)[:, None] % 2,
        (1, 6),
    ).astype(np.uint8)

    mask = np.ones(
        (n, 6),
        dtype=np.bool_,
    )

    if rare:

        targets[:, 0] = 0
        targets[0, 0] = 1

    probabilities = [
        rng.uniform(
            0.05,
            0.95,
            size=(n, 6),
        ).astype(np.float64)
        for _ in range(3)
    ]

    thresholds = [
        np.full(6, 0.50, dtype=np.float64),
        np.full(6, 0.35, dtype=np.float64),
        np.full(6, 0.65, dtype=np.float64),
    ]

    canonical = build_canonical_records(
        dataset_id="paired_bootstrap_unit_fixture",
        evaluation_policy="explicit_positive_negative_only",
        record_ids=records,
        patient_ids=patients,
        targets=targets,
        evaluation_mask=mask,
        classes=tuple(CLASSES),
    )

    def payload(index):

        return {
            "dataset_id": canonical.dataset_id,
            "evaluation_policy":
                canonical.evaluation_policy,
            "classes": tuple(CLASSES),
            "record_ids": records,
            "patient_ids": patients,
            "targets": targets,
            "evaluation_mask": mask,
            "probabilities": probabilities[index],
            "thresholds": thresholds[index],
        }

    def paired(left, right):

        return align_paired_predictions(
            canonical,
            candidate=payload(left),
            reference=payload(right),
        )

    return paired


def execute(paired, left, right, seed=42, n=8):

    return run_paired_bootstrap(
        paired(left, right),
        n_replicates=n,
        seed=seed,
    )


@pytest.fixture(scope="module")
def ordinary_results():

    paired = make_data()

    return {
        "ab": execute(paired, 0, 1),
        "ba": execute(paired, 1, 0),
        "aa": execute(paired, 0, 0),
        "bc": execute(paired, 1, 2),
        "ac": execute(paired, 0, 2),
        "repeat": execute(paired, 0, 1),
        "different_seed": execute(
            paired, 0, 1, seed=43
        ),
    }


@pytest.mark.parametrize("position", range(88))
def test_identical_model_zero(
    ordinary_results,
    position,
):

    result = ordinary_results["aa"]

    values = result.replicate_differences[
        :, position
    ]

    finite = np.isfinite(values)

    assert finite.any()

    assert np.all(values[finite] == 0.0)

    point = result.point_differences[position]

    assert point == 0.0


@pytest.mark.parametrize("position", range(88))
def test_comparison_antisymmetry(
    ordinary_results,
    position,
):

    ab = ordinary_results["ab"]
    ba = ordinary_results["ba"]

    assert ab.sampling_sha256 == ba.sampling_sha256

    np.testing.assert_allclose(
        ab.replicate_differences[:, position],
        -ba.replicate_differences[:, position],
        atol=ATOL,
        rtol=0,
        equal_nan=True,
    )

    np.testing.assert_allclose(
        ab.point_differences[position],
        -ba.point_differences[position],
        atol=ATOL,
        rtol=0,
        equal_nan=True,
    )


@pytest.mark.parametrize("position", range(88))
def test_transitivity_common_support(
    ordinary_results,
    position,
):

    ab = ordinary_results["ab"]
    bc = ordinary_results["bc"]
    ac = ordinary_results["ac"]

    assert (
        ab.sampling_sha256
        == bc.sampling_sha256
        == ac.sampling_sha256
    )

    # Transitivity is meaningful only when the
    # compared metric estimands are identical.
    # For macro metrics, verify the common class
    # support using the original per-class values.

    if 66 <= position < 77:

        metric = position - 66

        a_support = np.isfinite(
            ab.candidate_point_estimates[:66]
            .reshape(6, 11)[:, metric]
        )

        b_support = np.isfinite(
            ab.reference_point_estimates[:66]
            .reshape(6, 11)[:, metric]
        )

        c_support = np.isfinite(
            ac.reference_point_estimates[:66]
            .reshape(6, 11)[:, metric]
        )

        assert np.array_equal(
            a_support, b_support
        )

        assert np.array_equal(
            b_support, c_support
        )

    x = ab.replicate_differences[:, position]
    y = bc.replicate_differences[:, position]
    z = ac.replicate_differences[:, position]

    valid = (
        np.isfinite(x)
        & np.isfinite(y)
        & np.isfinite(z)
    )

    assert valid.any()

    np.testing.assert_allclose(
        z[valid],
        x[valid] + y[valid],
        atol=ATOL,
        rtol=0,
    )


@pytest.mark.parametrize("position", range(88))
def test_deterministic_repetition(
    ordinary_results,
    position,
):

    a = ordinary_results["ab"]
    b = ordinary_results["repeat"]

    assert a.sampling_sha256 == b.sampling_sha256

    np.testing.assert_array_equal(
        a.replicate_differences[:, position],
        b.replicate_differences[:, position],
    )


def test_different_seed_changes_sampling(
    ordinary_results,
):

    assert (
        ordinary_results["ab"].sampling_sha256
        != ordinary_results[
            "different_seed"
        ].sampling_sha256
    )


def test_model_specific_thresholds(
    ordinary_results,
):

    result = ordinary_results["ab"]

    assert tuple(result.candidate_thresholds) == (
        0.50,
    ) * 6

    assert tuple(result.reference_thresholds) == (
        0.35,
    ) * 6


@pytest.mark.parametrize(
    "field",
    [
        "candidate_point_estimates",
        "reference_point_estimates",
        "point_differences",
        "candidate_replicate_metrics",
        "reference_replicate_metrics",
        "replicate_differences",
        "sample_sizes",
        "unique_cluster_counts",
        "valid_label_counts",
    ],
)
def test_immutable_result(
    ordinary_results,
    field,
):

    values = getattr(
        ordinary_results["ab"],
        field,
    )

    assert not values.flags.writeable

    with pytest.raises(ValueError):

        values.flat[0] = 0


@pytest.fixture(scope="module")
def rare_result():

    paired = make_data(rare=True)

    return execute(
        paired,
        0,
        1,
        n=128,
    )


@pytest.mark.parametrize("position", [0, 1])
def test_rare_class_undefined_preserved(
    rare_result,
    position,
):

    values = rare_result.replicate_differences[
        :, position
    ]

    assert np.isfinite(
        rare_result.point_differences[position]
    )

    assert np.isnan(values).any()
    assert np.isfinite(values).any()

    assert len(values) == 128


@pytest.mark.parametrize(
    "position, macro_position",
    [(0, 66), (1, 67)],
)
def test_fixed_macro_support_rare_class(
    rare_result,
    position,
    macro_position,
):

    undefined_class = np.isnan(
        rare_result.replicate_differences[
            :, position
        ]
    )

    assert undefined_class.any()

    assert np.isnan(
        rare_result.replicate_differences[
            undefined_class,
            macro_position,
        ]
    ).all()


def test_no_undefined_redraw(rare_result):

    assert rare_result.n_replicates == 128

    assert rare_result.replicate_differences.shape == (
        128, 88
    )

    assert len(rare_result.sample_sizes) == 128

    assert len(
        rare_result.unique_cluster_counts
    ) == 128


def test_patient_cluster_multiplicity(
    ordinary_results,
):

    result = ordinary_results["ab"]

    # 12 patients, 4 records per patient.
    # Drawing 12 complete clusters always
    # produces exactly 48 records.

    assert result.original_cluster_count == 12

    assert np.all(result.sample_sizes == 48)

    assert np.all(
        result.unique_cluster_counts <= 12
    )

    assert np.all(
        result.unique_cluster_counts >= 1
    )

    assert np.all(
        result.valid_label_counts == 48 * 6
    )


def test_strict_json_serialization(
    ordinary_results,
    rare_result,
):

    import json

    for result in (
        ordinary_results["ab"],
        rare_result,
    ):

        encoded = json.dumps(
            result.to_dict(),
            allow_nan=False,
        )

        assert isinstance(
            json.loads(encoded),
            dict,
        )


def test_joint_definedness(rare_result):

    expected = (
        np.isfinite(
            rare_result.candidate_replicate_metrics
        )
        & np.isfinite(
            rare_result.reference_replicate_metrics
        )
    )

    assert np.array_equal(
        expected,
        np.isfinite(
            rare_result.replicate_differences
        ),
    )


@pytest.mark.parametrize(
    "n_replicates",
    [0, -1, True, 1.5],
)
def test_invalid_replicate_count(n_replicates):

    paired = make_data()

    with pytest.raises(ValueError):

        run_paired_bootstrap(
            paired(0, 1),
            n_replicates=n_replicates,
        )


@pytest.mark.parametrize(
    "seed",
    [-1, 2**32, True, 1.5],
)
def test_invalid_seed(seed):

    paired = make_data()

    with pytest.raises(ValueError):

        run_paired_bootstrap(
            paired(0, 1),
            n_replicates=2,
            seed=seed,
        )


def test_progress_callback():

    paired = make_data()

    calls = []

    run_paired_bootstrap(
        paired(0, 1),
        n_replicates=8,
        seed=42,
        progress_callback=lambda done, total:
            calls.append((done, total)),
    )

    assert calls == [
        (i, 8) for i in range(1, 9)
    ]
