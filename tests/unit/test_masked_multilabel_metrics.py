import json
import math

import numpy as np
import pytest

from aur_net.metrics.multilabel import (
    CLASSES,
    METRICS,
    compute_masked_multilabel_metrics
)

from aur_net.metrics.ranking import (
    compute_ranking_metrics
)

from aur_net.metrics.threshold import (
    compute_multilabel_threshold_metrics
)


def make_data(n=64, seed=42, fraction=0.65):

    rng = np.random.default_rng(seed)

    y = rng.integers(
        0, 2, size=(n, 6)
    ).astype(np.float64)

    p = rng.random((n, 6))

    m = rng.random((n, 6)) < fraction

    y[~m] = np.nan

    return y, p, m


def evaluate(y, p, m, thresholds=0.5):

    return compute_masked_multilabel_metrics(
        y, p, m, thresholds
    )


def assert_number(a, b):

    a = float(a)
    b = float(b)

    if math.isnan(b):

        assert math.isnan(a)

    else:

        assert math.isclose(
            a, b,
            abs_tol=1e-12,
            rel_tol=1e-10
        )


def assert_metrics_equal(a, b):

    for disease in CLASSES:

        left = a.get_class(disease)
        right = b.get_class(disease)

        for metric in METRICS:

            assert_number(
                getattr(left, metric),
                getattr(right, metric)
            )

        assert (
            left.tp, left.tn,
            left.fp, left.fn
        ) == (
            right.tp, right.tn,
            right.fp, right.fn
        )


def assert_support(result, y, p, m, thresholds):

    assert result.sample_count == len(y)

    assert (
        result.total_label_positions
        == len(y) * 6
    )

    assert (
        result.valid_label_positions
        == int(m.sum())
    )

    assert (
        result.ignored_label_positions
        == int((~m).sum())
    )

    thresholds = np.broadcast_to(
        np.asarray(
            thresholds, dtype=np.float64
        ),
        (6,)
    )

    for c, disease in enumerate(CLASSES):

        item = result.get_class(disease)

        actual = y[m[:, c], c]

        scores = p[
            m[:, c], c
        ].astype(np.float64)

        predicted = scores >= thresholds[c]

        tp = int(
            ((actual == 1) & predicted).sum()
        )

        tn = int(
            ((actual == 0) & ~predicted).sum()
        )

        fp = int(
            ((actual == 0) & predicted).sum()
        )

        fn = int(
            ((actual == 1) & ~predicted).sum()
        )

        assert (
            item.tp, item.tn,
            item.fp, item.fn
        ) == (tp, tn, fp, fn)

        assert (
            item.support.valid_samples
            == len(actual)
        )

        assert (
            item.support.ignored_samples
            == len(y) - len(actual)
        )

        assert (
            item.support.positive_support
            == tp + fn
        )

        assert (
            item.support.negative_support
            == tn + fp
        )


# 1. Masked target isolation: 24 tests

@pytest.mark.parametrize("n", [8, 32, 128, 512])
@pytest.mark.parametrize(
    "value",
    [-1.0, 0.5, 2.0, np.nan, np.inf, -np.inf]
)
def test_masked_target_isolation(n, value):

    y, p, m = make_data(n)

    baseline = evaluate(y, p, m)

    changed = y.copy()
    changed[~m] = value

    result = evaluate(changed, p, m)

    assert (
        result.to_dict()
        == baseline.to_dict()
    )


# 2. Masked probability isolation: 12 tests

@pytest.mark.parametrize("n", [8, 64, 512])
@pytest.mark.parametrize("seed", [1, 7, 42, 99])
def test_masked_probability_isolation(n, seed):

    y, p, m = make_data(n, seed)

    baseline = evaluate(y, p, m)

    changed = p.copy()

    changed[~m] = (
        np.random.default_rng(seed + 100)
        .random(int((~m).sum()))
    )

    result = evaluate(y, changed, m)

    assert (
        result.to_dict()
        == baseline.to_dict()
    )


# 3. Disease isolation: 12 tests

@pytest.mark.parametrize("disease_index", range(6))
@pytest.mark.parametrize("seed", [42, 99])
def test_class_isolation(disease_index, seed):

    y, p, m = make_data(64, seed)

    baseline = evaluate(y, p, m)

    y[:, disease_index] = np.nan
    m[:, disease_index] = False

    result = evaluate(y, p, m)

    disease = CLASSES[disease_index]

    assert len(
        result.get_class(
            disease
        ).undefined_metrics
    ) == 8

    for other in CLASSES:

        if other != disease:

            assert (
                result.get_class(other).to_dict()
                ==
                baseline.get_class(other).to_dict()
            )


# 4. Ranking and threshold integration: 24 tests

@pytest.mark.parametrize("n", [8, 32, 128, 512])
@pytest.mark.parametrize(
    "threshold",
    [0.0, 0.01, 0.25, 0.5, 0.99, 1.0]
)
def test_ranking_threshold_integration(n, threshold):

    y, p, m = make_data(n)

    result = evaluate(y, p, m, threshold)

    ranking = compute_ranking_metrics(
        p, y, m
    )

    threshold_results = (
        compute_multilabel_threshold_metrics(
            y, p, m, threshold
        )
    )

    for c, disease in enumerate(CLASSES):

        item = result.get_class(disease)

        assert_number(
            item.auroc,
            ranking[c].auroc
        )

        assert_number(
            item.average_precision,
            ranking[c].average_precision
        )

        direct = threshold_results[disease]

        for metric in (
            "f1",
            "precision",
            "sensitivity",
            "specificity",
            "accuracy",
            "balanced_accuracy"
        ):

            assert_number(
                getattr(item, metric),
                getattr(direct, metric)
            )

    assert_support(
        result, y, p, m, threshold
    )


# 5. Support accounting: 12 tests

@pytest.mark.parametrize("n", [8, 64, 256])
@pytest.mark.parametrize(
    "fraction",
    [0.0, 0.1, 0.5, 1.0]
)
def test_support_accounting(n, fraction):

    y, p, m = make_data(
        n, fraction=fraction
    )

    thresholds = np.array(
        [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    )

    result = evaluate(
        y, p, m, thresholds
    )

    assert_support(
        result, y, p, m, thresholds
    )


# 6. Undefined metrics: 12 tests

@pytest.mark.parametrize("n", [0, 1, 2, 32])
@pytest.mark.parametrize(
    "mode",
    ["fully_masked", "positive_only", "negative_only"]
)
def test_undefined_metrics(n, mode):

    y = np.zeros((n, 6), dtype=np.float64)

    p = np.full(
        (n, 6), 0.5, dtype=np.float64
    )

    m = np.ones((n, 6), dtype=bool)

    if mode == "fully_masked":

        m[:] = False
        y[:] = np.nan

    elif mode == "positive_only":

        y[:] = 1

    result = evaluate(y, p, m)

    for disease in CLASSES:

        item = result.get_class(disease)

        assert math.isnan(item.auroc)

        assert math.isnan(
            item.average_precision
        )

        assert math.isnan(
            item.balanced_accuracy
        )

        if n == 0 or mode == "fully_masked":

            assert len(
                item.undefined_metrics
            ) == 8


# 7. Permutation invariance: 12 tests

@pytest.mark.parametrize("n", [8, 64, 512])
@pytest.mark.parametrize("seed", [1, 7, 42, 99])
def test_permutation_invariance(n, seed):

    y, p, m = make_data(n, seed)

    baseline = evaluate(y, p, m)

    order = (
        np.random.default_rng(seed + 1)
        .permutation(n)
    )

    result = evaluate(
        y[order], p[order], m[order]
    )

    assert_metrics_equal(
        baseline, result
    )

    assert (
        baseline.valid_label_positions
        == result.valid_label_positions
    )


# 8. Dtype and memory layout: 18 tests

@pytest.mark.parametrize(
    "target_dtype",
    [
        np.bool_,
        np.uint8,
        np.int32,
        np.float32,
        np.float64
    ]
)
@pytest.mark.parametrize(
    "probability_dtype",
    [np.float16, np.float32, np.float64]
)
def test_dtype_and_layout_dtype(
    target_dtype, probability_dtype
):

    rng = np.random.default_rng(42)

    y = rng.integers(
        0, 2, size=(64, 6)
    ).astype(target_dtype)

    p = rng.random(
        (64, 6)
    ).astype(probability_dtype)

    m = rng.random((64, 6)) < 0.65

    result = evaluate(y, p, m)

    reference = evaluate(
        y.astype(np.float64),
        p.astype(np.float64),
        m
    )

    assert (
        result.to_dict()
        == reference.to_dict()
    )


@pytest.mark.parametrize(
    "layout",
    ["fortran", "negative_stride", "readonly"]
)
def test_dtype_and_layout_memory(layout):

    y, p, m = make_data(128)

    if layout == "fortran":

        arrays = tuple(
            np.asfortranarray(a)
            for a in (y, p, m)
        )

    elif layout == "negative_stride":

        arrays = tuple(
            a[::-1] for a in (y, p, m)
        )

    else:

        arrays = tuple(
            a.copy() for a in (y, p, m)
        )

        for array in arrays:
            array.setflags(write=False)

    snapshots = tuple(
        a.copy() for a in arrays
    )

    result = evaluate(*arrays)

    reference = evaluate(
        *[
            np.ascontiguousarray(a).copy()
            for a in arrays
        ]
    )

    assert (
        result.to_dict()
        == reference.to_dict()
    )

    for array, snapshot in zip(
        arrays, snapshots
    ):

        assert np.array_equal(
            array, snapshot,
            equal_nan=True
        )


# 9. Invalid inputs: 30 tests

@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf, -0.01, 1.01]
)
@pytest.mark.parametrize("active", [True, False])
def test_invalid_inputs_probability(value, active):

    y, p, m = make_data(16)

    m[0, 0] = active
    y[0, 0] = 1 if active else np.nan

    p[0, 0] = value

    with pytest.raises((ValueError, TypeError)):

        evaluate(y, p, m)


@pytest.mark.parametrize(
    "value",
    [-1.0, 0.5, 2.0, np.nan, np.inf, -np.inf]
)
def test_invalid_inputs_target(value):

    y, p, m = make_data(16)

    m[0, 0] = True
    y[0, 0] = value

    with pytest.raises((ValueError, TypeError)):

        evaluate(y, p, m)


@pytest.mark.parametrize(
    "case",
    [
        "target_shape",
        "probability_shape",
        "mask_shape",
        "integer_probabilities",
        "nonboolean_mask",
        "complex_targets"
    ]
)
def test_invalid_inputs_structure(case):

    y, p, m = make_data(16)

    if case == "target_shape":
        y = y[:, :5]

    elif case == "probability_shape":
        p = p[:, :5]

    elif case == "mask_shape":
        m = m[:, :5]

    elif case == "integer_probabilities":
        p = p.astype(np.int32)

    elif case == "nonboolean_mask":
        m = m.astype(np.uint8)

    elif case == "complex_targets":
        y = y.astype(np.complex128)

    with pytest.raises((ValueError, TypeError)):

        evaluate(y, p, m)


@pytest.mark.parametrize(
    "threshold",
    [
        -0.01,
        1.01,
        np.nan,
        np.inf,
        True,
        "0.5",
        np.zeros(5),
        np.ones(6, dtype=bool)
    ]
)
def test_invalid_inputs_threshold(threshold):

    y, p, m = make_data(16)

    with pytest.raises((ValueError, TypeError)):

        evaluate(y, p, m, threshold)


# 10. Strict JSON serialization: 6 tests

@pytest.mark.parametrize(
    "mode",
    [
        "normal",
        "empty",
        "fully_masked",
        "positive_only",
        "negative_only",
        "mixed"
    ]
)
def test_json_serialization(mode):

    n = 0 if mode == "empty" else 64

    y, p, m = make_data(n)

    if mode == "fully_masked":

        m[:] = False
        y[:] = np.nan

    elif mode == "positive_only":

        y[m] = 1

    elif mode == "negative_only":

        y[m] = 0

    elif mode == "mixed":

        m[:, 0] = False
        y[:, 0] = np.nan
        y[m[:, 1], 1] = 1

    result = evaluate(y, p, m)

    payload = result.to_dict()

    serialized = json.dumps(
        payload,
        allow_nan=False
    )

    assert json.loads(serialized) == payload

    assert result.classes == tuple(CLASSES)

    assert result.metric_matrix().shape == (6, 8)

    if mode in ("empty", "fully_masked"):

        assert np.isnan(
            result.metric_matrix()
        ).all()


# 11. Dataset scale: 6 tests

@pytest.mark.parametrize(
    "n",
    [596, 665, 1766, 2000, 3000, 20000]
)
def test_dataset_scale(n):

    y, p, m = make_data(
        n, fraction=0.27
    )

    thresholds = np.array(
        [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    )

    result = evaluate(
        y, p, m, thresholds
    )

    assert_support(
        result, y, p, m, thresholds
    )

    assert result.metric_matrix().shape == (6, 8)

    json.dumps(
        result.to_dict(),
        allow_nan=False
    )
