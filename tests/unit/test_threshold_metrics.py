import json
import math

import numpy as np
import pytest

from aur_net.metrics.threshold import (
    CLASSES,
    compute_binary_threshold_metrics,
    compute_multilabel_threshold_metrics
)


METRICS = (
    "f1",
    "precision",
    "sensitivity",
    "specificity",
    "accuracy",
    "balanced_accuracy"
)


def safe_divide(a, b):

    return a / b if b else math.nan


def assert_number(actual, expected):

    if math.isnan(expected):

        assert math.isnan(actual)

    else:

        assert actual == pytest.approx(
            expected,
            abs=1e-12,
            rel=1e-10
        )


def reference(
    targets,
    probabilities,
    mask,
    threshold
):

    tp = tn = fp = fn = 0

    for y, p, valid in zip(
        targets,
        probabilities,
        mask
    ):

        if not valid:
            continue

        predicted = int(
            float(p) >= float(threshold)
        )

        actual = int(y)

        if actual == 1:

            if predicted == 1:
                tp += 1
            else:
                fn += 1

        else:

            if predicted == 1:
                fp += 1
            else:
                tn += 1

    valid_count = tp + tn + fp + fn

    sensitivity = safe_divide(
        tp, tp + fn
    )

    specificity = safe_divide(
        tn, tn + fp
    )

    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "valid_samples": valid_count,
        "total_samples": len(targets),
        "ignored_samples":
            len(targets) - valid_count,
        "positive_support": tp + fn,
        "negative_support": tn + fp,
        "predicted_positive": tp + fp,
        "predicted_negative": tn + fn,
        "prevalence": safe_divide(
            tp + fn, valid_count
        ),
        "f1": safe_divide(
            2 * tp,
            2 * tp + fp + fn
        ),
        "precision": safe_divide(
            tp, tp + fp
        ),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "accuracy": safe_divide(
            tp + tn, valid_count
        ),
        "balanced_accuracy":
            (sensitivity + specificity) / 2
    }


def assert_binary(
    targets,
    probabilities,
    mask,
    threshold=0.5,
    result=None
):

    if result is None:

        result = compute_binary_threshold_metrics(
            targets,
            probabilities,
            mask,
            threshold
        )

    expected = reference(
        targets,
        probabilities,
        mask,
        threshold
    )

    count_fields = (
        "tp",
        "tn",
        "fp",
        "fn",
        "valid_samples",
        "total_samples",
        "ignored_samples",
        "positive_support",
        "negative_support",
        "predicted_positive",
        "predicted_negative"
    )

    for field in count_fields:

        assert (
            getattr(result.counts, field)
            == expected[field]
        )

    assert result.threshold == float(threshold)

    assert result.counts.matrix.dtype == np.int64

    np.testing.assert_array_equal(
        result.counts.matrix,
        np.array([
            [expected["tn"], expected["fp"]],
            [expected["fn"], expected["tp"]]
        ], dtype=np.int64)
    )

    assert_number(
        result.counts.prevalence,
        expected["prevalence"]
    )

    for metric in METRICS:

        assert_number(
            getattr(result, metric),
            expected[metric]
        )

    return result


def assert_multi(
    targets,
    probabilities,
    mask,
    thresholds=0.5
):

    results = compute_multilabel_threshold_metrics(
        targets,
        probabilities,
        mask,
        thresholds
    )

    assert tuple(results) == CLASSES

    if np.isscalar(thresholds):

        values = np.full(
            6, float(thresholds)
        )

    else:

        values = np.asarray(
            thresholds,
            dtype=np.float64
        )

    for index, disease in enumerate(CLASSES):

        assert_binary(
            targets[:, index],
            probabilities[:, index],
            mask[:, index],
            values[index],
            result=results[disease]
        )

    return results


def make_multi(seed, n=64):

    rng = np.random.default_rng(seed)

    targets = rng.integers(
        0, 2,
        size=(n, 6)
    ).astype(np.float64)

    probabilities = rng.random((n, 6))

    mask = rng.random((n, 6)) > 0.3

    return targets, probabilities, mask


# -------------------------------------------------
# CATEGORY 1: Mathematical metrics - 24 tests
# -------------------------------------------------

@pytest.mark.parametrize(
    "metric",
    METRICS
)
@pytest.mark.parametrize(
    "case",
    ("perfect", "reversed", "mixed", "negative")
)
def test_mathematical_metrics(metric, case):

    y = np.array(
        [0, 0, 1, 1],
        dtype=np.uint8
    )

    probabilities = {
        "perfect": [0.1, 0.2, 0.8, 0.9],
        "reversed": [0.8, 0.9, 0.1, 0.2],
        "mixed": [0.1, 0.8, 0.9, 0.7],
        "negative": [0.1, 0.2, 0.3, 0.4]
    }

    expected_values = {
        "perfect": (
            1.0, 1.0, 1.0,
            1.0, 1.0, 1.0
        ),
        "reversed": (
            0.0, 0.0, 0.0,
            0.0, 0.0, 0.0
        ),
        "mixed": (
            0.8, 2.0 / 3.0, 1.0,
            0.5, 0.75, 0.75
        ),
        "negative": (
            0.0, math.nan, 0.0,
            1.0, 0.5, 0.5
        )
    }

    p = np.array(
        probabilities[case],
        dtype=np.float64
    )

    result = assert_binary(
        y, p,
        np.ones(4, dtype=bool)
    )

    expected = expected_values[case][
        METRICS.index(metric)
    ]

    assert_number(
        getattr(result, metric),
        expected
    )


# -------------------------------------------------
# CATEGORY 2: Masking isolation - 18 tests
# -------------------------------------------------

@pytest.mark.parametrize(
    "n",
    (8, 64, 256)
)
@pytest.mark.parametrize(
    "seed",
    (11, 22, 33, 44, 55, 66)
)
def test_masking_isolation(n, seed):

    rng = np.random.default_rng(seed)

    y = rng.integers(
        0, 2, size=n
    ).astype(np.float64)

    p = rng.random(n)

    mask = rng.random(n) > 0.5

    mask[0] = False
    mask[1] = True

    original = assert_binary(
        y, p, mask
    )

    changed_y = y.copy()
    changed_p = p.copy()

    ignored = int((~mask).sum())

    changed_y[~mask] = rng.choice(
        [-1.0, 0.5, np.nan, np.inf],
        size=ignored
    )

    changed_p[~mask] = rng.choice(
        [-10.0, 10.0, np.nan, np.inf],
        size=ignored
    )

    modified = assert_binary(
        changed_y,
        changed_p,
        mask
    )

    assert (
        original.to_dict()
        == modified.to_dict()
    )

    filtered = assert_binary(
        y[mask],
        p[mask],
        np.ones(int(mask.sum()), dtype=bool)
    )

    np.testing.assert_array_equal(
        original.counts.matrix,
        filtered.counts.matrix
    )

    for metric in METRICS:

        assert_number(
            getattr(original, metric),
            getattr(filtered, metric)
        )


# -------------------------------------------------
# CATEGORY 3: Disease class isolation - 6 tests
# -------------------------------------------------

@pytest.mark.parametrize(
    "class_index",
    range(6)
)
def test_class_isolation(class_index):

    y, p, mask = make_multi(
        42 + class_index
    )

    thresholds = np.linspace(
        0.2, 0.7, 6
    )

    original = assert_multi(
        y, p, mask, thresholds
    )

    changed_y = y.copy()
    changed_p = p.copy()
    changed_mask = mask.copy()
    changed_thresholds = thresholds.copy()

    changed_y[:, class_index] = (
        1 - changed_y[:, class_index]
    )

    changed_p[:, class_index] = (
        1 - changed_p[:, class_index]
    )

    changed_mask[:, class_index] = (
        ~changed_mask[:, class_index]
    )

    changed_thresholds[class_index] = (
        1 - changed_thresholds[class_index]
    )

    modified = assert_multi(
        changed_y,
        changed_p,
        changed_mask,
        changed_thresholds
    )

    for index, disease in enumerate(CLASSES):

        if index != class_index:

            assert (
                original[disease].to_dict()
                == modified[disease].to_dict()
            )


# -------------------------------------------------
# CATEGORY 4: Undefined metrics - 12 tests
# -------------------------------------------------

@pytest.mark.parametrize(
    "case",
    (
        "empty",
        "fully_masked",
        "negative_only",
        "positive_only"
    )
)
@pytest.mark.parametrize(
    "threshold",
    (0.0, 0.5, 1.0)
)
def test_undefined_metrics(case, threshold):

    if case == "empty":

        y = np.empty(0, dtype=np.float64)
        p = np.empty(0, dtype=np.float64)
        mask = np.empty(0, dtype=bool)

    elif case == "fully_masked":

        y = np.full(16, np.nan)
        p = np.full(16, np.inf)
        mask = np.zeros(16, dtype=bool)

    else:

        target = int(case == "positive_only")

        y = np.full(
            16, target,
            dtype=np.uint8
        )

        p = np.linspace(
            0.0, 1.0, 16
        )

        mask = np.ones(16, dtype=bool)

    result = assert_binary(
        y, p, mask, threshold
    )

    if case in ("empty", "fully_masked"):

        for metric in METRICS:

            assert math.isnan(
                getattr(result, metric)
            )

    elif case == "negative_only":

        assert math.isnan(result.sensitivity)
        assert math.isnan(result.balanced_accuracy)

    else:

        assert math.isnan(result.specificity)
        assert math.isnan(result.balanced_accuracy)


# -------------------------------------------------
# CATEGORY 5: Class imbalance - 12 tests
# -------------------------------------------------

@pytest.mark.parametrize(
    "n",
    (16, 256, 4096)
)
@pytest.mark.parametrize(
    "minority_label",
    (0, 1)
)
@pytest.mark.parametrize(
    "prediction",
    (0, 1)
)
def test_class_imbalance(
    n,
    minority_label,
    prediction
):

    y = np.full(
        n,
        1 - minority_label,
        dtype=np.uint8
    )

    y[0] = minority_label

    p = np.full(
        n,
        float(prediction),
        dtype=np.float64
    )

    result = assert_binary(
        y, p,
        np.ones(n, dtype=bool)
    )

    assert_number(
        result.balanced_accuracy,
        0.5
    )

    expected_accuracy = (
        1.0 / n
        if prediction == minority_label
        else (n - 1.0) / n
    )

    assert_number(
        result.accuracy,
        expected_accuracy
    )


# -------------------------------------------------
# CATEGORY 6: Threshold boundaries - 18 tests
# -------------------------------------------------

@pytest.mark.parametrize(
    "threshold",
    (0.0, 0.01, 0.25, 0.5, 0.99, 1.0)
)
@pytest.mark.parametrize(
    "position",
    ("below", "equal", "above")
)
def test_threshold_boundaries(
    threshold,
    position
):

    if position == "below":

        probability = max(
            0.0,
            np.nextafter(
                threshold,
                -np.inf
            )
        )

    elif position == "above":

        probability = min(
            1.0,
            np.nextafter(
                threshold,
                np.inf
            )
        )

    else:

        probability = threshold

    result = assert_binary(
        np.array([1], dtype=np.uint8),
        np.array(
            [probability],
            dtype=np.float64
        ),
        np.array([True]),
        threshold
    )

    expected = int(
        probability >= threshold
    )

    assert result.counts.tp == expected
    assert result.counts.fn == 1 - expected


# -------------------------------------------------
# CATEGORY 7: Dtype and memory layout - 12 tests
# -------------------------------------------------

@pytest.mark.parametrize(
    "probability_dtype",
    (np.float16, np.float32, np.float64)
)
@pytest.mark.parametrize(
    "layout",
    ("fortran", "reverse", "strided", "readonly")
)
def test_dtype_and_layout(
    probability_dtype,
    layout
):

    y, p, mask = make_multi(
        123,
        n=128
    )

    target_dtypes = {
        "fortran": np.uint8,
        "reverse": np.int64,
        "strided": np.float32,
        "readonly": np.bool_
    }

    y = y.astype(
        target_dtypes[layout]
    )

    p = p.astype(
        probability_dtype
    )

    arrays = (y, p, mask)

    if layout == "fortran":

        arrays = tuple(
            np.asfortranarray(a)
            for a in arrays
        )

    elif layout == "reverse":

        arrays = tuple(
            a[::-1] for a in arrays
        )

    elif layout == "strided":

        arrays = tuple(
            a[::2] for a in arrays
        )

    else:

        for array in arrays:

            array.setflags(write=False)

    snapshots = [
        a.copy() for a in arrays
    ]

    assert_multi(
        *arrays,
        0.5
    )

    for array, snapshot in zip(
        arrays,
        snapshots
    ):

        np.testing.assert_array_equal(
            array,
            snapshot
        )


# -------------------------------------------------
# CATEGORY 8: Invalid inputs - 24 tests
# -------------------------------------------------

INVALID_CASES = (
    "boolean_threshold",
    "negative_threshold",
    "large_threshold",
    "nan_threshold",
    "infinite_threshold",
    "string_threshold",
    "complex_threshold",
    "target_shape",
    "probability_shape",
    "mask_shape",
    "nonboolean_mask",
    "integer_probability",
    "complex_target",
    "soft_target",
    "uncertain_target",
    "nan_target",
    "infinite_target",
    "negative_probability",
    "large_probability",
    "nan_probability",
    "infinite_probability",
    "list_target",
    "invalid_class_count",
    "invalid_threshold_vector"
)


@pytest.mark.parametrize(
    "case",
    INVALID_CASES
)
def test_invalid_inputs(case):

    y = np.array(
        [0, 1, 0, 1],
        dtype=np.float64
    )

    p = np.array(
        [0.1, 0.9, 0.3, 0.7],
        dtype=np.float64
    )

    mask = np.ones(4, dtype=bool)

    threshold = 0.5

    threshold_cases = {
        "boolean_threshold": True,
        "negative_threshold": -0.01,
        "large_threshold": 1.01,
        "nan_threshold": np.nan,
        "infinite_threshold": np.inf,
        "string_threshold": "0.5",
        "complex_threshold": 0.5 + 0j
    }

    target_cases = {
        "soft_target": 0.5,
        "uncertain_target": -1.0,
        "nan_target": np.nan,
        "infinite_target": np.inf
    }

    probability_cases = {
        "negative_probability": -0.01,
        "large_probability": 1.01,
        "nan_probability": np.nan,
        "infinite_probability": np.inf
    }

    if case in threshold_cases:

        threshold = threshold_cases[case]

    elif case in target_cases:

        y[0] = target_cases[case]

    elif case in probability_cases:

        p[0] = probability_cases[case]

    elif case == "target_shape":

        y = y[:-1]

    elif case == "probability_shape":

        p = p[:-1]

    elif case == "mask_shape":

        mask = mask[:-1]

    elif case == "nonboolean_mask":

        mask = mask.astype(np.uint8)

    elif case == "integer_probability":

        p = p.astype(np.int64)

    elif case == "complex_target":

        y = y.astype(np.complex128)

    elif case == "list_target":

        y = y.tolist()

    if case == "invalid_class_count":

        with pytest.raises(
            (ValueError, TypeError)
        ):

            compute_multilabel_threshold_metrics(
                np.tile(y[:, None], (1, 5)),
                np.tile(p[:, None], (1, 5)),
                np.ones((4, 5), dtype=bool),
                0.5
            )

        return

    if case == "invalid_threshold_vector":

        with pytest.raises(
            (ValueError, TypeError)
        ):

            compute_multilabel_threshold_metrics(
                np.tile(y[:, None], (1, 6)),
                np.tile(p[:, None], (1, 6)),
                np.ones((4, 6), dtype=bool),
                np.full(5, 0.5)
            )

        return

    with pytest.raises(
        (ValueError, TypeError)
    ):

        compute_binary_threshold_metrics(
            y, p, mask, threshold
        )


# -------------------------------------------------
# CATEGORY 9: JSON serialization - 6 tests
# -------------------------------------------------

@pytest.mark.parametrize(
    "ignored_class",
    range(6)
)
def test_json_serialization(ignored_class):

    y, p, mask = make_multi(
        42 + ignored_class
    )

    mask[:, ignored_class] = False

    y[:, ignored_class] = np.nan
    p[:, ignored_class] = np.inf

    results = assert_multi(
        y, p, mask
    )

    payload = {
        disease: result.to_dict()
        for disease, result in results.items()
    }

    serialized = json.dumps(
        payload,
        allow_nan=False
    )

    restored = json.loads(serialized)

    assert restored == payload

    assert "NaN" not in serialized
    assert "Infinity" not in serialized
    assert "null" in serialized

    ignored_result = results[
        CLASSES[ignored_class]
    ]

    assert ignored_result.counts.valid_samples == 0

    for metric in METRICS:

        assert math.isnan(
            getattr(ignored_result, metric)
        )


# -------------------------------------------------
# CATEGORY 10: Permutation invariance - 6 tests
# -------------------------------------------------

@pytest.mark.parametrize(
    "seed",
    (1, 7, 19, 42, 81, 123)
)
def test_permutation_invariance(seed):

    y, p, mask = make_multi(
        seed,
        n=128
    )

    rng = np.random.default_rng(seed)

    thresholds = rng.uniform(
        0.1, 0.9, size=6
    )

    original = assert_multi(
        y, p, mask, thresholds
    )

    permutation = rng.permutation(
        len(y)
    )

    permuted = assert_multi(
        y[permutation],
        p[permutation],
        mask[permutation],
        thresholds
    )

    for disease in CLASSES:

        assert (
            original[disease].to_dict()
            == permuted[disease].to_dict()
        )
