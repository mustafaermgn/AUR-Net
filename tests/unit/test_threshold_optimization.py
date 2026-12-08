import json
import math

from fractions import Fraction

import numpy as np
import pytest

from aur_net.metrics.masked import CLASSES

from aur_net.metrics.threshold_search import (
    ThresholdSearchError,
    search_binary_threshold
)

from aur_net.metrics.threshold_optimization import (
    ThresholdOptimizationError,
    optimize_multilabel_thresholds
)


def binary_data(positive=20, negative=20):

    targets = np.array(
        [0] * negative + [1] * positive,
        dtype=np.uint8
    )

    probabilities = np.array(
        [0.2] * negative + [0.8] * positive,
        dtype=np.float64
    )

    mask = np.ones(
        len(targets),
        dtype=bool
    )

    return targets, probabilities, mask


def multilabel_data(seed=42, n=100):

    rng = np.random.default_rng(seed)

    targets = rng.integers(
        0, 2,
        size=(n, 6),
        dtype=np.uint8
    )

    probabilities = rng.random((n, 6))
    mask = rng.random((n, 6)) > 0.15

    return targets, probabilities, mask


def reference_counts(y, p, m, threshold):

    tp = tn = fp = fn = 0

    for target, probability, active in zip(y, p, m):

        if not active:
            continue

        predicted = float(probability) >= threshold

        if int(target) == 1:

            if predicted:
                tp += 1
            else:
                fn += 1

        else:

            if predicted:
                fp += 1
            else:
                tn += 1

    return tp, tn, fp, fn


def reference_f1(counts):

    tp, tn, fp, fn = counts

    denominator = 2 * tp + fp + fn

    if denominator == 0:
        return None

    return Fraction(2 * tp, denominator)


@pytest.mark.parametrize(
    "negative,positive,expected",
    [
        (0.20, 0.80, 0.50),
        (0.10, 0.35, 0.35),
        (0.70, 0.90, 0.71),
        (0.00, 0.01, 0.01),
        (0.98, 0.99, 0.99),
        (0.49, 0.50, 0.50)
    ]
)
def test_controlled_thresholds(
    negative,
    positive,
    expected
):

    y, _, m = binary_data()

    p = np.array(
        [negative] * 20 + [positive] * 20,
        dtype=np.float64
    )

    result = search_binary_threshold(y, p, m)

    assert result.optimized
    assert result.threshold == expected
    assert result.selected_f1 == 1.0
    assert result.candidate_count == 99


@pytest.mark.parametrize(
    "cents",
    range(1, 100)
)
def test_floating_point_boundary(cents):

    threshold = cents / 100

    below = np.nextafter(
        np.float64(threshold),
        -np.inf
    )

    above = np.nextafter(
        np.float64(threshold),
        np.inf
    )

    y = np.array(
        [0] * 10 + [1] * 20,
        dtype=np.uint8
    )

    p = np.array(
        [below] * 10
        + [threshold] * 10
        + [above] * 10,
        dtype=np.float64
    )

    m = np.ones(30, dtype=bool)

    result = search_binary_threshold(y, p, m)

    candidate = result.candidates[cents - 1]

    assert result.threshold == threshold

    assert (
        candidate.tp,
        candidate.tn,
        candidate.fp,
        candidate.fn
    ) == (20, 10, 0, 0)

    assert candidate.exact_f1 == Fraction(1, 1)


@pytest.mark.parametrize(
    "positive",
    [0, 1, 9, 10, 11, 20]
)
@pytest.mark.parametrize(
    "negative",
    [0, 1, 9, 10, 11, 20]
)
def test_minimum_support(positive, negative):

    y, p, m = binary_data(
        positive=positive,
        negative=negative
    )

    result = search_binary_threshold(y, p, m)

    eligible = (
        positive >= 10
        and negative >= 10
    )

    assert result.optimized == eligible
    assert result.positive_support == positive
    assert result.negative_support == negative
    assert result.threshold == 0.5

    assert result.candidate_count == (
        99 if eligible else 0
    )

    expected_reason = (
        "insufficient_positive_support"
        if positive < 10
        else "insufficient_negative_support"
        if negative < 10
        else None
    )

    assert result.fallback_reason == expected_reason


@pytest.mark.parametrize(
    "probability,expected_threshold,expected_f1",
    [
        (0.00, 0.50, 0.0),
        (0.01, 0.01, 2 / 3),
        (0.10, 0.10, 2 / 3),
        (0.49, 0.49, 2 / 3),
        (0.50, 0.50, 2 / 3),
        (0.51, 0.50, 2 / 3),
        (0.90, 0.50, 2 / 3),
        (0.99, 0.50, 2 / 3),
        (1.00, 0.50, 2 / 3)
    ]
)
def test_constant_predictions(
    probability,
    expected_threshold,
    expected_f1
):

    y, _, m = binary_data()

    p = np.full(
        40,
        probability,
        dtype=np.float64
    )

    result = search_binary_threshold(y, p, m)

    assert result.threshold == expected_threshold

    assert result.selected_f1 == pytest.approx(
        expected_f1,
        abs=1e-12
    )


@pytest.mark.parametrize("seed", range(20))
def test_independent_candidate_reference(seed):

    rng = np.random.default_rng(seed)

    y = np.array(
        [0] * 40 + [1] * 40,
        dtype=np.uint8
    )

    p = np.round(rng.random(80), 2)
    m = np.ones(80, dtype=bool)

    result = search_binary_threshold(y, p, m)

    reference_scores = []

    assert result.candidate_count == 99

    for cents, candidate in enumerate(
        result.candidates,
        start=1
    ):

        counts = reference_counts(
            y, p, m, cents / 100
        )

        assert candidate.threshold_cents == cents

        assert (
            candidate.tp,
            candidate.tn,
            candidate.fp,
            candidate.fn
        ) == counts

        score = reference_f1(counts)

        assert candidate.exact_f1 == score

        if score is not None:

            reference_scores.append(
                (score, cents)
            )

    highest = max(
        score for score, _ in reference_scores
    )

    tied = [
        cents
        for score, cents in reference_scores
        if score == highest
    ]

    expected = min(
        tied,
        key=lambda cents: (
            abs(cents - 50),
            cents
        )
    )

    assert result.threshold == expected / 100

    assert result.selected_f1 == pytest.approx(
        float(highest),
        abs=1e-12
    )


def test_symmetric_tie_lower_threshold():

    y = np.array(
        [1] * 10 + [0] * 20 + [1] * 10,
        dtype=np.uint8
    )

    p = np.array(
        [0.40] * 10
        + [0.59] * 20
        + [0.60] * 10,
        dtype=np.float64
    )

    m = np.ones(40, dtype=bool)

    result = search_binary_threshold(y, p, m)

    assert result.threshold == 0.40

    assert result.selected_f1 == pytest.approx(
        2 / 3
    )


@pytest.mark.parametrize(
    "n",
    [0, 1, 10, 100, 1766]
)
def test_empty_and_fully_masked(n):

    y = np.full(
        (n, 6),
        np.nan,
        dtype=np.float64
    )

    p = np.full(
        (n, 6),
        0.5,
        dtype=np.float64
    )

    m = np.zeros((n, 6), dtype=bool)

    result = optimize_multilabel_thresholds(
        y, p, m
    )

    assert result.sample_count == n
    assert result.valid_label_positions == 0
    assert result.ignored_label_positions == n * 6
    assert result.optimized_class_count == 0
    assert result.fallback_class_count == 6
    assert result.total_candidates == 0

    np.testing.assert_array_equal(
        result.thresholds,
        np.full(6, 0.5)
    )

    for disease in CLASSES:

        item = result.get_class(disease)

        assert math.isnan(item.selected_f1)

        assert item.to_dict()[
            "selected_f1"
        ] is None

    payload = result.to_dict()

    assert json.loads(
        json.dumps(payload, allow_nan=False)
    ) == payload


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf, -0.01, 1.01]
)
@pytest.mark.parametrize(
    "active",
    [True, False]
)
def test_invalid_binary_probability(value, active):

    y, p, m = binary_data()

    p[0] = value
    m[0] = active

    with pytest.raises(ThresholdSearchError):

        search_binary_threshold(y, p, m)


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf, -0.01, 1.01]
)
@pytest.mark.parametrize(
    "active",
    [True, False]
)
def test_invalid_multilabel_probability(value, active):

    y, p, m = multilabel_data()

    p[0, 0] = value
    m[0, 0] = active

    with pytest.raises(ThresholdOptimizationError):

        optimize_multilabel_thresholds(y, p, m)


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf, -1.0, 0.5, 2.0]
)
def test_invalid_active_binary_target(value):

    y, p, m = binary_data()

    y = y.astype(np.float64)
    y[0] = value

    with pytest.raises(ThresholdSearchError):

        search_binary_threshold(y, p, m)


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf, -1.0, 0.5, 2.0]
)
def test_invalid_active_multilabel_target(value):

    y, p, m = multilabel_data()

    y = y.astype(np.float64)
    y[0, 0] = value
    m[0, 0] = True

    with pytest.raises(ThresholdOptimizationError):

        optimize_multilabel_thresholds(y, p, m)


@pytest.mark.parametrize("seed", range(10))
def test_masking_isolation(seed):

    y, p, m = multilabel_data(seed)

    original = optimize_multilabel_thresholds(
        y, p, m
    ).to_dict()

    changed_y = y.astype(np.float64)
    changed_p = p.copy()

    changed_y[~m] = np.nan
    changed_p[~m] = 1.0 - changed_p[~m]

    changed = optimize_multilabel_thresholds(
        changed_y,
        changed_p,
        m
    ).to_dict()

    assert original == changed


@pytest.mark.parametrize("seed", range(10))
def test_permutation_invariance(seed):

    y, p, m = multilabel_data(seed)

    permutation = np.random.default_rng(
        seed + 1000
    ).permutation(len(y))

    original = optimize_multilabel_thresholds(
        y, p, m
    )

    shuffled = optimize_multilabel_thresholds(
        y[permutation],
        p[permutation],
        m[permutation]
    )

    assert original.to_dict() == shuffled.to_dict()


@pytest.mark.parametrize("class_index", range(6))
def test_disease_isolation(class_index):

    y, p, m = multilabel_data()

    original = optimize_multilabel_thresholds(
        y, p, m
    )

    modified = p.copy()

    modified[:, class_index] = (
        1.0 - modified[:, class_index]
    )

    changed = optimize_multilabel_thresholds(
        y, modified, m
    )

    for i, disease in enumerate(CLASSES):

        if i == class_index:
            continue

        assert (
            original.get_class(disease).to_dict()
            == changed.get_class(disease).to_dict()
        )


@pytest.mark.parametrize(
    "target_dtype",
    [
        np.bool_,
        np.uint8,
        np.int16,
        np.int64,
        np.float32,
        np.float64
    ]
)
@pytest.mark.parametrize(
    "probability_dtype",
    [np.float16, np.float32, np.float64]
)
def test_supported_dtypes(
    target_dtype,
    probability_dtype
):

    y, p, m = multilabel_data()

    y = y.astype(target_dtype)
    p = p.astype(probability_dtype)

    result = optimize_multilabel_thresholds(
        y, p, m
    )

    reference = optimize_multilabel_thresholds(
        y.astype(np.uint8),
        p.astype(np.float64),
        m
    )

    assert result.to_dict() == reference.to_dict()


@pytest.mark.parametrize(
    "layout",
    ["c", "fortran", "reverse", "strided"]
)
def test_memory_layout(layout):

    y, p, m = multilabel_data()

    original = optimize_multilabel_thresholds(
        y, p, m
    ).to_dict()

    def transform(array):

        if layout == "c":
            return np.ascontiguousarray(array)

        if layout == "fortran":
            return np.asfortranarray(array)

        if layout == "reverse":
            return array[::-1]

        buffer = np.zeros(
            (len(array) * 2, 6),
            dtype=array.dtype
        )

        buffer[::2] = array

        return buffer[::2]

    result = optimize_multilabel_thresholds(
        transform(y),
        transform(p),
        transform(m)
    )

    assert result.to_dict() == original


@pytest.mark.parametrize("seed", range(10))
def test_input_immutability(seed):

    y, p, m = multilabel_data(seed)

    before = [
        array.tobytes()
        for array in (y, p, m)
    ]

    for array in (y, p, m):
        array.setflags(write=False)

    result = optimize_multilabel_thresholds(
        y, p, m
    )

    for array, expected in zip(
        (y, p, m),
        before
    ):

        assert array.tobytes() == expected
        assert not array.flags.writeable

    first = result.thresholds
    second = result.thresholds

    assert first.dtype == np.float64
    assert first.shape == (6,)
    assert not first.flags.writeable

    assert not np.shares_memory(
        first,
        second
    )


@pytest.mark.parametrize("seed", range(10))
def test_binary_multilabel_compatibility(seed):

    y, p, m = multilabel_data(seed)

    result = optimize_multilabel_thresholds(
        y, p, m
    )

    assert tuple(result.classes) == tuple(CLASSES)

    assert result.valid_label_positions == int(
        m.sum()
    )

    for i, disease in enumerate(CLASSES):

        expected = search_binary_threshold(
            y[:, i],
            p[:, i],
            m[:, i]
        )

        actual = result.get_class(disease).search

        assert actual.to_dict() == expected.to_dict()


def test_unknown_disease_rejected():

    y, p, m = multilabel_data()

    result = optimize_multilabel_thresholds(
        y, p, m
    )

    with pytest.raises(ThresholdOptimizationError):

        result.get_class("UnknownDisease")


def test_historical_validation_support():

    support = [
        (374, 9),
        (386, 133),
        (82, 59),
        (120, 170),
        (81, 362),
        (475, 205)
    ]

    rng = np.random.default_rng(42)

    y = np.zeros(
        (1766, 6),
        dtype=np.uint8
    )

    p = rng.random((1766, 6))
    m = np.zeros((1766, 6), dtype=bool)

    for i, (positive, negative) in enumerate(support):

        y[:positive, i] = 1

        m[:positive + negative, i] = True

    result = optimize_multilabel_thresholds(
        y, p, m
    )

    assert result.valid_label_positions == 2456
    assert result.optimized_class_count == 5
    assert result.fallback_class_count == 1
    assert result.total_candidates == 495

    atelectasis = result.get_class(
        "Atelectasis"
    )

    assert not atelectasis.optimized
    assert atelectasis.threshold == 0.5

    assert atelectasis.fallback_reason == (
        "insufficient_negative_support"
    )
