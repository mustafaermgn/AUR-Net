import json
import math
import warnings

import numpy as np
import pytest

from aur_net.metrics.ranking import (
    CLASSES,
    RankingMetricsError,
    compute_binary_ranking,
    compute_ranking_metrics,
)


ATOL = 1e-12


def binary(p, y, mask=None):

    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y)

    if mask is None:
        mask = np.ones(y.shape, dtype=bool)

    return compute_binary_ranking(
        p, y, mask,
        class_name="Synthetic"
    )


def reference(p, y, mask):

    p = np.asarray(p[mask], dtype=np.float64)
    y = np.asarray(y[mask])

    pos = p[y == 1]
    neg = p[y == 0]

    if pos.size == 0 or neg.size == 0:
        return float("nan"), float("nan")

    wins = 0
    ties = 0

    for value in pos:

        wins += int(np.count_nonzero(value > neg))
        ties += int(np.count_nonzero(value == neg))

    auc = (
        wins + 0.5 * ties
    ) / (pos.size * neg.size)

    ap = 0.0

    for threshold in np.unique(p)[::-1]:

        selected = p >= threshold

        tp = np.count_nonzero(
            selected & (y == 1)
        )

        group_tp = np.count_nonzero(
            (p == threshold) & (y == 1)
        )

        precision = tp / np.count_nonzero(selected)

        ap += (group_tp / pos.size) * precision

    return float(auc), float(ap)


def assert_close(actual, expected):

    assert math.isclose(
        actual,
        expected,
        abs_tol=ATOL,
        rel_tol=1e-10
    )


def make_data(seed=42, n=32):

    rng = np.random.default_rng(seed)

    p = rng.integers(
        0, 17, size=(n, 6)
    ).astype(np.float64) / 16.0

    y = rng.integers(
        0, 2, size=(n, 6)
    ).astype(np.uint8)

    mask = rng.random((n, 6)) > 0.4

    mask[:2, :] = True
    y[0, :] = 0
    y[1, :] = 1

    return p, y, mask


# ==================================================
# 1. MATHEMATICAL METRICS: 24 TESTS
# ==================================================

@pytest.mark.parametrize(
    "scores,labels,auc,ap",
    [
        ([0.9, 0.8, 0.2, 0.1],
         [1, 1, 0, 0], 1.0, 1.0),

        ([0.1, 0.2, 0.8, 0.9],
         [1, 1, 0, 0], 0.0, 5/12),

        ([0.5, 0.5, 0.5, 0.5],
         [1, 1, 0, 0], 0.5, 0.5),

        ([0.5, 0.5, 0.5, 0.5],
         [1, 0, 0, 0], 0.5, 0.25),

        ([0.9, 0.7, 0.8, 0.2],
         [1, 1, 0, 0], 0.75, 5/6),

        ([1.0, 0.0],
         [1, 0], 1.0, 1.0),

        ([0.0, 1.0],
         [1, 0], 0.0, 0.5),

        ([0.0, 0.0],
         [1, 0], 0.5, 0.5),

        ([1.0, 1.0],
         [1, 0], 0.5, 0.5),

        ([0.8, 0.8, 0.2, 0.2],
         [1, 0, 1, 0], 0.5, 0.5),

        ([0.9, 0.9, 0.1, 0.1],
         [1, 1, 0, 0], 1.0, 1.0),

        ([0.9, 0.9, 0.1, 0.1],
         [0, 0, 1, 1], 0.0, 0.5),
    ]
)
def test_mathematical_metrics_controlled(
    scores, labels, auc, ap
):

    result = binary(scores, labels)

    assert result.defined
    assert_close(result.auroc, auc)
    assert_close(result.average_precision, ap)


@pytest.mark.parametrize("seed", range(12))
def test_mathematical_metrics_independent(seed):

    rng = np.random.default_rng(seed)

    p = np.round(rng.random(128), 2)

    y = rng.integers(
        0, 2, size=128,
        dtype=np.uint8
    )

    mask = rng.random(128) > 0.4

    mask[:2] = True
    y[0] = 0
    y[1] = 1

    expected_auc, expected_ap = reference(
        p, y, mask
    )

    result = binary(p, y, mask)

    assert_close(result.auroc, expected_auc)
    assert_close(result.average_precision, expected_ap)

    assert result.valid_support == int(mask.sum())

    assert (
        result.positive_support
        + result.negative_support
        == result.valid_support
    )


# ==================================================
# 2. MASKING ISOLATION: 18 TESTS
# ==================================================

@pytest.mark.parametrize("seed", [42, 43, 44])
@pytest.mark.parametrize(
    "ignored_value",
    [np.nan, -1.0, 0.5, 100.0, np.inf, -np.inf]
)
def test_masking_isolation(seed, ignored_value):

    p, y, mask = make_data(seed)

    before = compute_ranking_metrics(p, y, mask)

    changed_y = y.astype(np.float64)
    changed_y[~mask] = ignored_value

    changed_p = p.copy()

    rng = np.random.default_rng(seed + 100)

    changed_p[~mask] = rng.random(
        int((~mask).sum())
    )

    after = compute_ranking_metrics(
        changed_p, changed_y, mask
    )

    assert [r.to_dict() for r in before] == [
        r.to_dict() for r in after
    ]


# ==================================================
# 3. CLASS ISOLATION: 6 TESTS
# ==================================================

@pytest.mark.parametrize("class_index", range(6))
def test_class_isolation(class_index):

    p, y, mask = make_data()

    before = compute_ranking_metrics(p, y, mask)

    modified_mask = mask.copy()
    modified_mask[:, class_index] = False

    modified_y = y.astype(np.float64)
    modified_y[:, class_index] = np.nan

    after = compute_ranking_metrics(
        p, modified_y, modified_mask
    )

    assert len(after) == 6

    for index in range(6):

        if index == class_index:

            assert not after[index].defined

            assert (
                after[index].undefined_reason
                == "no_valid_labels"
            )

        else:

            assert (
                before[index].to_dict()
                == after[index].to_dict()
            )


# ==================================================
# 4. UNDEFINED METRICS: 12 TESTS
# ==================================================

@pytest.mark.parametrize("n", [0, 1, 8, 64])
@pytest.mark.parametrize(
    "mode",
    ["ignored", "positive", "negative"]
)
def test_undefined_metrics(n, mode):

    p = np.full(n, 0.5, dtype=np.float64)

    if mode == "ignored":

        y = np.full(n, np.nan)
        mask = np.zeros(n, dtype=bool)
        reason = "no_valid_labels"

    elif mode == "positive":

        y = np.ones(n, dtype=np.uint8)
        mask = np.ones(n, dtype=bool)
        reason = "no_negative_labels"

    else:

        y = np.zeros(n, dtype=np.uint8)
        mask = np.ones(n, dtype=bool)
        reason = "no_positive_labels"

    if n == 0:
        reason = "no_valid_labels"

    with warnings.catch_warnings(record=True) as caught:

        warnings.simplefilter("always")

        result = binary(p, y, mask)

    assert len(caught) == 0

    assert not result.defined
    assert result.undefined_reason == reason

    assert math.isnan(result.auroc)
    assert math.isnan(result.average_precision)

    assert result.valid_support == int(mask.sum())

    assert (
        result.ignored_support
        == n - int(mask.sum())
    )

    record = result.to_dict()

    assert record["auroc"] is None
    assert record["average_precision"] is None

    if result.valid_support == 0:

        assert math.isnan(result.prevalence)
        assert record["prevalence"] is None

    else:

        assert result.prevalence == (
            1.0 if mode == "positive" else 0.0
        )

    json.dumps(record, allow_nan=False)


# ==================================================
# 5. CLASS IMBALANCE: 12 TESTS
# ==================================================

@pytest.mark.parametrize("n", [16, 4096])
@pytest.mark.parametrize(
    "minority",
    ["positive", "negative"]
)
@pytest.mark.parametrize(
    "mode",
    ["perfect", "reversed", "constant"]
)
def test_class_imbalance(n, minority, mode):

    if minority == "positive":

        y = np.zeros(n, dtype=np.uint8)
        y[0] = 1

    else:

        y = np.ones(n, dtype=np.uint8)
        y[0] = 0

    prevalence = float(y.sum()) / n

    if mode == "perfect":

        p = y.astype(np.float64)
        auc, ap = 1.0, 1.0

    elif mode == "reversed":

        p = 1.0 - y.astype(np.float64)
        auc, ap = 0.0, prevalence

    else:

        p = np.full(n, 0.5)
        auc, ap = 0.5, prevalence

    result = binary(p, y)

    assert result.defined

    assert_close(result.auroc, auc)
    assert_close(result.average_precision, ap)
    assert_close(result.prevalence, prevalence)

    assert result.positive_support == int(y.sum())
    assert result.negative_support == n - int(y.sum())


# ==================================================
# 6. DTYPE AND LAYOUT: 12 TESTS
# ==================================================

@pytest.mark.parametrize(
    "dtype",
    [np.float16, np.float32, np.float64]
)
@pytest.mark.parametrize(
    "layout",
    ["fortran", "negative_stride", "strided", "readonly"]
)
def test_dtype_and_layout(dtype, layout):

    p, y, mask = make_data()

    expected = compute_ranking_metrics(p, y, mask)

    p = p.astype(dtype)

    if layout == "fortran":

        p = np.asfortranarray(p)
        y = np.asfortranarray(y)
        mask = np.asfortranarray(mask)

    elif layout == "negative_stride":

        p = p[::-1]
        y = y[::-1]
        mask = mask[::-1]

    elif layout == "strided":

        p = np.repeat(p, 2, axis=0)[::2]
        y = np.repeat(y, 2, axis=0)[::2]
        mask = np.repeat(mask, 2, axis=0)[::2]

    else:

        p.setflags(write=False)
        y.setflags(write=False)
        mask.setflags(write=False)

    original_p = p.copy()
    original_y = y.copy()
    original_mask = mask.copy()

    actual = compute_ranking_metrics(p, y, mask)

    assert [r.to_dict() for r in expected] == [
        r.to_dict() for r in actual
    ]

    np.testing.assert_array_equal(p, original_p)
    np.testing.assert_array_equal(y, original_y)
    np.testing.assert_array_equal(mask, original_mask)


# ==================================================
# 7. INVALID INPUTS: 24 TESTS
# ==================================================

@pytest.mark.parametrize(
    "case",
    [
        "probability_list",
        "target_list",
        "mask_list",
        "scalar",
        "one_dimensional",
        "three_dimensional",
        "five_classes",
        "seven_classes",
        "target_shape",
        "mask_shape",
        "integer_probability",
        "boolean_probability",
        "complex_probability",
        "object_probability",
        "complex_target",
        "object_target",
        "integer_mask",
        "float_mask",
        "nan_probability",
        "inf_probability",
        "negative_probability",
        "large_probability",
        "active_soft_target",
        "active_nan_target",
    ]
)
def test_invalid_inputs(case):

    p, y, mask = make_data()

    if case == "probability_list":
        p = p.tolist()

    elif case == "target_list":
        y = y.tolist()

    elif case == "mask_list":
        mask = mask.tolist()

    elif case == "scalar":
        p = np.array(0.5)

    elif case == "one_dimensional":
        p, y, mask = p[:, 0], y[:, 0], mask[:, 0]

    elif case == "three_dimensional":
        p, y, mask = p[..., None], y[..., None], mask[..., None]

    elif case == "five_classes":
        p, y, mask = p[:, :5], y[:, :5], mask[:, :5]

    elif case == "seven_classes":
        p = np.zeros((32, 7), dtype=np.float64)
        y = np.zeros((32, 7), dtype=np.uint8)
        mask = np.ones((32, 7), dtype=bool)

    elif case == "target_shape":
        y = y[:-1]

    elif case == "mask_shape":
        mask = mask[:-1]

    elif case == "integer_probability":
        p = p.astype(np.int64)

    elif case == "boolean_probability":
        p = p.astype(bool)

    elif case == "complex_probability":
        p = p.astype(np.complex128)

    elif case == "object_probability":
        p = p.astype(object)

    elif case == "complex_target":
        y = y.astype(np.complex128)

    elif case == "object_target":
        y = y.astype(object)

    elif case == "integer_mask":
        mask = mask.astype(np.uint8)

    elif case == "float_mask":
        mask = mask.astype(np.float32)

    elif case == "nan_probability":
        p[0, 0] = np.nan

    elif case == "inf_probability":
        p[0, 0] = np.inf

    elif case == "negative_probability":
        p[0, 0] = -0.01

    elif case == "large_probability":
        p[0, 0] = 1.01

    elif case == "active_soft_target":
        y = y.astype(np.float64)
        y[0, 0] = 0.5
        mask[0, 0] = True

    elif case == "active_nan_target":
        y = y.astype(np.float64)
        y[0, 0] = np.nan
        mask[0, 0] = True

    with pytest.raises(RankingMetricsError):

        compute_ranking_metrics(p, y, mask)


# ==================================================
# 8. JSON SERIALIZATION: 6 TESTS
# ==================================================

@pytest.mark.parametrize("class_index", range(6))
def test_json_serialization(class_index):

    p, y, mask = make_data()

    mask[:, class_index] = False

    results = compute_ranking_metrics(p, y, mask)

    records = [r.to_dict() for r in results]

    encoded = json.dumps(records, allow_nan=False)
    decoded = json.loads(encoded)

    assert decoded == records

    assert len(decoded) == 6

    assert [
        item["class_name"] for item in decoded
    ] == list(CLASSES)

    for index, item in enumerate(decoded):

        if index == class_index:

            assert item["auroc"] is None
            assert item["average_precision"] is None
            assert item["prevalence"] is None

        else:

            assert math.isfinite(item["auroc"])

            assert math.isfinite(
                item["average_precision"]
            )


# ==================================================
# 9. RANKING INVARIANCE: 6 TESTS
# ==================================================

@pytest.mark.parametrize("seed", [42, 43, 44])
@pytest.mark.parametrize(
    "mode",
    ["permutation", "monotonic"]
)
def test_ranking_invariance(seed, mode):

    p, y, mask = make_data(seed)

    expected = compute_ranking_metrics(p, y, mask)

    if mode == "permutation":

        rng = np.random.default_rng(seed + 1)
        order = rng.permutation(len(p))

        p, y, mask = p[order], y[order], mask[order]

    else:

        p = 0.1 + 0.8 * p

    actual = compute_ranking_metrics(p, y, mask)

    for first, second in zip(expected, actual):

        assert_close(first.auroc, second.auroc)

        assert_close(
            first.average_precision,
            second.average_precision
        )

        assert (
            first.valid_support
            == second.valid_support
        )

        assert (
            first.positive_support
            == second.positive_support
        )

        assert (
            first.negative_support
            == second.negative_support
        )
