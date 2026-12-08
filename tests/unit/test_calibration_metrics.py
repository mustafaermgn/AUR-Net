import json
import math

import numpy as np
import pytest

from sklearn.metrics import (
    brier_score_loss,
    log_loss,
)

from aur_net.metrics.calibration import (
    CLASSES,
    METRIC_NAMES,
    CalibrationMetricsError,
    compute_multilabel_calibration,
)

EPSILON = 1e-7
ATOL = 1e-12

EDGES = np.linspace(
    0.0, 1.0, 16,
    dtype=np.float64
)


def reference(y, p):

    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)

    if len(y) == 0:
        return np.full(3, np.nan)

    residual = p - y

    brier = float(
        np.dot(residual, residual) / len(y)
    )

    bin_ids = np.searchsorted(
        EDGES[1:-1],
        p,
        side="right"
    )

    residual_sums = np.bincount(
        bin_ids,
        weights=y - p,
        minlength=15
    )

    ece = float(
        np.abs(residual_sums).sum() / len(y)
    )

    clipped = np.clip(
        p, EPSILON, 1.0 - EPSILON
    )

    nll = float(
        -np.log(
            np.where(
                y == 1,
                clipped,
                1.0 - clipped
            )
        ).mean()
    )

    return np.array(
        [brier, ece, nll],
        dtype=np.float64
    )


def values(group):
    return np.array(
        [
            group.brier_score,
            group.ece,
            group.nll,
        ],
        dtype=np.float64
    )


def assert_values(actual, expected):
    np.testing.assert_allclose(
        actual,
        expected,
        atol=ATOL,
        rtol=0.0,
        equal_nan=True
    )


def binary_result(y, p):

    y = np.asarray(y, dtype=np.uint8)
    p = np.asarray(p, dtype=np.float64)

    targets = np.zeros(
        (len(y), 6),
        dtype=np.uint8
    )

    probabilities = np.full(
        targets.shape,
        0.5,
        dtype=np.float64
    )

    mask = np.zeros(
        targets.shape,
        dtype=bool
    )

    targets[:, 0] = y
    probabilities[:, 0] = p
    mask[:, 0] = True

    return compute_multilabel_calibration(
        targets,
        probabilities,
        mask
    )


def validate_multilabel(y, p, mask):

    result = compute_multilabel_calibration(
        y, p, mask
    )

    expected = []

    for index, disease in enumerate(CLASSES):

        active = mask[:, index]

        yy = y[:, index][active]
        pp = p[:, index][active]

        ref = reference(yy, pp)

        expected.append(ref)

        item = result.get_class(disease)

        assert_values(
            values(item.values),
            ref
        )

        assert item.result.valid_samples == len(yy)

        assert item.result.positive_support == int(
            np.count_nonzero(yy == 1)
        )

        assert item.result.negative_support == int(
            np.count_nonzero(yy == 0)
        )

        if len(yy):

            assert item.values.brier_score == pytest.approx(
                brier_score_loss(
                    yy, pp.astype(np.float64),
                    pos_label=1
                ),
                abs=ATOL,
                rel=0.0
            )

            assert item.values.nll == pytest.approx(
                log_loss(
                    yy,
                    np.clip(
                        pp.astype(np.float64),
                        EPSILON,
                        1.0 - EPSILON
                    ),
                    labels=[0, 1]
                ),
                abs=ATOL,
                rel=0.0
            )

    defined = [
        row for row in expected
        if np.isfinite(row).all()
    ]

    expected_macro = (
        np.mean(defined, axis=0)
        if defined
        else np.full(3, np.nan)
    )

    assert_values(
        values(result.macro.values),
        expected_macro
    )

    assert_values(
        values(result.micro.values),
        reference(y[mask], p[mask])
    )

    assert result.valid_label_positions == int(
        mask.sum()
    )

    assert result.ignored_label_positions == int(
        (~mask).sum()
    )

    assert result.macro.defined_class_count == len(
        defined
    )

    json.dumps(
        result.to_dict(),
        allow_nan=False
    )

    return result


# 1. Known mathematical examples: 5 tests.

@pytest.mark.parametrize(
    "probabilities,expected_brier,expected_ece",
    [
        ([0.0, 1.0], 0.0, 0.0),
        ([1.0, 0.0], 1.0, 1.0),
        ([0.5, 0.5], 0.25, 0.0),
        ([0.01, 0.99], 0.0001, 0.01),
        ([0.99, 0.01], 0.9801, 0.99),
    ]
)
def test_known_examples(
    probabilities,
    expected_brier,
    expected_ece
):

    result = binary_result(
        [0, 1], probabilities
    ).micro.values

    assert result.brier_score == pytest.approx(
        expected_brier,
        abs=ATOL
    )

    assert result.ece == pytest.approx(
        expected_ece,
        abs=ATOL
    )

    assert_values(
        values(result),
        reference([0, 1], probabilities)
    )


# 2. Random independent comparisons: 60 tests.

@pytest.mark.parametrize(
    "size",
    [1, 5, 32, 100, 500]
)
@pytest.mark.parametrize(
    "mask_rate",
    [0.0, 0.25, 0.75, 1.0]
)
@pytest.mark.parametrize(
    "dtype",
    [np.float16, np.float32, np.float64]
)
def test_random_multilabel(
    size, mask_rate, dtype
):

    rng = np.random.default_rng(
        42 + size
    )

    y = rng.integers(
        0, 2,
        size=(size, 6)
    ).astype(np.float64)

    p = rng.random(
        y.shape
    ).astype(dtype)

    mask = (
        rng.random(y.shape) < mask_rate
    )

    y[~mask] = np.nan

    validate_multilabel(y, p, mask)


# 3. Joint ECE boundaries: 112 tests.

@pytest.mark.parametrize(
    "edge",
    EDGES[1:-1]
)
@pytest.mark.parametrize(
    "pattern",
    range(8)
)
def test_ece_joint_boundaries(
    edge, pattern
):

    p = np.array(
        [
            np.nextafter(edge, 0.0),
            edge,
            np.nextafter(edge, 1.0),
        ],
        dtype=np.float64
    )

    y = np.array(
        [
            (pattern >> bit) & 1
            for bit in range(3)
        ],
        dtype=np.uint8
    )

    result = binary_result(
        y, p
    ).micro.values

    assert_values(
        values(result),
        reference(y, p)
    )


# 4. NLL epsilon boundaries: 16 tests.

@pytest.mark.parametrize(
    "probability",
    [
        0.0,
        np.nextafter(EPSILON, 0.0),
        EPSILON,
        np.nextafter(EPSILON, 1.0),
        np.nextafter(1.0 - EPSILON, 0.0),
        1.0 - EPSILON,
        np.nextafter(1.0 - EPSILON, 1.0),
        1.0,
    ]
)
@pytest.mark.parametrize(
    "label",
    [0, 1]
)
def test_nll_epsilon_boundaries(
    probability, label
):

    result = binary_result(
        [label],
        [probability]
    ).micro.values

    expected = reference(
        [label],
        [probability]
    )

    assert_values(
        values(result),
        expected
    )

    assert math.isfinite(result.nll)

    assert result.nll >= 0.0


# 5. Brier decomposition: 20 tests.

@pytest.mark.parametrize(
    "size",
    [10, 50, 100, 500]
)
@pytest.mark.parametrize(
    "group_count",
    [1, 2, 5, 10, 20]
)
def test_brier_decomposition(
    size, group_count
):

    rng = np.random.default_rng(
        size + group_count
    )

    y = rng.integers(
        0, 2,
        size=size
    )

    p = rng.choice(
        np.linspace(
            0.0, 1.0,
            group_count
        ),
        size=size
    )

    prevalence = float(y.mean())

    reliability = 0.0
    resolution = 0.0

    for probability in np.unique(p):

        selected = p == probability

        weight = selected.mean()

        observed = y[selected].mean()

        reliability += (
            weight *
            (probability - observed) ** 2
        )

        resolution += (
            weight *
            (observed - prevalence) ** 2
        )

    uncertainty = (
        prevalence *
        (1.0 - prevalence)
    )

    result = binary_result(
        y, p
    ).micro.values

    assert result.brier_score == pytest.approx(
        reliability - resolution + uncertainty,
        abs=ATOL,
        rel=0.0
    )


# 6. Expected scoring optimality: 45 tests.

@pytest.mark.parametrize(
    "q",
    [0.01, 0.05, 0.1, 0.25, 0.5,
     0.75, 0.9, 0.95, 0.99]
)
@pytest.mark.parametrize(
    "probability",
    [0.0, 0.25, 0.5, 0.75, 1.0]
)
def test_expected_scoring_optimality(
    q, probability
):

    positives = round(q * 100)

    y = np.concatenate(
        [
            np.ones(positives),
            np.zeros(100 - positives)
        ]
    ).astype(np.uint8)

    optimal = binary_result(
        y,
        np.full(len(y), q)
    ).micro.values

    candidate = binary_result(
        y,
        np.full(len(y), probability)
    ).micro.values

    expected_brier = (
        q * (1.0 - q)
        + (probability - q) ** 2
    )

    assert candidate.brier_score == pytest.approx(
        expected_brier,
        abs=ATOL
    )

    assert candidate.brier_score >= (
        optimal.brier_score - ATOL
    )

    assert candidate.nll >= (
        optimal.nll - ATOL
    )

    assert candidate.ece == pytest.approx(
        abs(probability - q),
        abs=ATOL
    )


# 7. Empty and single-class support: 20 tests.

@pytest.mark.parametrize(
    "size",
    [0, 1, 10, 100, 500]
)
@pytest.mark.parametrize(
    "label",
    [0, 1]
)
@pytest.mark.parametrize(
    "active",
    [False, True]
)
def test_empty_and_single_class(
    size, label, active
):

    y = np.full(
        (size, 6),
        label,
        dtype=np.uint8
    )

    p = np.full(
        y.shape,
        0.3,
        dtype=np.float64
    )

    mask = np.full(
        y.shape,
        active,
        dtype=bool
    )

    result = validate_multilabel(
        y, p, mask
    )

    if size == 0 or not active:

        assert np.isnan(
            values(result.micro.values)
        ).all()

        assert result.macro.defined_class_count == 0

    else:

        assert np.isfinite(
            values(result.micro.values)
        ).all()

        assert result.macro.defined_class_count == 6


# 8. Invalid inputs: 33 tests.

def invalid_inputs():

    y = np.zeros(
        (10, 6),
        dtype=np.float64
    )

    p = np.full(
        y.shape,
        0.5,
        dtype=np.float64
    )

    mask = np.ones_like(
        y,
        dtype=bool
    )

    cases = [
        (y.tolist(), p, mask),
        (y, p.tolist(), mask),
        (y, p, mask.tolist()),

        (y.reshape(-1), p, mask),
        (y, p.reshape(-1), mask),
        (y, p, mask.reshape(-1)),

        (y[:, :5], p, mask),
        (y, p[:, :5], mask),
        (y, p, mask[:, :5]),

        (y[:5], p, mask),
        (y, p[:5], mask),
        (y, p, mask[:5]),

        (y.astype(object), p, mask),
        (y.astype(complex), p, mask),
        (y, p.astype(object), mask),
        (y, p.astype(np.int64), mask),
        (y, p, mask.astype(np.uint8)),
    ]

    for value in (
        np.nan, np.inf, -np.inf,
        -0.01, 1.01
    ):

        bad_p = p.copy()
        bad_p[0, 0] = value

        cases.append(
            (y, bad_p, mask)
        )

        inactive = mask.copy()
        inactive[0, 0] = False

        cases.append(
            (y, bad_p, inactive)
        )

    for value in (
        -1.0, 0.5, 2.0,
        np.nan, np.inf, -np.inf
    ):

        bad_y = y.copy()
        bad_y[0, 0] = value

        cases.append(
            (bad_y, p, mask)
        )

    return cases


@pytest.mark.parametrize(
    "y,p,mask",
    invalid_inputs()
)
def test_invalid_inputs(y, p, mask):

    with pytest.raises(
        CalibrationMetricsError
    ):

        compute_multilabel_calibration(
            y, p, mask
        )


# 9. Mask isolation: 6 tests.

@pytest.mark.parametrize(
    "inactive_value",
    [-999.0, 999.0, np.nan,
     np.inf, -np.inf, 0.5]
)
def test_mask_isolation(inactive_value):

    rng = np.random.default_rng(42)

    y = rng.integers(
        0, 2,
        size=(100, 6)
    ).astype(np.float64)

    p = rng.random(y.shape)

    mask = rng.random(y.shape) > 0.5

    baseline = compute_multilabel_calibration(
        y, p, mask
    ).to_dict()

    y[~mask] = inactive_value

    p[~mask] = rng.choice(
        [0.0, 0.5, 1.0],
        size=int((~mask).sum())
    )

    changed = compute_multilabel_calibration(
        y, p, mask
    ).to_dict()

    assert baseline == changed


# 10. Macro and micro ECE: 1 test.

def test_micro_ece_pooling():

    y = np.zeros(
        (100, 6),
        dtype=np.uint8
    )

    y[:, 1] = 1

    p = np.full(
        y.shape,
        0.5,
        dtype=np.float64
    )

    mask = np.zeros_like(
        y,
        dtype=bool
    )

    mask[:, :2] = True

    result = compute_multilabel_calibration(
        y, p, mask
    )

    assert result.macro.values.ece == pytest.approx(
        0.5,
        abs=ATOL
    )

    assert result.micro.values.ece == pytest.approx(
        0.0,
        abs=ATOL
    )

    assert result.macro.defined_class_count == 2


# 11. Row permutation: 10 tests.

@pytest.mark.parametrize(
    "seed",
    range(10)
)
def test_row_permutation(seed):

    rng = np.random.default_rng(seed)

    y = rng.integers(
        0, 2,
        size=(100, 6)
    )

    p = rng.random(y.shape)

    mask = rng.random(y.shape) > 0.5

    original = compute_multilabel_calibration(
        y, p, mask
    )

    order = rng.permutation(len(y))

    changed = compute_multilabel_calibration(
        y[order],
        p[order],
        mask[order]
    )

    assert_values(
        original.metric_matrix(),
        changed.metric_matrix()
    )

    assert_values(
        values(original.macro.values),
        values(changed.macro.values)
    )

    assert_values(
        values(original.micro.values),
        values(changed.micro.values)
    )


# 12. Input immutability: 3 tests.

@pytest.mark.parametrize(
    "dtype",
    [np.float16, np.float32, np.float64]
)
def test_input_immutability(dtype):

    rng = np.random.default_rng(42)

    y = rng.integers(
        0, 2,
        size=(30, 6)
    ).astype(np.float64)

    p = rng.random(
        y.shape
    ).astype(dtype)

    mask = rng.random(y.shape) > 0.5

    y[~mask] = np.nan

    original_y = y.copy()
    original_p = p.copy()
    original_mask = mask.copy()

    y.setflags(write=False)
    p.setflags(write=False)
    mask.setflags(write=False)

    result = compute_multilabel_calibration(
        y, p, mask
    )

    np.testing.assert_array_equal(
        y, original_y
    )

    np.testing.assert_array_equal(
        p, original_p
    )

    np.testing.assert_array_equal(
        mask, original_mask
    )

    assert not result.metric_matrix().flags.writeable


# 13. JSON serialization: 2 tests.

@pytest.mark.parametrize(
    "active",
    [False, True]
)
def test_json_serialization(active):

    y = np.zeros(
        (10, 6),
        dtype=np.uint8
    )

    p = np.full(
        y.shape,
        0.5,
        dtype=np.float64
    )

    mask = np.full(
        y.shape,
        active,
        dtype=bool
    )

    result = compute_multilabel_calibration(
        y, p, mask
    )

    payload = result.to_dict()

    serialized = json.dumps(
        payload,
        allow_nan=False
    )

    restored = json.loads(serialized)

    assert restored == payload

    if not active:

        assert all(
            value is None
            for value in restored[
                "micro"
            ]["metrics"].values()
        )

    payload["micro"]["metrics"]["nll"] = -999

    assert result.to_dict()[
        "micro"
    ]["metrics"]["nll"] != -999


# 14. Class order and result structure: 1 test.

def test_class_order_and_result_structure():

    expected_classes = (
        "Atelectasis",
        "Cardiomegaly",
        "Consolidation",
        "Pneumonia",
        "Pneumothorax",
        "Pleural Effusion",
    )

    assert tuple(CLASSES) == expected_classes

    assert tuple(METRIC_NAMES) == (
        "brier_score",
        "ece",
        "nll"
    )

    y = np.zeros(
        (10, 6),
        dtype=np.uint8
    )

    p = np.full(
        y.shape,
        0.5,
        dtype=np.float64
    )

    mask = np.ones_like(
        y,
        dtype=bool
    )

    result = compute_multilabel_calibration(
        y, p, mask
    )

    assert result.classes == expected_classes

    assert result.metric_matrix().shape == (6, 3)

    assert result.metric_matrix().dtype == np.float64

    assert result.sample_count == 10

    assert result.total_label_positions == 60

    assert result.valid_label_positions == 60

    assert result.ignored_label_positions == 0

    with pytest.raises(
        CalibrationMetricsError
    ):

        result.get_class("Unknown disease")
