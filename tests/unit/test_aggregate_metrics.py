import json
import math

import numpy as np
import pytest

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)

from aur_net.metrics.unified import (
    compute_unified_metrics,
)


CLASSES = (
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Pneumonia",
    "Pneumothorax",
    "Pleural Effusion",
)

METRICS = (
    "auroc",
    "average_precision",
    "f1",
    "precision",
    "sensitivity",
    "specificity",
    "accuracy",
    "balanced_accuracy",
    "brier_score",
    "ece",
    "nll",
)

TOL = 1e-12
EPS = 1e-7


def divide(a, b):
    return a / b if b else math.nan


def assert_value(actual, expected):

    if math.isnan(expected):
        assert math.isnan(actual)
    else:
        assert math.isfinite(actual)
        assert abs(actual - expected) <= TOL


def binary_reference(y, p, decisions):

    y = np.asarray(y)
    p = np.asarray(p, dtype=np.float64)
    decisions = np.asarray(
        decisions, dtype=bool
    )

    n = len(y)

    tp = int(np.sum(
        (y == 1) & decisions
    ))

    tn = int(np.sum(
        (y == 0) & ~decisions
    ))

    fp = int(np.sum(
        (y == 0) & decisions
    ))

    fn = int(np.sum(
        (y == 1) & ~decisions
    ))

    sensitivity = divide(tp, tp + fn)
    specificity = divide(tn, tn + fp)

    values = {
        "f1": divide(
            2 * tp, 2 * tp + fp + fn
        ),
        "precision": divide(tp, tp + fp),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "accuracy": divide(tp + tn, n),
        "balanced_accuracy": (
            sensitivity + specificity
        ) / 2,
    }

    if len(np.unique(y)) == 2:

        values["auroc"] = float(
            roc_auc_score(y, p)
        )

        values["average_precision"] = float(
            average_precision_score(y, p)
        )

    else:

        values["auroc"] = math.nan
        values["average_precision"] = math.nan

    if not n:

        values.update({
            "brier_score": math.nan,
            "ece": math.nan,
            "nll": math.nan,
        })

        return values, (tp, tn, fp, fn)

    values["brier_score"] = math.fsum(
        (float(a) - float(b)) ** 2
        for a, b in zip(y, p)
    ) / n

    clipped = np.clip(
        p, EPS, 1.0 - EPS
    )

    values["nll"] = math.fsum(
        -math.log(float(prob))
        if target == 1
        else -math.log1p(-float(prob))
        for target, prob in zip(y, clipped)
    ) / n

    edges = np.linspace(
        0.0, 1.0, 16
    )

    contributions = []

    for i in range(15):

        if i == 14:

            selected = (
                (p >= edges[i])
                & (p <= edges[i + 1])
            )

        else:

            selected = (
                (p >= edges[i])
                & (p < edges[i + 1])
            )

        count = int(selected.sum())

        if count:

            residual = math.fsum(
                float(prob) - float(target)
                for target, prob
                in zip(y[selected], p[selected])
            )

            contributions.append(
                abs(residual) / n
            )

    values["ece"] = math.fsum(
        contributions
    )

    return values, (tp, tn, fp, fn)


def verify(y, p, mask, thresholds=0.5):

    result = compute_unified_metrics(
        y, p, mask, thresholds
    )

    assert result.classes == CLASSES
    assert result.metric_names == METRICS

    assert result.sample_count == len(y)

    assert (
        result.total_label_positions == y.size
    )

    assert (
        result.valid_label_positions
        == int(mask.sum())
    )

    assert (
        result.ignored_label_positions
        == int((~mask).sum())
    )

    thresholds = (
        np.full(6, thresholds)
        if np.isscalar(thresholds)
        else np.asarray(thresholds)
    )

    probabilities = p.astype(np.float64)

    decisions = (
        probabilities >= thresholds[None, :]
    )

    references = []

    for c, disease in enumerate(CLASSES):

        active = mask[:, c]

        active_y = y[active, c]
        active_p = probabilities[active, c]

        expected, counts = binary_reference(
            active_y,
            active_p,
            decisions[active, c],
        )

        references.append(expected)

        item = result.get_class(disease)

        assert (
            item.support.valid_samples
            == len(active_y)
        )

        assert (
            item.support.positive_support
            == int(np.sum(active_y == 1))
        )

        assert (
            item.support.negative_support
            == int(np.sum(active_y == 0))
        )

        assert (
            item.support.ignored_samples
            == len(y) - len(active_y)
        )

        assert tuple(
            getattr(item.classification, field)
            for field in ("tp", "tn", "fp", "fn")
        ) == counts

        for metric in METRICS:

            assert_value(
                item.get_metric(metric),
                expected[metric],
            )

    pooled, pooled_counts = binary_reference(
        y[mask],
        probabilities[mask],
        decisions[mask],
    )

    for metric in METRICS:

        defined = tuple(
            CLASSES[i]
            for i, values in enumerate(references)
            if not math.isnan(values[metric])
        )

        undefined = tuple(
            disease
            for disease in CLASSES
            if disease not in defined
        )

        valid = [
            values[metric]
            for values in references
            if not math.isnan(values[metric])
        ]

        expected_macro = (
            math.fsum(valid) / len(valid)
            if valid
            else math.nan
        )

        macro = result.get_macro(metric)

        assert macro.defined_classes == defined
        assert macro.undefined_classes == undefined

        assert_value(
            macro.value,
            expected_macro,
        )

        assert_value(
            result.micro.get_metric(metric),
            pooled[metric],
        )

    assert tuple(
        getattr(
            result.micro.threshold.counts,
            field,
        )
        for field in ("tp", "tn", "fp", "fn")
    ) == pooled_counts

    assert (
        result.micro.valid_support
        == int(mask.sum())
    )

    assert (
        result.micro.ignored_support
        == int((~mask).sum())
    )

    assert (
        result.micro.positive_support
        == int(np.sum(y[mask] == 1))
    )

    assert (
        result.micro.negative_support
        == int(np.sum(y[mask] == 0))
    )

    assert result.metric_matrix().shape == (6, 11)

    assert len(result.flat_metrics()) == 22

    payload = result.to_dict()

    assert json.loads(
        json.dumps(payload, allow_nan=False)
    ) == payload

    return result


@pytest.mark.parametrize(
    "mode",
    [
        "perfect",
        "reversed",
        "tied",
        "low",
        "high",
    ],
)
def test_known_examples(mode):

    y = np.tile(
        np.array([[0], [1]], dtype=np.uint8),
        (1, 6),
    )

    mask = np.ones_like(y, dtype=bool)

    if mode == "perfect":
        p = y.astype(np.float64)
    elif mode == "reversed":
        p = 1.0 - y
    elif mode == "tied":
        p = np.full(y.shape, 0.5)
    elif mode == "low":
        p = np.full(y.shape, 0.1)
    else:
        p = np.full(y.shape, 0.9)

    verify(y, p, mask)


@pytest.mark.parametrize(
    "pattern", range(64)
)
def test_all_class_support_patterns(pattern):

    rng = np.random.default_rng(pattern)

    y = np.tile(
        np.array([[0], [1]], dtype=np.uint8),
        (1, 6),
    )

    p = rng.random(y.shape)

    mask = np.zeros_like(y, dtype=bool)

    for c in range(6):

        mask[:, c] = bool(
            pattern & (1 << c)
        )

    verify(y, p, mask)


@pytest.mark.parametrize(
    "n", [2, 16, 128]
)
@pytest.mark.parametrize(
    "density", [0.1, 0.5, 1.0]
)
@pytest.mark.parametrize(
    "dtype", [np.float32, np.float64]
)
@pytest.mark.parametrize(
    "tied", [False, True]
)
def test_randomized_aggregate(
    n, density, dtype, tied
):

    rng = np.random.default_rng(
        42 + n
    )

    prevalence = rng.uniform(
        0.02, 0.98, size=6
    )

    y = (
        rng.random((n, 6))
        < prevalence
    ).astype(np.uint8)

    p = rng.random(y.shape).astype(dtype)

    if tied:
        p = np.round(p, 1)

    mask = rng.random(y.shape) < density

    thresholds = rng.random(6)

    verify(y, p, mask, thresholds)


@pytest.mark.parametrize(
    "n", [0, 1, 10]
)
@pytest.mark.parametrize(
    "label", [0, 1]
)
@pytest.mark.parametrize(
    "active", [False, True]
)
@pytest.mark.parametrize(
    "probability", [0.0, 0.5, 1.0]
)
def test_empty_and_single_class(
    n, label, active, probability
):

    y = np.full(
        (n, 6), label, dtype=np.uint8
    )

    p = np.full(
        y.shape, probability,
        dtype=np.float64,
    )

    mask = np.full(
        y.shape, active, dtype=bool
    )

    verify(y, p, mask)


BOUNDARIES = [
    (float(edge), float(probability))
    for edge in np.linspace(0.0, 1.0, 16)
    for probability in (
        np.nextafter(edge, -np.inf),
        edge,
        np.nextafter(edge, np.inf),
    )
    if 0.0 <= probability <= 1.0
]


@pytest.mark.parametrize(
    "threshold,probability",
    BOUNDARIES,
)
def test_ece_and_threshold_boundaries(
    threshold, probability
):

    y = np.tile(
        np.array([[0], [1]], dtype=np.uint8),
        (1, 6),
    )

    p = np.full(
        y.shape, probability
    )

    mask = np.ones_like(y, dtype=bool)

    verify(
        y, p, mask,
        thresholds=threshold,
    )


@pytest.mark.parametrize(
    "edge", [EPS, 1.0 - EPS]
)
@pytest.mark.parametrize(
    "direction", [-1, 0, 1]
)
def test_nll_boundaries(edge, direction):

    probability = edge

    if direction < 0:
        probability = np.nextafter(
            edge, -np.inf
        )

    elif direction > 0:
        probability = np.nextafter(
            edge, np.inf
        )

    y = np.tile(
        np.array([[0], [1]], dtype=np.uint8),
        (1, 6),
    )

    p = np.full(y.shape, probability)

    mask = np.ones_like(y, dtype=bool)

    verify(y, p, mask)


def test_cross_class_ranking():

    y = np.zeros((2, 6), dtype=np.uint8)
    y[1, :2] = 1

    p = np.full(y.shape, 0.5)

    p[:, 0] = [0.1, 0.2]
    p[:, 1] = [0.8, 0.9]

    mask = np.zeros_like(y, dtype=bool)
    mask[:, :2] = True

    result = verify(y, p, mask)

    assert_value(
        result.get_macro("auroc").value,
        1.0,
    )

    assert_value(
        result.micro.get_metric("auroc"),
        0.75,
    )


def test_micro_ece_cancellation():

    y = np.zeros((1, 6), dtype=np.uint8)
    y[0, 1] = 1

    p = np.full(y.shape, 0.5)

    mask = np.zeros_like(y, dtype=bool)
    mask[:, :2] = True

    result = verify(y, p, mask)

    assert_value(
        result.get_macro("ece").value,
        0.5,
    )

    assert_value(
        result.micro.get_metric("ece"),
        0.0,
    )


@pytest.mark.parametrize("seed", range(10))
def test_mask_isolation(seed):

    rng = np.random.default_rng(seed)

    y = rng.integers(
        0, 2, size=(32, 6)
    ).astype(np.float64)

    p = rng.random(y.shape)

    mask = rng.random(y.shape) < 0.5

    original = verify(y, p, mask)

    y[~mask] = np.nan

    p[~mask] = rng.random(
        int((~mask).sum())
    )

    changed = verify(y, p, mask)

    assert (
        original.to_dict()
        == changed.to_dict()
    )


@pytest.mark.parametrize("seed", range(10))
def test_row_permutation(seed):

    rng = np.random.default_rng(seed)

    y = rng.integers(
        0, 2, size=(32, 6)
    )

    p = rng.random(y.shape)

    mask = rng.random(y.shape) < 0.5

    thresholds = rng.random(6)

    first = verify(
        y, p, mask, thresholds
    )

    order = rng.permutation(len(y))

    second = verify(
        y[order],
        p[order],
        mask[order],
        thresholds,
    )

    for metric in METRICS:

        assert_value(
            first.get_macro(metric).value,
            second.get_macro(metric).value,
        )

        assert_value(
            first.micro.get_metric(metric),
            second.micro.get_metric(metric),
        )

        for disease in CLASSES:

            assert_value(
                first.get_class(
                    disease
                ).get_metric(metric),
                second.get_class(
                    disease
                ).get_metric(metric),
            )


@pytest.mark.parametrize(
    "seed", range(5)
)
def test_threshold_independence(seed):

    rng = np.random.default_rng(seed)

    y = rng.integers(
        0, 2, size=(32, 6)
    )

    p = rng.random(y.shape)

    mask = np.ones_like(y, dtype=bool)

    low = verify(
        y, p, mask, thresholds=0.0
    )

    high = verify(
        y, p, mask, thresholds=1.0
    )

    for metric in (
        "auroc",
        "average_precision",
        "brier_score",
        "ece",
        "nll",
    ):

        assert_value(
            low.get_macro(metric).value,
            high.get_macro(metric).value,
        )

        assert_value(
            low.micro.get_metric(metric),
            high.micro.get_metric(metric),
        )

        for disease in CLASSES:

            assert_value(
                low.get_class(
                    disease
                ).get_metric(metric),
                high.get_class(
                    disease
                ).get_metric(metric),
            )

    assert (
        low.micro.threshold.counts.tp
        != high.micro.threshold.counts.tp
    )


@pytest.mark.parametrize(
    "seed", range(3)
)
def test_input_immutability(seed):

    rng = np.random.default_rng(seed)

    y = rng.integers(
        0, 2, size=(32, 6)
    )

    p = rng.random(y.shape)

    mask = rng.random(y.shape) < 0.5

    thresholds = rng.random(6)

    arrays = (y, p, mask, thresholds)

    copies = tuple(
        item.copy() for item in arrays
    )

    result = verify(*arrays)

    for actual, expected in zip(
        arrays, copies
    ):

        assert np.array_equal(
            actual, expected
        )

    payload = result.to_dict()

    payload.clear()

    assert result.to_dict()


@pytest.mark.parametrize(
    "case",
    [
        "target_shape",
        "probability_shape",
        "mask_shape",
        "target_value",
        "probability_nan",
        "probability_inf",
        "probability_negative",
        "probability_above_one",
        "mask_dtype",
        "threshold_shape",
        "threshold_nan",
        "threshold_negative",
        "threshold_above_one",
    ],
)
def test_invalid_inputs(case):

    y = np.zeros((2, 6), dtype=np.float64)

    p = np.full(y.shape, 0.5)

    mask = np.ones_like(y, dtype=bool)

    thresholds = np.full(6, 0.5)

    if case == "target_shape":
        y = y[:, :5]
    elif case == "probability_shape":
        p = p[:, :5]
    elif case == "mask_shape":
        mask = mask[:, :5]
    elif case == "target_value":
        y[0, 0] = 2
    elif case == "probability_nan":
        p[0, 0] = np.nan
    elif case == "probability_inf":
        p[0, 0] = np.inf
    elif case == "probability_negative":
        p[0, 0] = -0.1
    elif case == "probability_above_one":
        p[0, 0] = 1.1
    elif case == "mask_dtype":
        mask = mask.astype(np.uint8)
    elif case == "threshold_shape":
        thresholds = thresholds[:5]
    elif case == "threshold_nan":
        thresholds[0] = np.nan
    elif case == "threshold_negative":
        thresholds[0] = -0.1
    elif case == "threshold_above_one":
        thresholds[0] = 1.1

    with pytest.raises(ValueError):

        compute_unified_metrics(
            y, p, mask, thresholds
        )


def test_empty_json_serialization():

    y = np.empty((0, 6), dtype=np.uint8)

    p = np.empty((0, 6), dtype=np.float64)

    mask = np.empty((0, 6), dtype=bool)

    result = verify(y, p, mask)

    payload = result.to_dict()

    serialized = json.dumps(
        payload, allow_nan=False
    )

    assert "NaN" not in serialized

    assert "Infinity" not in serialized

    for metric in METRICS:

        assert math.isnan(
            result.get_macro(metric).value
        )

        assert math.isnan(
            result.micro.get_metric(metric)
        )
