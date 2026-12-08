
import numpy as np
import pytest
import torch

from aur_net.losses.classification import WeightedClassificationLoss
from aur_net.losses.anatomy import AnatomyAwareLoss
from aur_net.losses.robustness import RobustnessConsistencyLoss
from aur_net.losses.combined import CombinedAURLoss


LOSS_ATOL = 2e-6
LOSS_RTOL = 2e-5

GRAD_ATOL = 2e-6
GRAD_RTOL = 2e-4

ALPHA = torch.tensor(
    [1.0, 1.1, 1.8, 1.7, 2.5, 1.2],
    dtype=torch.float32
)


# Independent numerical references


def as_numpy(x):
    return x.detach().cpu().double().numpy()


def sigmoid(x):

    x = np.asarray(x, dtype=np.float64)
    result = np.empty_like(x)

    positive = x >= 0

    result[positive] = (
        1.0 / (1.0 + np.exp(-x[positive]))
    )

    exp_x = np.exp(x[~positive])

    result[~positive] = (
        exp_x / (1.0 + exp_x)
    )

    return result


def softplus(x):

    return (
        np.maximum(x, 0.0)
        + np.log1p(np.exp(-np.abs(x)))
    )


def classification_reference(z, y, w, alpha):

    denominator = np.sum(w)

    if denominator == 0:

        return 0.0, np.zeros_like(z)

    elementwise = (
        alpha * y * softplus(-z)
        + (1.0 - y) * softplus(z)
    )

    loss = np.sum(w * elementwise) / denominator

    gradient = (
        w * (
            (1.0 - y) * sigmoid(z)
            - alpha * y * sigmoid(-z)
        ) / denominator
    )

    return float(loss), gradient


def anatomy_reference(z, target):

    probability = sigmoid(z)

    bce = np.mean(
        target * softplus(-z)
        + (1.0 - target) * softplus(z)
    )

    bce_gradient = (
        probability - target
    ) / target.size

    p = probability.reshape(
        probability.shape[0], 3, -1
    )

    t = target.reshape(
        target.shape[0], 3, -1
    )

    intersection = np.sum(
        p * t, axis=-1, keepdims=True
    )

    numerator = 2.0 * intersection + 1e-6

    denominator = (
        np.sum(p, axis=-1, keepdims=True)
        + np.sum(t, axis=-1, keepdims=True)
        + 1e-6
    )

    dice = np.mean(
        1.0 - numerator / denominator
    )

    dice_gradient = (
        numerator - 2.0 * t * denominator
    ) / (denominator ** 2)

    dice_gradient *= p * (1.0 - p)

    dice_gradient /= (
        probability.shape[0] * 3
    )

    dice_gradient = dice_gradient.reshape(
        probability.shape
    )

    loss = 0.5 * bce + 0.5 * dice

    gradient = (
        0.5 * bce_gradient
        + 0.5 * dice_gradient
    )

    return (
        float(loss),
        float(bce),
        float(dice),
        gradient
    )


def robustness_reference(r, q):

    p = sigmoid(r)
    s = sigmoid(q)

    difference = s - p

    loss = np.mean(difference ** 2)

    gradient = (
        2.0 * difference
        * s * (1.0 - s)
        / difference.size
    )

    return float(loss), gradient


def assert_loss(actual, expected):

    assert actual.dtype == torch.float32

    assert torch.isfinite(actual).item()

    np.testing.assert_allclose(
        actual.detach().item(),
        expected,
        atol=LOSS_ATOL,
        rtol=LOSS_RTOL
    )


def assert_gradient(actual, expected):

    assert actual is not None

    assert torch.isfinite(actual).all().item()

    np.testing.assert_allclose(
        as_numpy(actual),
        expected,
        atol=GRAD_ATOL,
        rtol=GRAD_RTOL
    )


def make_masks(batch=1):

    masks = torch.zeros(
        batch, 3, 224, 224,
        dtype=torch.float32
    )

    masks[:, 0, 20:200, 15:100] = 1
    masks[:, 1, 20:200, 124:209] = 1
    masks[:, 2, 100:190, 70:155] = 1

    return masks


def make_classification():

    return WeightedClassificationLoss(
        ALPHA,
        validate_inputs=True
    )


def make_anatomy():

    return AnatomyAwareLoss(
        bce_coefficient=0.5,
        dice_coefficient=0.5,
        epsilon=1e-6,
        validate_inputs=True
    )


# 1. Classification: 24 tests


@pytest.mark.parametrize(
    "logit", [-1000.0, -20.0, 0.0, 1000.0]
)
@pytest.mark.parametrize(
    "target", [0.0, 0.5, 1.0]
)
@pytest.mark.parametrize(
    "weight", [0.3, 1.0]
)
def test_classification_fp64(logit, target, weight):

    z = torch.full(
        (2, 6), logit,
        requires_grad=True
    )

    y = torch.full_like(z, target)
    w = torch.full_like(z, weight)

    result = make_classification()(z, y, w)

    expected_loss, expected_gradient = (
        classification_reference(
            as_numpy(z),
            as_numpy(y),
            as_numpy(w),
            as_numpy(ALPHA)
        )
    )

    gradient = torch.autograd.grad(
        result.loss, z
    )[0]

    assert_loss(result.loss, expected_loss)

    assert_gradient(
        gradient, expected_gradient
    )


# 2. Uncertainty: 20 tests


STRATEGIES = [
    ("u_zero", 0.0, 1.0),
    ("u_one", 1.0, 1.0),
    ("u_ignore", 0.0, 0.0),
    ("u_soft", 0.5, 1.0),
    ("aur_weighted_soft", 0.5, 0.3)
]


@pytest.mark.parametrize(
    "strategy,target,weight",
    STRATEGIES
)
@pytest.mark.parametrize(
    "logit", [-10.0, -1.0, 0.0, 10.0]
)
def test_uncertainty_strategy(
    strategy, target, weight, logit
):

    z = torch.full(
        (1, 6), logit,
        requires_grad=True
    )

    y = torch.tensor([
        [target, 1.0, 0.0, 0.0, 1.0, 0.0]
    ])

    w = torch.tensor([
        [weight, 1.0, 0.7, 0.0, 1.0, 0.0]
    ])

    result = make_classification()(z, y, w)

    expected_loss, expected_gradient = (
        classification_reference(
            as_numpy(z),
            as_numpy(y),
            as_numpy(w),
            as_numpy(ALPHA)
        )
    )

    gradient = torch.autograd.grad(
        result.loss, z
    )[0]

    assert_loss(result.loss, expected_loss)

    assert_gradient(
        gradient, expected_gradient
    )

    assert torch.count_nonzero(
        gradient[w == 0]
    ).item() == 0


# 3. Anatomy: 12 tests


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize(
    "magnitude", [0.0, 5.0, 1000.0]
)
@pytest.mark.parametrize(
    "direction", [-1.0, 1.0]
)
def test_anatomy_fp64(
    batch, magnitude, direction
):

    masks = make_masks(batch)

    z = (
        (2.0 * masks - 1.0)
        * magnitude
        * direction
    ).requires_grad_(True)

    result = make_anatomy()(z, masks)

    expected, bce, dice, expected_gradient = (
        anatomy_reference(
            as_numpy(z),
            as_numpy(masks)
        )
    )

    gradient = torch.autograd.grad(
        result.loss, z
    )[0]

    assert_loss(result.loss, expected)
    assert_loss(result.bce_loss, bce)
    assert_loss(result.dice_loss, dice)

    assert_gradient(
        gradient, expected_gradient
    )

    assert 0.0 <= result.dice_loss.item() <= 1.0


# 4. Robustness: 16 tests


@pytest.mark.parametrize(
    "reference_logit", [-1000.0, -2.0, 0.0, 1000.0]
)
@pytest.mark.parametrize(
    "perturbed_logit", [-1000.0, -2.0, 0.0, 1000.0]
)
def test_robustness_fp64(
    reference_logit, perturbed_logit
):

    r = torch.full(
        (2, 6), reference_logit,
        requires_grad=True
    )

    q = torch.full(
        (2, 6), perturbed_logit,
        requires_grad=True
    )

    result = RobustnessConsistencyLoss()(r, q)

    expected, expected_gradient = (
        robustness_reference(
            as_numpy(r),
            as_numpy(q)
        )
    )

    rg, qg = torch.autograd.grad(
        result.loss,
        (r, q),
        allow_unused=True
    )

    assert rg is None

    assert_loss(result.loss, expected)

    assert_gradient(
        qg, expected_gradient
    )

    if reference_logit == perturbed_logit:

        assert result.loss.item() == 0.0

        assert torch.count_nonzero(
            qg
        ).item() == 0


# 5. Combined Loss: 16 tests


EXPERIMENTS = [
    (False, False, False),
    (True, False, False),
    (False, True, False),
    (False, False, True),
    (True, True, False),
    (True, False, True),
    (False, True, True),
    (True, True, True)
]


@pytest.mark.parametrize(
    "A,U,R", EXPERIMENTS
)
@pytest.mark.parametrize(
    "zero_supervision", [False, True]
)
def test_combined_fp64(
    A, U, R, zero_supervision
):

    generator = torch.Generator().manual_seed(42)

    z = torch.randn(
        1, 6, generator=generator
    ).requires_grad_(True)

    y = torch.tensor([
        [1.0, 0.0, 0.5, 1.0, 0.0, 0.0]
    ])

    w = torch.tensor([
        [1.0, 0.7, 0.3, 1.0, 0.0, 1.0]
    ])

    if not U:

        y[0, 2] = 0.0
        w[0, 2] = 0.0

    if zero_supervision:

        w.zero_()

    criterion = CombinedAURLoss(
        ALPHA,
        anatomy_enabled=A,
        uncertainty_enabled=U,
        robustness_enabled=R,
        anatomy_lambda=0.1 if A else 0.0,
        robustness_lambda=0.1 if R else 0.0
    )

    expected, zg = classification_reference(
        as_numpy(z),
        as_numpy(y),
        as_numpy(w),
        as_numpy(ALPHA)
    )

    kwargs = {}
    inputs = [z]
    expected_gradients = [zg]

    if A:

        masks = make_masks()

        a = torch.randn(
            masks.shape,
            generator=generator
        ).requires_grad_(True)

        anatomy_loss, _, _, ag = (
            anatomy_reference(
                as_numpy(a),
                as_numpy(masks)
            )
        )

        expected += 0.1 * anatomy_loss

        kwargs["anatomy_logits"] = a
        kwargs["anatomy_masks"] = masks

        inputs.append(a)
        expected_gradients.append(0.1 * ag)

    if R:

        q = torch.randn(
            1, 6,
            generator=generator
        ).requires_grad_(True)

        robust_loss, qg = (
            robustness_reference(
                as_numpy(z),
                as_numpy(q)
            )
        )

        expected += 0.1 * robust_loss

        kwargs["perturbed_logits"] = q

        inputs.append(q)
        expected_gradients.append(0.1 * qg)

    result = criterion(z, y, w, **kwargs)

    gradients = torch.autograd.grad(
        result.loss,
        tuple(inputs)
    )

    assert_loss(result.loss, expected)

    for actual, reference in zip(
        gradients,
        expected_gradients
    ):

        assert_gradient(actual, reference)

    expected_active = (
        not zero_supervision or A or R
    )

    assert bool(
        result.has_active_objective
    ) == expected_active


# 6. Numerical stability: 12 tests


@pytest.mark.parametrize(
    "factor",
    [1.0, 1e-6, 1e-15, 1e-30]
)
def test_weight_scale_invariance(factor):

    z = torch.tensor([
        [-5.0, -2.0, 0.0, 1.0, 3.0, 5.0]
    ], requires_grad=True)

    y = torch.tensor([
        [0.0, 1.0, 0.5, 0.0, 1.0, 0.0]
    ])

    w = torch.tensor([
        [1.0, 0.7, 0.3, 0.0, 1.0, 1.0]
    ])

    criterion = make_classification()

    first = criterion(z, y, w)
    second = criterion(z, y, w * factor)

    g1 = torch.autograd.grad(
        first.loss, z
    )[0]

    g2 = torch.autograd.grad(
        second.loss, z
    )[0]

    assert_loss(
        second.loss, first.loss.item()
    )

    assert_gradient(g2, as_numpy(g1))


@pytest.mark.parametrize(
    "logit", [-10000.0, 0.0, 10000.0]
)
def test_zero_supervision(logit):

    z = torch.full(
        (2, 6), logit,
        requires_grad=True
    )

    result = make_classification()(
        z,
        torch.ones_like(z),
        torch.zeros_like(z)
    )

    gradient = torch.autograd.grad(
        result.loss, z
    )[0]

    assert result.loss.item() == 0.0

    assert torch.count_nonzero(
        gradient
    ).item() == 0


@pytest.mark.parametrize(
    "value", [float("nan"), float("inf"), float("-inf")]
)
def test_nonfinite_classification(value):

    z = torch.zeros(1, 6)
    z[0, 0] = value

    with pytest.raises(ValueError):

        make_classification()(
            z,
            torch.ones_like(z),
            torch.ones_like(z)
        )


def test_nonfinite_anatomy():

    masks = make_masks()
    z = torch.zeros_like(masks)

    z[0, 0, 0, 0] = float("nan")

    with pytest.raises(ValueError):

        make_anatomy()(z, masks)


def test_nonfinite_robustness():

    r = torch.zeros(1, 6)
    q = torch.zeros(1, 6)

    q[0, 0] = float("inf")

    with pytest.raises(ValueError):

        RobustnessConsistencyLoss()(r, q)


# 7. Low precision and rounding: 12 tests


@pytest.mark.parametrize(
    "dtype",
    [torch.float16, torch.bfloat16, torch.float32]
)
@pytest.mark.parametrize(
    "scale", [1.0, 10.0]
)
def test_anatomy_rounding(dtype, scale):

    generator = torch.Generator().manual_seed(42)

    masks = make_masks()

    raw = torch.randn(
        masks.shape,
        generator=generator
    ) * scale

    low = raw.to(dtype).requires_grad_(True)

    fp32 = (
        low.detach().float()
        .requires_grad_(True)
    )

    criterion = make_anatomy()

    low_result = criterion(low, masks)
    fp32_result = criterion(fp32, masks)

    low_gradient = torch.autograd.grad(
        low_result.loss, low
    )[0]

    bce_gradient = torch.autograd.grad(
        0.5 * fp32_result.bce_loss,
        fp32,
        retain_graph=True
    )[0]

    dice_gradient = torch.autograd.grad(
        0.5 * fp32_result.dice_loss,
        fp32,
        retain_graph=True
    )[0]

    reference = torch.autograd.grad(
        fp32_result.loss, fp32
    )[0]

    assert_loss(
        low_result.loss,
        fp32_result.loss.item()
    )

    assert_gradient(
        low_gradient,
        as_numpy(reference)
    )

    b = bce_gradient.double()
    d = dice_gradient.double()
    r = reference.double()

    finfo = torch.finfo(dtype)

    smallest_subnormal = (
        finfo.tiny * finfo.eps
    )

    residual = (r - b - d).abs()

    bound = (
        2.0 * finfo.eps
        * (b.abs() + d.abs())
        + 2.0 * smallest_subnormal
        + residual
    )

    difference = (
        low_gradient.double() - r
    ).abs()

    assert torch.all(
        difference <= bound
    ).item()

    separate_rounding = (
        bce_gradient.to(dtype)
        + dice_gradient.to(dtype)
    )

    assert torch.equal(
        low_gradient,
        separate_rounding
    )


@pytest.mark.parametrize(
    "dtype",
    [torch.float16, torch.bfloat16, torch.float32]
)
@pytest.mark.parametrize(
    "component",
    ["classification", "robustness"]
)
def test_single_branch_precision(
    dtype, component
):

    low = torch.tensor([
        [-10.0, -2.0, 0.0, 1.0, 3.0, 10.0]
    ], dtype=dtype, requires_grad=True)

    fp32 = (
        low.detach().float()
        .requires_grad_(True)
    )

    if component == "classification":

        y = torch.tensor([
            [1.0, 0.0, 0.5, 1.0, 0.0, 1.0]
        ])

        w = torch.ones_like(y)

        criterion = make_classification()

        a = criterion(low, y, w)
        b = criterion(fp32, y, w)

    else:

        criterion = RobustnessConsistencyLoss()

        a = criterion(
            torch.zeros_like(low), low
        )

        b = criterion(
            torch.zeros_like(fp32), fp32
        )

    ga = torch.autograd.grad(
        a.loss, low
    )[0]

    gb = torch.autograd.grad(
        b.loss, fp32
    )[0]

    assert_loss(a.loss, b.loss.item())

    assert torch.equal(
        ga, gb.to(dtype)
    )


# 8. Independent finite differences: 8 tests


@pytest.mark.parametrize(
    "component",
    ["classification", "robustness"]
)
@pytest.mark.parametrize(
    "coordinate", [0, 1, 3, 5]
)
def test_finite_difference(
    component, coordinate
):

    z = np.array([
        [-2.0, -1.0, 0.0, 0.5, 1.0, 2.0]
    ], dtype=np.float64)

    y = np.array([
        [0.0, 1.0, 0.5, 1.0, 0.0, 1.0]
    ])

    w = np.array([
        [1.0, 0.7, 0.3, 1.0, 0.0, 1.0]
    ])

    alpha = as_numpy(ALPHA)

    reference = np.zeros_like(z)

    def evaluate(value):

        if component == "classification":

            return classification_reference(
                value, y, w, alpha
            )

        return robustness_reference(
            reference, value
        )

    _, analytical = evaluate(z)

    step = 1e-5

    plus = z.copy()
    minus = z.copy()

    plus[0, coordinate] += step
    minus[0, coordinate] -= step

    numerical = (
        evaluate(plus)[0]
        - evaluate(minus)[0]
    ) / (2.0 * step)

    np.testing.assert_allclose(
        numerical,
        analytical[0, coordinate],
        atol=1e-7,
        rtol=1e-5
    )

    production = torch.tensor(
        z,
        dtype=torch.float32,
        requires_grad=True
    )

    if component == "classification":

        result = make_classification()(
            production,
            torch.tensor(y, dtype=torch.float32),
            torch.tensor(w, dtype=torch.float32)
        )

    else:

        result = RobustnessConsistencyLoss()(
            torch.zeros_like(production),
            production
        )

    gradient = torch.autograd.grad(
        result.loss,
        production
    )[0]

    np.testing.assert_allclose(
        gradient[0, coordinate].item(),
        numerical,
        atol=GRAD_ATOL,
        rtol=GRAD_RTOL
    )
