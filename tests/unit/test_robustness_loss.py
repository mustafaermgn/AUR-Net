import pytest
import torch
import torch.nn as nn

from aur_net.losses.robustness import (
    RobustnessConsistencyLoss
)


@pytest.fixture
def criterion():
    return RobustnessConsistencyLoss()


def make_logits(batch_size=8, seed=42):

    generator = torch.Generator(
        device="cpu"
    ).manual_seed(seed)

    reference = torch.randn(
        batch_size,
        6,
        generator=generator
    )

    perturbed = (
        reference
        + torch.randn(
            batch_size,
            6,
            generator=generator
        ) * 0.25
    )

    return reference, perturbed


def independent_reference(reference, perturbed):

    p = reference.detach().double().sigmoid()
    q = perturbed.detach().double().sigmoid()

    numerator = (q - p).square().sum()

    denominator = q.numel()

    loss = numerator / denominator

    gradient = (
        2.0
        * (q - p)
        * q
        * (1.0 - q)
        / denominator
    )

    return loss, numerator, denominator, gradient


@pytest.mark.parametrize(
    "batch_size",
    [1, 2, 4, 8, 16]
)
def test_output_contract(
    criterion,
    batch_size
):

    reference, perturbed = make_logits(
        batch_size
    )

    result = criterion(
        reference,
        perturbed
    )

    assert result.loss.ndim == 0
    assert result.loss.dtype == torch.float32

    assert result.numerator.ndim == 0
    assert result.denominator.ndim == 0

    assert result.denominator.item() == batch_size * 6

    assert torch.isfinite(result.loss)

    assert 0.0 <= result.loss.item() <= 1.0


@pytest.mark.parametrize(
    "seed",
    [0, 1, 42, 123, 999]
)
def test_independent_fp64_reference(
    criterion,
    seed
):

    reference, perturbed = make_logits(
        seed=seed
    )

    result = criterion(
        reference,
        perturbed
    )

    expected_loss, numerator, denominator, _ = (
        independent_reference(
            reference,
            perturbed
        )
    )

    torch.testing.assert_close(
        result.loss.double(),
        expected_loss,
        atol=2e-7,
        rtol=1e-5
    )

    torch.testing.assert_close(
        result.numerator.double(),
        numerator,
        atol=2e-6,
        rtol=1e-5
    )

    assert result.denominator.item() == denominator


@pytest.mark.parametrize(
    "batch_size",
    [1, 3, 8, 16]
)
def test_analytical_gradient(
    criterion,
    batch_size
):

    reference, perturbed = make_logits(
        batch_size
    )

    reference.requires_grad_(True)
    perturbed.requires_grad_(True)

    result = criterion(
        reference,
        perturbed
    )

    _, _, _, expected_gradient = (
        independent_reference(
            reference,
            perturbed
        )
    )

    result.loss.backward()

    assert reference.grad is None

    assert perturbed.grad is not None

    assert torch.isfinite(
        perturbed.grad
    ).all()

    torch.testing.assert_close(
        perturbed.grad.double(),
        expected_gradient,
        atol=5e-8,
        rtol=1e-5
    )


@pytest.mark.parametrize(
    "value",
    [-100.0, -10.0, 0.0, 10.0, 100.0]
)
def test_identical_predictions(
    criterion,
    value
):

    reference = torch.full(
        (8, 6),
        value,
        requires_grad=True
    )

    perturbed = (
        reference.detach()
        .clone()
        .requires_grad_(True)
    )

    result = criterion(
        reference,
        perturbed
    )

    assert result.loss.item() == 0.0

    result.loss.backward()

    assert reference.grad is None

    assert torch.count_nonzero(
        perturbed.grad
    ).item() == 0


@pytest.mark.parametrize(
    "reference_value,perturbed_value",
    [
        (100.0, -100.0),
        (-100.0, 100.0),
        (1000.0, -1000.0),
        (-1000.0, 1000.0)
    ]
)
def test_extreme_logits(
    criterion,
    reference_value,
    perturbed_value
):

    reference = torch.full(
        (2, 6),
        reference_value
    )

    perturbed = torch.full(
        (2, 6),
        perturbed_value,
        requires_grad=True
    )

    result = criterion(
        reference,
        perturbed
    )

    assert torch.isfinite(result.loss)

    assert result.loss.item() == pytest.approx(
        1.0,
        abs=1e-6
    )

    result.loss.backward()

    assert torch.isfinite(
        perturbed.grad
    ).all()


@pytest.mark.parametrize(
    "dtype",
    [
        torch.float32,
        torch.float16,
        torch.bfloat16
    ]
)
def test_supported_float_dtypes(
    criterion,
    dtype
):

    reference, perturbed = make_logits()

    reference = reference.to(dtype)

    perturbed = (
        perturbed.to(dtype)
        .requires_grad_(True)
    )

    result = criterion(
        reference,
        perturbed
    )

    expected, _, _, _ = independent_reference(
        reference,
        perturbed
    )

    assert result.loss.dtype == torch.float32

    torch.testing.assert_close(
        result.loss.double(),
        expected,
        atol=2e-7,
        rtol=1e-5
    )

    result.loss.backward()

    assert torch.isfinite(
        perturbed.grad
    ).all()


@pytest.mark.parametrize(
    "class_index",
    range(6)
)
def test_class_isolation(
    criterion,
    class_index
):

    reference = torch.zeros(4, 6)

    perturbed = torch.zeros(4, 6)

    perturbed[:, class_index] = 1.0

    perturbed.requires_grad_(True)

    result = criterion(
        reference,
        perturbed
    )

    result.loss.backward()

    assert (
        perturbed.grad[:, class_index]
        .abs()
        .sum()
        .item()
        > 0
    )

    other_classes = [
        index
        for index in range(6)
        if index != class_index
    ]

    assert torch.count_nonzero(
        perturbed.grad[:, other_classes]
    ).item() == 0


@pytest.mark.parametrize(
    "sizes",
    [
        (8, 8),
        (8, 3),
        (1, 7),
        (2, 3, 5),
        (1, 1, 1),
        (8, 8, 2)
    ]
)
def test_gradient_accumulation(
    criterion,
    sizes
):

    reference, perturbed = make_logits(
        sum(sizes)
    )

    full_perturbed = (
        perturbed.clone()
        .requires_grad_(True)
    )

    full = criterion(
        reference,
        full_perturbed
    )

    full.loss.backward()

    accumulated = (
        perturbed.clone()
        .requires_grad_(True)
    )

    total_denominator = sum(sizes) * 6

    start = 0
    accumulated_loss = 0.0

    for size in sizes:

        end = start + size

        result = criterion(
            reference[start:end],
            accumulated[start:end]
        )

        contribution = (
            result.numerator
            / total_denominator
        )

        contribution.backward()

        accumulated_loss += (
            contribution.detach().item()
        )

        start = end

    assert accumulated_loss == pytest.approx(
        full.loss.item(),
        abs=2e-7
    )

    torch.testing.assert_close(
        accumulated.grad,
        full_perturbed.grad,
        atol=5e-8,
        rtol=1e-5
    )


def test_shared_parameter_gradient(
    criterion
):

    torch.manual_seed(42)

    model = nn.Linear(4, 6)

    reference_input = torch.randn(8, 4)

    perturbed_input = (
        reference_input + 0.1
    )

    reference = model(reference_input)
    perturbed = model(perturbed_input)

    reference.retain_grad()
    perturbed.retain_grad()

    result = criterion(
        reference,
        perturbed
    )

    result.loss.backward()

    assert reference.grad is None
    assert perturbed.grad is not None

    for parameter in model.parameters():

        assert parameter.grad is not None

        assert torch.isfinite(
            parameter.grad
        ).all()

    assert model.weight.grad.abs().sum() > 0


@pytest.mark.parametrize(
    "shape_a,shape_b",
    [
        ((8, 5), (8, 5)),
        ((8, 6), (4, 6)),
        ((6,), (6,)),
        ((0, 6), (0, 6)),
        ((2, 3, 6), (2, 3, 6))
    ]
)
def test_invalid_shapes(
    criterion,
    shape_a,
    shape_b
):

    reference = torch.zeros(shape_a)
    perturbed = torch.zeros(shape_b)

    with pytest.raises(
        (ValueError, TypeError, RuntimeError)
    ):
        criterion(
            reference,
            perturbed
        )


@pytest.mark.parametrize(
    "invalid_value",
    [
        float("nan"),
        float("inf"),
        float("-inf")
    ]
)
@pytest.mark.parametrize(
    "branch",
    ["reference", "perturbed"]
)
def test_nonfinite_inputs_rejected(
    criterion,
    invalid_value,
    branch
):

    reference = torch.zeros(2, 6)
    perturbed = torch.zeros(2, 6)

    if branch == "reference":
        reference[0, 0] = invalid_value
    else:
        perturbed[0, 0] = invalid_value

    with pytest.raises(
        (ValueError, TypeError, RuntimeError)
    ):
        criterion(
            reference,
            perturbed
        )


@pytest.mark.parametrize(
    "dtype",
    [torch.int32, torch.int64, torch.bool]
)
def test_nonfloating_inputs_rejected(
    criterion,
    dtype
):

    reference = torch.zeros(
        2, 6,
        dtype=dtype
    )

    perturbed = torch.zeros(2, 6)

    with pytest.raises(
        (ValueError, TypeError, RuntimeError)
    ):
        criterion(
            reference,
            perturbed
        )


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA unavailable"
)
def test_cuda_amp_contract():

    criterion = (
        RobustnessConsistencyLoss()
        .cuda()
    )

    reference, perturbed = make_logits()

    reference = (
        reference.cuda()
        .half()
        .requires_grad_(True)
    )

    perturbed = (
        perturbed.cuda()
        .half()
        .requires_grad_(True)
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        init_scale=1024.0
    )

    with torch.autocast(
        device_type="cuda",
        dtype=torch.float16
    ):

        result = criterion(
            reference,
            perturbed
        )

    assert result.loss.dtype == torch.float32

    _, _, _, expected = independent_reference(
        reference,
        perturbed
    )

    scaler.scale(
        result.loss
    ).backward()

    assert reference.grad is None

    actual = (
        perturbed.grad.double()
        / scaler.get_scale()
    )

    torch.testing.assert_close(
        actual,
        expected,
        atol=2e-5,
        rtol=2e-3
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA unavailable"
)
def test_cuda_gradient_underflow():

    criterion = (
        RobustnessConsistencyLoss()
        .cuda()
    )

    def probe(scale):

        reference = torch.zeros(
            8, 6,
            device="cuda",
            dtype=torch.float16
        )

        perturbed = torch.full(
            (8, 6),
            1e-6,
            device="cuda",
            dtype=torch.float16,
            requires_grad=True
        )

        result = criterion(
            reference,
            perturbed
        )

        (result.loss * scale).backward()

        assert torch.isfinite(
            perturbed.grad
        ).all()

        return torch.count_nonzero(
            perturbed.grad
        ).item()

    assert probe(1.0) == 0
    assert probe(1024.0) == 48


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA unavailable"
)
def test_cuda_overflow_skip_and_recovery():

    criterion = (
        RobustnessConsistencyLoss()
        .cuda()
    )

    parameter = nn.Parameter(
        torch.zeros(2, 6, device="cuda")
    )

    optimizer = torch.optim.SGD(
        [parameter],
        lr=0.1
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        init_scale=1024.0
    )

    reference = torch.ones(
        2, 6,
        device="cuda"
    )

    initial = parameter.detach().clone()

    # Controlled overflow on a disposable parameter.
    optimizer.zero_grad(set_to_none=True)

    result = criterion(
        reference,
        parameter
    )

    scaler.scale(
        result.loss
    ).backward()

    parameter.grad.fill_(
        float("inf")
    )

    old_scale = scaler.get_scale()

    scaler.step(optimizer)
    scaler.update()

    assert torch.equal(
        parameter.detach(),
        initial
    )

    assert scaler.get_scale() < old_scale

    # Verify a subsequent finite update succeeds.
    optimizer.zero_grad(set_to_none=True)

    result = criterion(
        reference,
        parameter
    )

    scaler.scale(
        result.loss
    ).backward()

    scaler.step(optimizer)
    scaler.update()

    assert torch.isfinite(parameter).all()

    assert not torch.equal(
        parameter.detach(),
        initial
    )
