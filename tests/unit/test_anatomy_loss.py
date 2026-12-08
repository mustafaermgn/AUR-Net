
import numpy as np
import pytest
import torch

from torch import nn

from aur_net.losses.anatomy import AnatomyAwareLoss


@pytest.fixture
def criterion():

    return AnatomyAwareLoss(
        bce_coefficient=0.5,
        dice_coefficient=0.5,
        epsilon=1e-6
    )


def make_masks(batch=2):

    masks = torch.zeros(
        batch, 3, 224, 224,
        dtype=torch.float32
    )

    masks[:, 0, 40:160, 30:110] = 1

    masks[:, 1, 40:160, 100:190] = 1

    masks[:, 2, 100:180, 80:150] = 1

    return masks


def reference(logits, masks):

    z = logits.detach().cpu().numpy().astype(
        np.float64
    )

    m = masks.detach().cpu().numpy().astype(
        np.float64
    )

    p = 1 / (1 + np.exp(-z))

    bce = (
        np.maximum(z, 0)
        - z * m
        + np.log1p(np.exp(-np.abs(z)))
    ).mean()

    a = (
        2 * (p * m).sum(axis=(2, 3))
        + 1e-6
    )

    b = (
        p.sum(axis=(2, 3))
        + m.sum(axis=(2, 3))
        + 1e-6
    )

    dice = (1 - a / b).mean()

    return float(bce), float(dice)


def test_default_coefficients():

    masks = make_masks()

    logits = torch.zeros_like(masks)

    default = AnatomyAwareLoss()

    explicit = AnatomyAwareLoss(
        bce_coefficient=0.5,
        dice_coefficient=0.5,
        epsilon=1e-6
    )

    assert torch.allclose(
        default(logits, masks).loss,
        explicit(logits, masks).loss
    )


def test_scalar_loss(criterion):

    masks = make_masks()

    result = criterion(
        torch.zeros_like(masks),
        masks
    )

    assert result.loss.ndim == 0


def test_float32_loss(criterion):

    masks = make_masks()

    result = criterion(
        torch.zeros_like(masks),
        masks
    )

    assert result.loss.dtype == torch.float32


def test_perfect_prediction(criterion):

    masks = make_masks()

    logits = torch.where(
        masks == 1,
        20.0,
        -20.0
    )

    assert criterion(
        logits, masks
    ).loss.item() < 1e-6


def test_opposite_prediction(criterion):

    masks = make_masks()

    logits = torch.where(
        masks == 1,
        -20.0,
        20.0
    )

    result = criterion(logits, masks)

    assert result.loss.item() == pytest.approx(
        10.5, abs=1e-6
    )


def test_prediction_ordering(criterion):

    masks = make_masks()

    perfect = torch.where(
        masks == 1, 20.0, -20.0
    )

    neutral = torch.zeros_like(masks)

    opposite = -perfect

    assert (
        criterion(perfect, masks).loss
        < criterion(neutral, masks).loss
        < criterion(opposite, masks).loss
    )


@pytest.mark.parametrize(
    "seed", [42, 123, 2026]
)
def test_independent_reference(criterion, seed):

    masks = make_masks()

    generator = torch.Generator().manual_seed(seed)

    logits = torch.randn(
        masks.shape,
        generator=generator
    ) * 2

    bce, dice = reference(logits, masks)

    result = criterion(logits, masks)

    assert result.bce_loss.item() == pytest.approx(
        bce, abs=1e-7, rel=1e-6
    )

    assert result.dice_loss.item() == pytest.approx(
        dice, abs=1e-7, rel=1e-6
    )

    assert result.loss.item() == pytest.approx(
        0.5 * bce + 0.5 * dice,
        abs=1e-7,
        rel=1e-6
    )


@pytest.mark.parametrize(
    "batch", [1, 2, 3, 8]
)
def test_denominators(criterion, batch):

    masks = make_masks(batch)

    result = criterion(
        torch.zeros_like(masks),
        masks
    )

    assert (
        result.bce_denominator.item()
        == masks.numel()
    )

    assert (
        result.dice_denominator.item()
        == batch * 3
    )


def test_overlapping_organs(criterion):

    masks = make_masks()

    assert (masks.sum(dim=1) > 1).any()

    logits = torch.where(
        masks == 1,
        20.0,
        -20.0
    )

    assert criterion(
        logits, masks
    ).loss.item() < 1e-6


def test_finite_gradients(criterion):

    masks = make_masks()

    logits = torch.zeros_like(
        masks,
        requires_grad=True
    )

    criterion(logits, masks).loss.backward()

    assert logits.grad is not None

    assert torch.isfinite(
        logits.grad
    ).all()


def test_gradient_direction(criterion):

    masks = make_masks()

    logits = torch.zeros_like(
        masks,
        requires_grad=True
    )

    criterion(logits, masks).loss.backward()

    assert (logits.grad[masks == 1] < 0).all()

    assert (logits.grad[masks == 0] > 0).all()


def test_extreme_logits(criterion):

    masks = make_masks()

    logits = torch.where(
        masks == 1,
        -1000.0,
        1000.0
    ).requires_grad_()

    result = criterion(logits, masks)

    assert torch.isfinite(result.loss)

    result.loss.backward()

    assert torch.isfinite(logits.grad).all()


@pytest.mark.parametrize(
    "dtype",
    [
        torch.float16,
        torch.bfloat16,
        torch.float32
    ]
)
def test_precision_inputs(criterion, dtype):

    masks = make_masks()

    logits = torch.zeros(
        masks.shape,
        dtype=dtype,
        requires_grad=True
    )

    result = criterion(logits, masks)

    assert result.loss.dtype == torch.float32

    assert torch.isfinite(result.loss)

    result.loss.backward()

    assert logits.grad.dtype == dtype

    assert torch.isfinite(logits.grad).all()


@pytest.mark.parametrize(
    "invalid_value",
    [-1.0, 0.5, 2.0, float("nan")]
)
def test_invalid_masks(criterion, invalid_value):

    masks = make_masks()

    masks[0, 0, 0, 0] = invalid_value

    with pytest.raises((ValueError, TypeError)):

        criterion(
            torch.zeros_like(masks),
            masks
        )


@pytest.mark.parametrize(
    "invalid_value",
    [float("nan"), float("inf"), -float("inf")]
)
def test_nonfinite_logits(criterion, invalid_value):

    masks = make_masks()

    logits = torch.zeros_like(masks)

    logits[0, 0, 0, 0] = invalid_value

    with pytest.raises((ValueError, TypeError)):

        criterion(logits, masks)


def test_shape_mismatch(criterion):

    masks = make_masks()

    logits = torch.zeros(
        2, 2, 224, 224
    )

    with pytest.raises((ValueError, TypeError)):

        criterion(logits, masks)


def test_no_trainable_parameters(criterion):

    assert sum(
        p.numel()
        for p in criterion.parameters()
    ) == 0


def test_unequal_microbatch_loss(criterion):

    masks = make_masks(3)

    generator = torch.Generator().manual_seed(42)

    logits = torch.randn(
        masks.shape,
        generator=generator
    )

    full = criterion(logits, masks)

    first = criterion(
        logits[:1], masks[:1]
    )

    second = criterion(
        logits[1:], masks[1:]
    )

    accumulated = (
        first.loss + 2 * second.loss
    ) / 3

    assert torch.allclose(
        accumulated,
        full.loss,
        atol=1e-7,
        rtol=1e-6
    )


def test_unequal_microbatch_gradient(criterion):

    masks = make_masks(3)

    generator = torch.Generator().manual_seed(42)

    original = torch.randn(
        masks.shape,
        generator=generator
    )

    full = original.clone().requires_grad_()

    criterion(
        full, masks
    ).loss.backward()

    first = (
        original[:1].clone().requires_grad_()
    )

    second = (
        original[1:].clone().requires_grad_()
    )

    (
        criterion(
            first, masks[:1]
        ).loss / 3
    ).backward()

    (
        criterion(
            second, masks[1:]
        ).loss * 2 / 3
    ).backward()

    combined_gradient = torch.cat(
        [first.grad, second.grad],
        dim=0
    )

    assert torch.allclose(
        full.grad,
        combined_gradient,
        atol=1e-10,
        rtol=1e-4
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA unavailable"
)
def test_cuda_cpu_agreement(criterion):

    masks = make_masks()

    logits = torch.zeros_like(masks)

    cpu = criterion(logits, masks).loss

    gpu = criterion.cuda()(
        logits.cuda(),
        masks.cuda()
    ).loss

    assert torch.allclose(
        cpu,
        gpu.cpu(),
        atol=1e-7,
        rtol=1e-6
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA unavailable"
)
def test_cuda_amp_optimizer(criterion):

    torch.manual_seed(42)

    masks = make_masks().cuda()

    model = nn.Conv2d(
        1, 3, kernel_size=1
    ).cuda()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        init_scale=1024
    )

    inputs = torch.randn(
        2, 1, 224, 224,
        device="cuda"
    )

    before = model.weight.detach().clone()

    optimizer.zero_grad(set_to_none=True)

    with torch.autocast(
        device_type="cuda",
        dtype=torch.float16
    ):

        logits = model(inputs)

        result = criterion.cuda()(
            logits, masks
        )

    assert logits.dtype == torch.float16

    assert result.loss.dtype == torch.float32

    scaler.scale(result.loss).backward()

    scaler.unscale_(optimizer)

    assert all(
        p.grad is not None
        and torch.isfinite(p.grad).all()
        for p in model.parameters()
    )

    scaler.step(optimizer)

    scaler.update()

    assert not torch.equal(
        before, model.weight.detach()
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA unavailable"
)
def test_cuda_overflow_protection():

    model = nn.Linear(2, 1).cuda()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        init_scale=1024
    )

    optimizer.zero_grad(set_to_none=True)

    x = torch.ones(2, 2, device="cuda")

    with torch.autocast(
        device_type="cuda",
        dtype=torch.float16
    ):

        loss = model(x).float().square().mean()

    scaler.scale(loss).backward()

    model.weight.grad[0, 0] = float("inf")

    before = [
        p.detach().clone()
        for p in model.parameters()
    ]

    scaler.step(optimizer)

    scaler.update()

    assert scaler.get_scale() < 1024

    assert all(
        torch.equal(old, new.detach())
        for old, new in zip(
            before, model.parameters()
        )
    )
