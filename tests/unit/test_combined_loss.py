import pytest
import torch
import torch.nn.functional as F

from pathlib import Path
from aur_net.losses.factory import create_loss
from aur_net.utils.config import load_config

ROOT = Path(r"D:\Datasets\AUR-Net\project")
BASE = ROOT / "configs" / "base.json"

EXPERIMENTS = sorted(
    (ROOT / "configs" / "experiments").glob("e0*.json")
)

assert len(EXPERIMENTS) == 8


def build(experiment, device="cpu"):

    config = load_config(
        base_path=BASE,
        experiment_path=experiment
    )

    criterion = create_loss(
        config,
        validate_inputs=True
    ).to(device)

    return config, criterion


def inputs(config, device="cpu", dtype=torch.float32,
           scenario="mixed"):

    g = torch.Generator().manual_seed(42)

    logits = (
        torch.randn(2, 6, generator=g)
        .to(device=device, dtype=dtype)
        .requires_grad_(True)
    )

    targets = torch.tensor([
        [1, 0, 0.5, 1, 0, 0],
        [0, 1, 0, 0.5, 1, 0]
    ], dtype=torch.float32, device=device)

    weights = torch.tensor([
        [1, 1, 0.3, 0.7, 0, 1],
        [1, 0, 1, 0.3, 1, 0.7]
    ], dtype=torch.float32, device=device)

    if scenario == "ignored":
        weights.zero_()

    elif scenario == "fractional":
        weights.zero_()
        weights[0, 2] = 0.3

    elif scenario == "extreme":
        with torch.no_grad():
            logits[0].fill_(1000)
            logits[1].fill_(-1000)

    kwargs = {}

    if config["model"]["anatomy_enabled"]:

        anatomy = (
            torch.randn(2, 3, 224, 224, generator=g)
            .to(device=device, dtype=dtype)
            .requires_grad_(True)
        )

        masks = torch.zeros(
            2, 3, 224, 224,
            device=device,
            dtype=torch.float32
        )

        masks[:, 0, 30:190, 20:100] = 1
        masks[:, 1, 30:190, 120:200] = 1
        masks[:, 2, 90:190, 75:150] = 1

        kwargs["anatomy_logits"] = anatomy
        kwargs["anatomy_masks"] = masks

    if config["model"]["robustness_enabled"]:

        perturbed = (
            logits.detach().clone() + 0.2
        ).requires_grad_(True)

        kwargs["perturbed_logits"] = perturbed

    return logits, targets, weights, kwargs


@pytest.mark.parametrize("experiment", EXPERIMENTS)
def test_factory_configuration(experiment):

    config, criterion = build(experiment)

    assert (
        criterion.anatomy is not None
    ) == config["model"]["anatomy_enabled"]

    assert (
        criterion.robustness is not None
    ) == config["model"]["robustness_enabled"]

    assert criterion.uncertainty_enabled == (
        config["model"]["uncertainty_enabled"]
    )


@pytest.mark.parametrize("experiment", EXPERIMENTS)
@pytest.mark.parametrize(
    "scenario",
    ["mixed", "ignored", "fractional", "extreme"]
)
def test_combined_formula(experiment, scenario):

    config, criterion = build(experiment)

    z, y, w, kwargs = inputs(
        config, scenario=scenario
    )

    result = criterion(z, y, w, **kwargs)

    # Independent FP64 classification reference.

    alpha = criterion.classification.pos_weight.double()

    z64 = z.detach().double()
    y64 = y.double()
    w64 = w.double()

    elementwise = (
        alpha * y64 * F.softplus(-z64)
        + (1 - y64) * F.softplus(z64)
    )

    denominator = w64.sum()

    cls = (
        (elementwise * w64).sum() / denominator
        if denominator.item() > 0
        else torch.zeros((), dtype=torch.float64)
    )

    expected = cls

    torch.testing.assert_close(
        result.classification_loss.double(),
        cls,
        rtol=2e-6,
        atol=2e-7
    )

    if config["model"]["anatomy_enabled"]:

        a = kwargs["anatomy_logits"].detach().double()
        m = kwargs["anatomy_masks"].double()

        bce = (
            m * F.softplus(-a)
            + (1 - m) * F.softplus(a)
        ).mean()

        p = a.sigmoid()

        dice = 1 - (
            2 * (p * m).sum(dim=(2, 3)) + 1e-6
        ) / (
            p.sum(dim=(2, 3))
            + m.sum(dim=(2, 3))
            + 1e-6
        )

        anatomy = 0.5 * bce + 0.5 * dice.mean()

        torch.testing.assert_close(
            result.anatomy_loss.double(),
            anatomy,
            rtol=2e-6,
            atol=2e-7
        )

        expected = expected + (
            config["loss"]["anatomy_lambda"] * anatomy
        )

    else:
        assert result.anatomy_loss.item() == 0

    if config["model"]["robustness_enabled"]:

        q = kwargs["perturbed_logits"].detach().double()

        robust = (
            z64.sigmoid() - q.sigmoid()
        ).square().mean()

        torch.testing.assert_close(
            result.robustness_loss.double(),
            robust,
            rtol=2e-5,
            atol=2e-8
        )

        expected = expected + (
            config["loss"]["robustness_lambda"] * robust
        )

    else:
        assert result.robustness_loss.item() == 0

    assert result.loss.dtype == torch.float32
    assert torch.isfinite(result.loss)

    torch.testing.assert_close(
        result.loss.double(),
        expected,
        rtol=2e-6,
        atol=5e-7
    )

    active = (
        w.sum().item() > 0
        or config["model"]["anatomy_enabled"]
        or config["model"]["robustness_enabled"]
    )

    assert bool(result.has_active_objective) == active


@pytest.mark.parametrize("experiment", EXPERIMENTS)
def test_gradient_routing(experiment):

    config, criterion = build(experiment)

    z, y, w, kwargs = inputs(config)

    result = criterion(z, y, w, **kwargs)

    result.loss.backward()

    assert z.grad is not None
    assert torch.isfinite(z.grad).all()
    assert torch.count_nonzero(z.grad[w == 0]) == 0

    alpha = criterion.classification.pos_weight

    expected = (
        w * (
            (1 - y) * z.detach().sigmoid()
            - alpha * y * (1 - z.detach().sigmoid())
        )
    ) / w.sum()

    torch.testing.assert_close(
        z.grad, expected,
        rtol=2e-5,
        atol=2e-8
    )

    if config["model"]["anatomy_enabled"]:

        grad = kwargs["anatomy_logits"].grad

        assert grad is not None
        assert torch.isfinite(grad).all()
        assert torch.count_nonzero(grad) > 0

    if config["model"]["robustness_enabled"]:

        q = kwargs["perturbed_logits"]
        p_ref = z.detach().sigmoid()
        p_pert = q.detach().sigmoid()

        expected_robust = (
            2 * (p_pert - p_ref)
            * p_pert * (1 - p_pert)
            / q.numel()
            * config["loss"]["robustness_lambda"]
        )

        torch.testing.assert_close(
            q.grad,
            expected_robust,
            rtol=2e-5,
            atol=2e-8
        )


@pytest.mark.parametrize("experiment", EXPERIMENTS)
def test_all_labels_ignored(experiment):

    config, criterion = build(experiment)

    z, y, w, kwargs = inputs(
        config, scenario="ignored"
    )

    result = criterion(z, y, w, **kwargs)

    assert result.classification_loss.item() == 0
    assert result.classification.denominator.item() == 0

    result.loss.backward()

    assert z.grad is not None
    assert torch.count_nonzero(z.grad) == 0


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA required"
)
@pytest.mark.parametrize("experiment", EXPERIMENTS)
def test_cuda_amp(experiment):

    config, criterion = build(experiment, "cuda")

    z, y, w, kwargs = inputs(
        config,
        device="cuda",
        dtype=torch.float16
    )

    with torch.autocast("cuda", dtype=torch.float16):
        result = criterion(z, y, w, **kwargs)

    assert result.loss.dtype == torch.float32
    assert torch.isfinite(result.loss)

    # Scaled backward to protect small FP16 gradients.
    (result.loss * 1024).backward()

    assert z.grad is not None
    assert torch.isfinite(z.grad).all()
    assert torch.count_nonzero(z.grad) > 0

    if config["model"]["anatomy_enabled"]:

        grad = kwargs["anatomy_logits"].grad

        assert grad is not None
        assert torch.isfinite(grad).all()
        assert torch.count_nonzero(grad) > 0

    if config["model"]["robustness_enabled"]:

        grad = kwargs["perturbed_logits"].grad

        assert grad is not None
        assert torch.isfinite(grad).all()


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA required"
)
@pytest.mark.parametrize("experiment", EXPERIMENTS)
@pytest.mark.parametrize("fault", ["inf", "nan"])
def test_overflow_recovery(experiment, fault):

    config, criterion = build(experiment, "cuda")

    z, y, w, kwargs = inputs(config, "cuda")

    parameter = torch.nn.Parameter(z.detach().clone())

    optimizer = torch.optim.SGD(
        [parameter], lr=0.01
    )

    scaler = torch.amp.GradScaler(
        "cuda", init_scale=1024
    )

    def step(inject=None):

        optimizer.zero_grad(set_to_none=True)

        local_kwargs = {
            key: value.detach()
            for key, value in kwargs.items()
        }

        result = criterion(
            parameter, y, w, **local_kwargs
        )

        before = parameter.detach().clone()

        scaler.scale(result.loss).backward()

        if inject is not None:
            parameter.grad[0, 0] = float(inject)

        scaler.unscale_(optimizer)
        scaler.step(optimizer)
        scaler.update()

        assert torch.isfinite(parameter).all()

        return torch.equal(before, parameter.detach())

    assert not step()
    assert scaler.get_scale() == 1024

    assert step(fault)
    assert scaler.get_scale() == 512

    assert not step()
    assert scaler.get_scale() == 512
