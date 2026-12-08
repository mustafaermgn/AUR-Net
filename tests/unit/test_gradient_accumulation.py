import copy
import itertools

import pytest
import torch

from torch import nn
from torch.nn import functional as F

from aur_net.losses.accumulation import (
    build_accumulation_window,
    iter_accumulation_windows
)

from aur_net.losses.classification import (
    WeightedClassificationLoss
)

from aur_net.losses.anatomy import (
    AnatomyAwareLoss
)

from aur_net.losses.robustness import (
    RobustnessConsistencyLoss
)

from aur_net.losses.combined import (
    CombinedAURLoss
)

from aur_net.losses.accumulated_classification import (
    classification_window_contribution
)

from aur_net.losses.accumulated_anatomy import (
    anatomy_window_contribution
)

from aur_net.losses.accumulated_robustness import (
    robustness_window_contribution
)

from aur_net.losses.accumulated_combined import (
    build_combined_denominators,
    combined_window_contribution
)

from aur_net.losses.window_step import (
    execute_fp32_window
)


EXPERIMENTS = list(
    itertools.product(
        (False, True),
        repeat=3
    )
)

EXPERIMENT_IDS = [
    f"A{int(a)}-U{int(u)}-R{int(r)}"
    for a, u, r in EXPERIMENTS
]

WINDOWS = [
    (8, 8),
    (8, 2),
    (8,),
    (1,),
    (8, 5)
]

CLASS_WEIGHTS = torch.tensor(
    [1.0, 1.117228, 1.848788,
     1.801515, 2.481693, 1.083972],
    dtype=torch.float32
)


@pytest.fixture(scope="module", autouse=True)
def cpu_environment():

    old_threads = torch.get_num_threads()
    old_rng = torch.get_rng_state()

    torch.set_num_threads(1)

    yield

    torch.set_num_threads(old_threads)
    torch.set_rng_state(old_rng)


def generator():

    return torch.Generator(
        device="cpu"
    ).manual_seed(42)


def make_batches(
    sizes,
    anatomy=False,
    robustness=False,
    zero_weights=False,
    uncertainty=False
):

    rng = generator()
    batches = []

    for index, size in enumerate(sizes):

        image = torch.rand(
            size, 3, 224, 224,
            generator=rng
        )

        targets = torch.randint(
            0, 2,
            (size, 6),
            generator=rng
        ).float()

        choices = torch.tensor(
            [0.0, 0.3, 0.7, 1.0]
        )

        weights = choices[
            torch.randint(
                0, 4,
                (size, 6),
                generator=rng
            )
        ]

        if uncertainty:

            targets[:, 0] = 0.5
            weights[:, 0] = 0.3

        if zero_weights:

            weights.zero_()

        else:

            weights[0, 1] = 1.0

        batch = {
            "image": image,
            "targets": targets,
            "weights": weights
        }

        if anatomy or robustness:

            masks = torch.zeros(
                size, 3, 224, 224
            )

            masks[:, 0, 30:180, 20:95] = 1
            masks[:, 1, 30:180, 125:200] = 1
            masks[:, 2, 95:185, 80:145] = 1

            batch["anatomy_masks"] = masks

            batch["anatomy_union"] = (
                masks.amax(
                    dim=1,
                    keepdim=True
                )
            )

        if robustness:

            noise = torch.randn(
                image.shape,
                generator=rng
            ) * 0.01

            batch["perturbed_image"] = (
                image + noise
            ).clamp(0, 1)

        batches.append(batch)

    return batches


def merge_batches(batches):

    return {
        key: torch.cat(
            [batch[key] for batch in batches],
            dim=0
        )
        for key in batches[0]
    }


def make_criterion(A, U, R):

    return CombinedAURLoss(
        CLASS_WEIGHTS,
        anatomy_enabled=A,
        uncertainty_enabled=U,
        robustness_enabled=R,
        anatomy_lambda=0.1 if A else 0.0,
        robustness_lambda=0.1 if R else 0.0
    )


class ProbeModel(nn.Module):

    def __init__(self, anatomy):

        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1),
            nn.Tanh(),
            nn.Conv2d(8, 8, 3, padding=1),
            nn.Tanh()
        )

        self.classifier = nn.Linear(8, 6)

        self.anatomy_head = (
            nn.Conv2d(8, 3, 1)
            if anatomy else None
        )

    def forward(self, image):

        image = F.avg_pool2d(
            image,
            kernel_size=14
        )

        features = self.encoder(image)

        logits = self.classifier(
            features.mean(dim=(2, 3))
        )

        anatomy_logits = None

        if self.anatomy_head is not None:

            anatomy_logits = F.interpolate(
                self.anatomy_head(features),
                size=(224, 224),
                mode="bilinear",
                align_corners=False
            )

        return logits, anatomy_logits


def forward_loss(model, criterion, batch, A, R):

    logits, anatomy_logits = model(
        batch["image"]
    )

    kwargs = {}

    if A:

        kwargs["anatomy_logits"] = anatomy_logits

        kwargs["anatomy_masks"] = (
            batch["anatomy_masks"]
        )

    if R:

        perturbed_logits, _ = model(
            batch["perturbed_image"]
        )

        kwargs["perturbed_logits"] = (
            perturbed_logits
        )

    return criterion(
        logits,
        batch["targets"],
        batch["weights"],
        **kwargs
    )


def assert_close(actual, expected):

    torch.testing.assert_close(
        actual,
        expected,
        atol=2e-6,
        rtol=2e-5
    )


def parameter_vector(model):

    return torch.cat([
        p.detach().reshape(-1).clone()
        for p in model.parameters()
    ])


class RecordingAdamW(torch.optim.AdamW):

    def __init__(self, model):

        self.model = model
        self.step_count = 0
        self.gradients = None

        super().__init__(
            model.parameters(),
            lr=1e-4,
            weight_decay=1e-4,
            foreach=False,
            fused=False
        )

    def step(self, closure=None):

        self.gradients = [
            None if p.grad is None
            else p.grad.detach().clone()
            for p in self.model.parameters()
        ]

        result = super().step(
            closure=closure
        )

        self.step_count += 1

        return result


# ==================================================
# 1. WINDOW CONSTRUCTION
# ==================================================

@pytest.mark.parametrize("sizes", WINDOWS)
@pytest.mark.parametrize(
    "A,U,R",
    EXPERIMENTS,
    ids=EXPERIMENT_IDS
)
def test_window_denominators(sizes, A, U, R):

    batches = make_batches(
        sizes, A, R,
        uncertainty=U
    )

    window = build_accumulation_window(
        batches,
        accumulation_steps=2,
        physical_batch_size=8,
        anatomy_enabled=A,
        robustness_enabled=R
    )

    count = sum(sizes)

    expected = sum(
        float(batch["weights"].double().sum())
        for batch in batches
    )

    assert window.sample_count == count

    assert window.microbatch_count == len(sizes)

    assert window.is_partial == (count < 16)

    assert window.has_active_objective

    assert window.denominators.classification == (
        pytest.approx(expected, abs=1e-8)
    )

    assert window.denominators.anatomy_bce == (
        count * 3 * 224 * 224 if A else 0
    )

    assert window.denominators.anatomy_dice == (
        count * 3 if A else 0
    )

    assert window.denominators.robustness == (
        count * 6 if R else 0
    )


def test_window_iterator_preserves_tail():

    batches = make_batches((8, 8, 2))

    windows = list(
        iter_accumulation_windows(
            batches,
            accumulation_steps=2,
            physical_batch_size=8,
            anatomy_enabled=False,
            robustness_enabled=False
        )
    )

    assert len(windows) == 2

    assert windows[0].sample_count == 16

    assert windows[1].sample_count == 2

    assert not windows[0].is_partial

    assert windows[1].is_partial


def test_empty_window_rejected():

    with pytest.raises(ValueError):

        build_accumulation_window(
            [],
            accumulation_steps=2,
            physical_batch_size=8,
            anatomy_enabled=False,
            robustness_enabled=False
        )


def test_oversized_microbatch_rejected():

    batches = make_batches((9,))

    with pytest.raises(ValueError):

        build_accumulation_window(
            batches,
            accumulation_steps=2,
            physical_batch_size=8,
            anatomy_enabled=False,
            robustness_enabled=False
        )


# ==================================================
# 2. CLASSIFICATION ACCUMULATION
# ==================================================

@pytest.mark.parametrize("sizes", WINDOWS)
@pytest.mark.parametrize("zero_weights", [False, True])
def test_classification_accumulation(
    sizes,
    zero_weights
):

    rng = generator()

    batches = make_batches(
        sizes,
        zero_weights=zero_weights,
        uncertainty=True
    )

    targets = torch.cat([
        b["targets"] for b in batches
    ])

    weights = torch.cat([
        b["weights"] for b in batches
    ])

    initial = torch.randn(
        sum(sizes), 6,
        generator=rng
    )

    full_logits = (
        initial.clone().requires_grad_(True)
    )

    micro_logits = (
        initial.clone().requires_grad_(True)
    )

    criterion = WeightedClassificationLoss(
        CLASS_WEIGHTS
    )

    full = criterion(
        full_logits,
        targets,
        weights
    )

    full.loss.backward()

    denominator = float(
        weights.double().sum()
    )

    total = torch.zeros(())
    offset = 0

    for size in sizes:

        end = offset + size

        result = criterion(
            micro_logits[offset:end],
            targets[offset:end],
            weights[offset:end]
        )

        contribution = (
            classification_window_contribution(
                result,
                denominator
            )
        )

        contribution.backward()

        total += contribution.detach()

        offset = end

    assert_close(total, full.loss.detach())

    assert_close(
        micro_logits.grad,
        full_logits.grad
    )

    if zero_weights:

        assert total.item() == 0.0

        assert torch.count_nonzero(
            micro_logits.grad
        ).item() == 0


# ==================================================
# 3. ANATOMY ACCUMULATION
# ==================================================

@pytest.mark.parametrize(
    "sizes",
    [(2, 2), (2, 1), (1,)]
)
def test_anatomy_accumulation(sizes):

    count = sum(sizes)

    rng = generator()

    batches = make_batches(
        sizes,
        anatomy=True
    )

    masks = torch.cat([
        batch["anatomy_masks"]
        for batch in batches
    ])

    initial = torch.randn(
        count, 3, 224, 224,
        generator=rng
    )

    full_logits = (
        initial.clone().requires_grad_(True)
    )

    micro_logits = (
        initial.clone().requires_grad_(True)
    )

    criterion = AnatomyAwareLoss()

    full = criterion(
        full_logits,
        masks
    )

    full.loss.backward()

    total = torch.zeros(())
    offset = 0

    for size in sizes:

        end = offset + size

        result = criterion(
            micro_logits[offset:end],
            masks[offset:end]
        )

        contribution = (
            anatomy_window_contribution(
                result,
                count * 3 * 224 * 224,
                count * 3
            )
        )

        contribution.backward()

        total += contribution.detach()

        offset = end

    assert_close(total, full.loss.detach())

    assert_close(
        micro_logits.grad,
        full_logits.grad
    )


# ==================================================
# 4. ROBUSTNESS ACCUMULATION
# ==================================================

@pytest.mark.parametrize("sizes", WINDOWS)
def test_robustness_accumulation(sizes):

    rng = generator()
    count = sum(sizes)

    reference = torch.randn(
        count, 6,
        generator=rng
    ).requires_grad_(True)

    initial = torch.randn(
        count, 6,
        generator=rng
    )

    full_logits = (
        initial.clone().requires_grad_(True)
    )

    micro_logits = (
        initial.clone().requires_grad_(True)
    )

    criterion = RobustnessConsistencyLoss()

    full = criterion(
        reference,
        full_logits
    )

    full.loss.backward()

    total = torch.zeros(())
    offset = 0

    for size in sizes:

        end = offset + size

        result = criterion(
            reference[offset:end],
            micro_logits[offset:end]
        )

        contribution = (
            robustness_window_contribution(
                result,
                count * 6
            )
        )

        contribution.backward()

        total += contribution.detach()

        offset = end

    assert_close(total, full.loss.detach())

    assert_close(
        micro_logits.grad,
        full_logits.grad
    )

    # Reference branch must be detached.

    assert reference.grad is None


# ==================================================
# 5. COMBINED LOSS AND PARAMETER GRADIENTS
# ==================================================

@pytest.mark.parametrize("sizes", WINDOWS)
@pytest.mark.parametrize(
    "A,U,R",
    EXPERIMENTS,
    ids=EXPERIMENT_IDS
)
def test_combined_gradient_equivalence(
    sizes, A, U, R
):

    batches = make_batches(
        sizes, A, R,
        uncertainty=U
    )

    torch.manual_seed(42)

    full_model = ProbeModel(A)
    micro_model = copy.deepcopy(full_model)

    criterion = make_criterion(A, U, R)

    full_batch = merge_batches(batches)

    full_result = forward_loss(
        full_model,
        criterion,
        full_batch,
        A, R
    )

    full_result.loss.backward()

    denominators = build_combined_denominators(
        [batch["weights"] for batch in batches],
        anatomy_enabled=A,
        robustness_enabled=R
    )

    total = torch.zeros(())

    for batch in batches:

        result = forward_loss(
            micro_model,
            criterion,
            batch,
            A, R
        )

        contribution = (
            combined_window_contribution(
                result,
                denominators
            )
        )

        contribution.loss.backward()

        total += contribution.loss.detach()

    assert_close(
        total,
        full_result.loss.detach()
    )

    for full, micro in zip(
        full_model.parameters(),
        micro_model.parameters()
    ):

        assert full.grad is not None
        assert micro.grad is not None

        assert_close(
            micro.grad,
            full.grad
        )


# ==================================================
# 6. FP32 OPTIMIZER WINDOW
# ==================================================

@pytest.mark.parametrize(
    "sizes",
    [(8, 8), (8, 2), (1,)]
)
@pytest.mark.parametrize(
    "A,U,R",
    EXPERIMENTS,
    ids=EXPERIMENT_IDS
)
def test_fp32_optimizer_window(
    sizes, A, U, R
):

    batches = make_batches(
        sizes, A, R,
        uncertainty=U
    )

    torch.manual_seed(42)

    reference_model = ProbeModel(A)

    accumulated_model = copy.deepcopy(
        reference_model
    )

    criterion = make_criterion(A, U, R)

    reference_optimizer = RecordingAdamW(
        reference_model
    )

    accumulated_optimizer = RecordingAdamW(
        accumulated_model
    )

    initial = parameter_vector(
        accumulated_model
    )

    full_result = forward_loss(
        reference_model,
        criterion,
        merge_batches(batches),
        A, R
    )

    full_result.loss.backward()

    reference_optimizer.step()

    callback_indices = []

    def callback(index):

        callback_indices.append(index)

        return forward_loss(
            accumulated_model,
            criterion,
            batches[index],
            A, R
        )

    result = execute_fp32_window(
        accumulated_optimizer,
        [b["weights"] for b in batches],
        callback,
        anatomy_enabled=A,
        robustness_enabled=R
    )

    assert result.optimizer_updated
    assert not result.skipped

    assert result.backward_count == len(sizes)

    assert result.sample_count == sum(sizes)

    assert accumulated_optimizer.step_count == 1

    assert callback_indices == list(
        range(len(sizes))
    )

    assert result.total_loss == pytest.approx(
        full_result.loss.item(),
        abs=2e-6,
        rel=2e-5
    )

    for ref, acc in zip(
        reference_optimizer.gradients,
        accumulated_optimizer.gradients
    ):

        assert ref is not None
        assert acc is not None

        assert_close(acc, ref)

    for ref, acc in zip(
        reference_model.parameters(),
        accumulated_model.parameters()
    ):

        assert acc.grad is None

        torch.testing.assert_close(
            acc,
            ref,
            atol=2e-6,
            rtol=2e-5
        )

        ref_state = reference_optimizer.state[ref]

        acc_state = accumulated_optimizer.state[acc]

        assert acc_state["step"].item() == 1

        assert_close(
            acc_state["exp_avg"],
            ref_state["exp_avg"]
        )

        assert_close(
            acc_state["exp_avg_sq"],
            ref_state["exp_avg_sq"]
        )

    assert not torch.equal(
        initial,
        parameter_vector(accumulated_model)
    )


# ==================================================
# 7. ZERO SUPERVISION
# ==================================================

@pytest.mark.parametrize(
    "A,U,R",
    EXPERIMENTS,
    ids=EXPERIMENT_IDS
)
def test_zero_supervision_window(A, U, R):

    batches = make_batches(
        (2, 1),
        A, R,
        zero_weights=True
    )

    torch.manual_seed(42)

    model = ProbeModel(A)

    criterion = make_criterion(A, U, R)

    optimizer = RecordingAdamW(model)

    initial = parameter_vector(model)

    callback_indices = []

    def callback(index):

        callback_indices.append(index)

        return forward_loss(
            model,
            criterion,
            batches[index],
            A, R
        )

    result = execute_fp32_window(
        optimizer,
        [b["weights"] for b in batches],
        callback,
        anatomy_enabled=A,
        robustness_enabled=R
    )

    if A or R:

        assert result.optimizer_updated

        assert optimizer.step_count == 1

        assert callback_indices == [0, 1]

    else:

        assert result.skipped

        assert not result.optimizer_updated

        assert result.reason == "no_active_objective"

        assert optimizer.step_count == 0

        assert callback_indices == []

        assert len(optimizer.state) == 0

        assert torch.equal(
            initial,
            parameter_vector(model)
        )

    assert all(
        p.grad is None
        for p in model.parameters()
    )


# ==================================================
# 8. EXCEPTION SAFETY
# ==================================================

def test_callback_failure_cleans_gradients():

    batches = make_batches((2, 1))

    torch.manual_seed(42)

    model = ProbeModel(False)

    criterion = make_criterion(
        False, False, False
    )

    optimizer = RecordingAdamW(model)

    initial = parameter_vector(model)

    def callback(index):

        if index == 1:

            raise RuntimeError(
                "Injected callback failure"
            )

        return forward_loss(
            model,
            criterion,
            batches[index],
            False,
            False
        )

    with pytest.raises(
        RuntimeError,
        match="Injected callback failure"
    ):

        execute_fp32_window(
            optimizer,
            [b["weights"] for b in batches],
            callback,
            anatomy_enabled=False,
            robustness_enabled=False
        )

    assert optimizer.step_count == 0

    assert len(optimizer.state) == 0

    assert torch.equal(
        initial,
        parameter_vector(model)
    )

    assert all(
        p.grad is None
        for p in model.parameters()
    )


def test_invalid_classification_denominator():

    criterion = WeightedClassificationLoss(
        CLASS_WEIGHTS
    )

    logits = torch.zeros(
        2, 6,
        requires_grad=True
    )

    targets = torch.ones(2, 6)

    weights = torch.ones(2, 6)

    result = criterion(
        logits,
        targets,
        weights
    )

    with pytest.raises(ValueError):

        classification_window_contribution(
            result,
            1.0
        )


def test_invalid_robustness_denominator():

    criterion = RobustnessConsistencyLoss()

    reference = torch.zeros(2, 6)

    perturbed = torch.ones(
        2, 6,
        requires_grad=True
    )

    result = criterion(
        reference,
        perturbed
    )

    with pytest.raises(ValueError):

        robustness_window_contribution(
            result,
            6
        )


def test_invalid_anatomy_denominator():

    criterion = AnatomyAwareLoss()

    logits = torch.zeros(
        2, 3, 224, 224,
        requires_grad=True
    )

    masks = torch.ones_like(
        logits
    ).detach()

    result = criterion(
        logits,
        masks
    )

    with pytest.raises(ValueError):

        anatomy_window_contribution(
            result,
            3 * 224 * 224,
            3
        )
