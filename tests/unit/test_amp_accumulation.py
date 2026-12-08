import copy
import math

import pytest
import torch

from test_gradient_accumulation import (
    EXPERIMENTS,
    EXPERIMENT_IDS,
    WINDOWS,
    ProbeModel,
    RecordingAdamW,
    make_batches,
    make_criterion,
    forward_loss,
    merge_batches,
    parameter_vector
)

from aur_net.losses.amp_window_step import (
    execute_amp_window
)


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA GPU required"
)


@pytest.fixture(scope="module", autouse=True)
def cuda_environment():

    old_threads = torch.get_num_threads()
    old_rng = torch.get_rng_state()
    old_cuda_rng = torch.cuda.get_rng_state_all()

    old_benchmark = torch.backends.cudnn.benchmark
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    old_cudnn_tf32 = torch.backends.cudnn.allow_tf32

    torch.set_num_threads(1)

    torch.cuda.init()
    torch.cuda.set_device(0)

    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    warmup = torch.ones(
        32,
        device="cuda:0"
    )

    warmup = warmup * 2

    torch.cuda.synchronize()

    del warmup

    yield

    torch.cuda.synchronize()

    torch.backends.cudnn.benchmark = old_benchmark
    torch.backends.cuda.matmul.allow_tf32 = old_tf32
    torch.backends.cudnn.allow_tf32 = old_cudnn_tf32

    torch.set_num_threads(old_threads)
    torch.set_rng_state(old_rng)
    torch.cuda.set_rng_state_all(old_cuda_rng)


def move_batch(batch):

    return {
        key: value.to("cuda:0")
        for key, value in batch.items()
    }


def make_model(A):

    torch.manual_seed(42)

    return ProbeModel(A).to(
        device="cuda:0",
        dtype=torch.float32
    ).eval()


def make_scaler():

    return torch.amp.GradScaler(
        "cuda",
        init_scale=1024.0,
        growth_factor=2.0,
        backoff_factor=0.5,
        growth_interval=2000
    )


def assert_clean_gradients(model):

    assert all(
        p.grad is None
        for p in model.parameters()
    )


def assert_fp32_parameters(model):

    for parameter in model.parameters():

        assert parameter.dtype == torch.float32

        assert parameter.is_cuda

        assert torch.isfinite(
            parameter
        ).all().item()


def gradient_vector(optimizer):

    gradients = optimizer.gradients

    assert gradients is not None

    assert all(
        gradient is not None
        for gradient in gradients
    )

    result = torch.cat([
        gradient.detach().double().reshape(-1)
        for gradient in gradients
    ])

    assert torch.isfinite(result).all().item()

    return result


def assert_successful_window(
    result,
    optimizer,
    model,
    sizes,
    expected_scale=1024.0
):

    assert result.optimizer_updated

    assert not result.skipped

    assert not result.overflow_detected

    assert result.backward_count == len(sizes)

    assert result.microbatch_count == len(sizes)

    assert result.sample_count == sum(sizes)

    assert result.unscale_count == 1

    assert result.scaler_step_count == 1

    assert result.scaler_update_count == 1

    assert result.initial_scale == expected_scale

    assert result.final_scale == expected_scale

    assert math.isfinite(result.total_loss)

    assert optimizer.step_count == 1

    assert_clean_gradients(model)

    assert_fp32_parameters(model)


# ==================================================
# 1. AMP NUMERICAL AND OPTIMIZER EQUIVALENCE
# ==================================================

@pytest.mark.parametrize("sizes", WINDOWS)
@pytest.mark.parametrize(
    "A,U,R",
    EXPERIMENTS,
    ids=EXPERIMENT_IDS
)
def test_amp_window_equivalence(sizes, A, U, R):

    batches = make_batches(
        sizes,
        anatomy=A,
        robustness=R,
        uncertainty=U
    )

    reference_model = make_model(A)

    amp_model = copy.deepcopy(
        reference_model
    )

    criterion = make_criterion(
        A, U, R
    ).to("cuda:0")

    reference_optimizer = RecordingAdamW(
        reference_model
    )

    amp_optimizer = RecordingAdamW(
        amp_model
    )

    scaler = make_scaler()

    initial = parameter_vector(amp_model)

    full_batch = move_batch(
        merge_batches(batches)
    )

    with torch.autocast(
        device_type="cuda",
        enabled=False
    ):

        reference = forward_loss(
            reference_model,
            criterion,
            full_batch,
            A, R
        )

    reference.loss.backward()

    reference_optimizer.step()

    callback_indices = []

    def callback(index):

        callback_indices.append(index)

        assert torch.is_autocast_enabled(
            "cuda"
        )

        batch = move_batch(
            batches[index]
        )

        logits, anatomy_logits = amp_model(
            batch["image"]
        )

        assert logits.dtype == torch.float16

        kwargs = {}

        if A:

            # AMP permits FP32 anatomy interpolation.
            assert anatomy_logits.dtype in (
                torch.float16,
                torch.float32
            )

            assert anatomy_logits.is_cuda

            assert anatomy_logits.device == logits.device

            assert anatomy_logits.shape == (
                batch['image'].shape[0],
                3,
                224,
                224
            )

            assert anatomy_logits.requires_grad

            assert torch.isfinite(
                anatomy_logits
            ).all().item()

            kwargs["anatomy_logits"] = (
                anatomy_logits
            )

            kwargs["anatomy_masks"] = (
                batch["anatomy_masks"]
            )

        if R:

            perturbed_logits, _ = amp_model(
                batch["perturbed_image"]
            )

            assert (
                perturbed_logits.dtype
                == torch.float16
            )

            kwargs["perturbed_logits"] = (
                perturbed_logits
            )

        result = criterion(
            logits,
            batch["targets"],
            batch["weights"],
            **kwargs
        )

        assert result.loss.dtype == torch.float32

        assert scaler.get_scale() == 1024.0

        return result

    result = execute_amp_window(
        amp_optimizer,
        scaler,
        [b["weights"] for b in batches],
        callback,
        anatomy_enabled=A,
        robustness_enabled=R
    )

    assert_successful_window(
        result,
        amp_optimizer,
        amp_model,
        sizes
    )

    assert callback_indices == list(
        range(len(sizes))
    )

    loss_error = abs(
        result.total_loss
        - reference.loss.item()
    )

    assert loss_error <= 5e-4

    reference_gradient = gradient_vector(
        reference_optimizer
    )

    amp_gradient = gradient_vector(
        amp_optimizer
    )

    relative_error = (
        torch.linalg.vector_norm(
            amp_gradient - reference_gradient
        )
        /
        torch.linalg.vector_norm(
            reference_gradient
        ).clamp_min(1e-12)
    ).item()

    cosine = torch.nn.functional.cosine_similarity(
        reference_gradient.unsqueeze(0),
        amp_gradient.unsqueeze(0)
    ).item()

    assert relative_error <= 0.02

    assert cosine >= 0.999

    parameter_error = (
        parameter_vector(amp_model)
        - parameter_vector(reference_model)
    ).abs().max().item()

    assert parameter_error <= 2.1e-4

    assert not torch.equal(
        initial,
        parameter_vector(amp_model)
    )

    for parameter in amp_model.parameters():

        state = amp_optimizer.state[parameter]

        assert state["step"].item() == 1

        assert torch.isfinite(
            state["exp_avg"]
        ).all().item()

        assert torch.isfinite(
            state["exp_avg_sq"]
        ).all().item()


# ==================================================
# 2. ZERO SUPERVISION
# ==================================================

@pytest.mark.parametrize(
    "A,U,R",
    EXPERIMENTS,
    ids=EXPERIMENT_IDS
)
def test_amp_zero_supervision(A, U, R):

    sizes = (2, 1)

    batches = make_batches(
        sizes,
        anatomy=A,
        robustness=R,
        zero_weights=True,
        uncertainty=U
    )

    model = make_model(A)

    criterion = make_criterion(
        A, U, R
    ).to("cuda:0")

    optimizer = RecordingAdamW(model)

    scaler = make_scaler()

    initial = parameter_vector(model)

    indices = []

    def callback(index):

        indices.append(index)

        return forward_loss(
            model,
            criterion,
            move_batch(batches[index]),
            A, R
        )

    result = execute_amp_window(
        optimizer,
        scaler,
        [b["weights"] for b in batches],
        callback,
        anatomy_enabled=A,
        robustness_enabled=R
    )

    if A or R:

        assert_successful_window(
            result,
            optimizer,
            model,
            sizes
        )

        assert indices == [0, 1]

    else:

        assert result.skipped

        assert not result.optimizer_updated

        assert not result.overflow_detected

        assert result.reason == (
            "no_active_objective"
        )

        assert result.backward_count == 0

        assert result.unscale_count == 0

        assert result.scaler_step_count == 0

        assert result.scaler_update_count == 0

        assert optimizer.step_count == 0

        assert scaler.get_scale() == 1024.0

        assert indices == []

        assert len(optimizer.state) == 0

        assert torch.equal(
            initial,
            parameter_vector(model)
        )

    assert_clean_gradients(model)


# ==================================================
# 3. OVERFLOW AND RECOVERY
# ==================================================

@pytest.mark.parametrize(
    "fault",
    [float("inf"), float("nan")],
    ids=["inf", "nan"]
)
@pytest.mark.parametrize(
    "fault_index",
    [0, 1],
    ids=["first", "last"]
)
@pytest.mark.parametrize(
    "A,U,R",
    EXPERIMENTS,
    ids=EXPERIMENT_IDS
)
def test_amp_overflow_recovery(
    fault,
    fault_index,
    A, U, R
):

    sizes = (2, 1)

    batches = make_batches(
        sizes,
        anatomy=A,
        robustness=R,
        uncertainty=U
    )

    model = make_model(A)

    criterion = make_criterion(
        A, U, R
    ).to("cuda:0")

    optimizer = RecordingAdamW(model)

    scaler = make_scaler()

    initial = parameter_vector(model)

    current_index = [-1]

    injected = [0]

    def gradient_hook(gradient):

        if current_index[0] == fault_index:

            injected[0] += 1

            return torch.full_like(
                gradient,
                fault
            )

        return gradient

    parameter = next(
        model.parameters()
    )

    handle = parameter.register_hook(
        gradient_hook
    )

    def callback(index):

        current_index[0] = index

        return forward_loss(
            model,
            criterion,
            move_batch(batches[index]),
            A, R
        )

    try:

        result = execute_amp_window(
            optimizer,
            scaler,
            [b["weights"] for b in batches],
            callback,
            anatomy_enabled=A,
            robustness_enabled=R
        )

    finally:

        handle.remove()

    assert injected[0] >= 1

    assert result.overflow_detected

    assert result.skipped

    assert not result.optimizer_updated

    assert result.reason == "gradient_overflow"

    assert result.backward_count == 2

    assert result.unscale_count == 1

    assert result.scaler_step_count == 1

    assert result.scaler_update_count == 1

    assert result.initial_scale == 1024.0

    assert result.final_scale == 512.0

    assert scaler.get_scale() == 512.0

    assert optimizer.step_count == 0

    assert len(optimizer.state) == 0

    assert torch.equal(
        initial,
        parameter_vector(model)
    )

    assert_clean_gradients(model)

    assert_fp32_parameters(model)

    recovery = execute_amp_window(
        optimizer,
        scaler,
        [b["weights"] for b in batches],
        callback,
        anatomy_enabled=A,
        robustness_enabled=R
    )

    assert_successful_window(
        recovery,
        optimizer,
        model,
        sizes,
        expected_scale=512.0
    )

    assert not torch.equal(
        initial,
        parameter_vector(model)
    )

    for state in optimizer.state.values():

        assert state["step"].item() == 1


# ==================================================
# 4. FORWARD EXCEPTION SAFETY
# ==================================================

@pytest.mark.parametrize(
    "A,U,R",
    EXPERIMENTS,
    ids=EXPERIMENT_IDS
)
def test_amp_callback_exception(A, U, R):

    batches = make_batches(
        (2, 1),
        anatomy=A,
        robustness=R,
        uncertainty=U
    )

    model = make_model(A)

    criterion = make_criterion(
        A, U, R
    ).to("cuda:0")

    optimizer = RecordingAdamW(model)

    scaler = make_scaler()

    initial = parameter_vector(model)

    indices = []

    def callback(index):

        indices.append(index)

        if index == 1:

            raise RuntimeError(
                "Injected forward failure"
            )

        return forward_loss(
            model,
            criterion,
            move_batch(batches[index]),
            A, R
        )

    with pytest.raises(
        RuntimeError,
        match="Injected forward failure"
    ):

        execute_amp_window(
            optimizer,
            scaler,
            [b["weights"] for b in batches],
            callback,
            anatomy_enabled=A,
            robustness_enabled=R
        )

    assert indices == [0, 1]

    assert optimizer.step_count == 0

    assert len(optimizer.state) == 0

    assert scaler.get_scale() == 1024.0

    assert torch.equal(
        initial,
        parameter_vector(model)
    )

    assert_clean_gradients(model)

    assert_fp32_parameters(model)

