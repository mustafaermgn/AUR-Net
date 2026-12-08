from pathlib import Path

import numpy as np
import pytest
import torch

from aur_net.utils.config import (
    load_config,
    read_json
)

from aur_net.data.dataloader import (
    create_training_loaders,
    close_dataloader
)

from aur_net.utils.reproducibility import (
    seed_everything,
    capture_loader_state,
    restore_loader_state
)

ROOT = Path(r"D:\Datasets\AUR-Net")
PROJECT = ROOT / "project"
REPORTS = ROOT / "environment_reports"

EXPERIMENTS = sorted(
    (PROJECT / "configs/experiments").glob("e*.json")
)

EXPECTED_KEYS = {
    "image",
    "targets",
    "weights",
    "evaluation_targets",
    "evaluation_mask",
    "array_index"
}


@pytest.fixture(scope="session")
def specifications():

    contract = read_json(
        REPORTS / "dataset_contract_v1.json"
    )

    assert contract["passed"]

    return {
        item["name"]: {
            "shape": item["shape"],
            "dtype": item["dtype"]
        }
        for item in contract["arrays"]
    }


@pytest.fixture(params=EXPERIMENTS, ids=lambda p: p.stem)
def experiment(request):

    return load_config(
        experiment_path=request.param
    )


@pytest.fixture
def loaders(experiment, specifications):

    torch.set_num_threads(1)

    seed_everything(
        experiment["training"]["seed"]
    )

    result = create_training_loaders(
        experiment,
        specifications
    )

    try:
        yield result

    finally:
        for loader in result.values():
            close_dataloader(loader)


def test_experiment_registry():

    assert len(EXPERIMENTS) == 8


def test_training_loader_keys(loaders):

    assert set(loaders) == {
        "train", "validate"
    }


def test_dataset_lengths(loaders):

    assert len(loaders["train"].dataset) == 16234

    assert len(loaders["validate"].dataset) == 1766


def test_batch_counts(loaders):

    assert len(loaders["train"]) == 2030

    assert len(loaders["validate"]) == 221


def test_loader_configuration(loaders):

    for loader in loaders.values():

        assert loader.batch_size == 8

        assert loader.num_workers == 0

        assert loader.pin_memory is False

        assert loader.drop_last is False


def test_training_batch_keys(loaders):

    batch = next(iter(loaders["train"]))

    assert EXPECTED_KEYS.issubset(batch)


def test_training_tensor_shapes(loaders):

    batch = next(iter(loaders["train"]))

    assert batch["image"].shape == (
        8, 3, 224, 224
    )

    assert batch["targets"].shape == (8, 6)

    assert batch["weights"].shape == (8, 6)

    assert batch["evaluation_targets"].shape == (
        8, 6
    )

    assert batch["evaluation_mask"].shape == (
        8, 6
    )


def test_training_tensor_dtypes(loaders):

    batch = next(iter(loaders["train"]))

    assert batch["image"].dtype == torch.float32

    assert batch["targets"].dtype == torch.float32

    assert batch["weights"].dtype == torch.float32

    assert batch["evaluation_mask"].dtype == torch.bool

    assert batch["array_index"].dtype == torch.int64


def test_finite_training_tensors(loaders):

    batch = next(iter(loaders["train"]))

    for key in ("image", "targets", "weights"):

        assert torch.isfinite(batch[key]).all()


def test_label_ranges(loaders):

    batch = next(iter(loaders["train"]))

    for key in ("targets", "weights"):

        assert (batch[key] >= 0).all()

        assert (batch[key] <= 1).all()


def test_anatomy_policy(loaders, experiment):

    batch = next(iter(loaders["train"]))

    expected = (
        experiment["model"]["anatomy_enabled"]
        or experiment["model"]["robustness_enabled"]
    )

    assert ("anatomy_masks" in batch) == expected

    assert ("anatomy_union" in batch) == expected


def test_anatomy_union(loaders, experiment):

    batch = next(iter(loaders["train"]))

    expected = (
        experiment["model"]["anatomy_enabled"]
        or experiment["model"]["robustness_enabled"]
    )

    if not expected:

        assert "anatomy_union" not in batch
        return

    masks = batch["anatomy_masks"]

    union = batch["anatomy_union"]

    assert masks.shape == (8, 3, 224, 224)

    assert union.shape == (8, 1, 224, 224)

    assert ((masks == 0) | (masks == 1)).all()

    assert torch.equal(
        union,
        masks.amax(dim=1, keepdim=True)
    )


def test_validation_has_no_anatomy(loaders):

    batch = next(iter(loaders["validate"]))

    assert "anatomy_masks" not in batch

    assert "anatomy_union" not in batch


def test_validation_label_policy(loaders):

    batch = next(iter(loaders["validate"]))

    assert torch.equal(
        batch["targets"],
        batch["evaluation_targets"]
    )

    assert torch.equal(
        batch["weights"],
        batch["evaluation_mask"].float()
    )


def test_validation_order(loaders):

    loader = loaders["validate"]

    first = next(iter(loader))

    second = next(iter(loader))

    expected = loader.dataset.indices[:8]

    assert np.array_equal(
        first["array_index"].numpy(),
        expected
    )

    assert torch.equal(
        first["array_index"],
        second["array_index"]
    )


def test_training_state_replay(loaders):

    loader = loaders["train"]

    state = capture_loader_state(loader)

    first = next(iter(loader))

    restore_loader_state(loader, state)

    second = next(iter(loader))

    assert first.keys() == second.keys()

    for key in first:

        assert torch.equal(
            first[key],
            second[key]
        )


def test_split_index_disjointness(loaders):

    train = set(
        loaders["train"].dataset.indices.tolist()
    )

    validate = set(
        loaders["validate"].dataset.indices.tolist()
    )

    assert not train.intersection(validate)


def test_training_batch_cpu_only(loaders):

    batch = next(iter(loaders["train"]))

    for tensor in batch.values():

        assert tensor.device.type == "cpu"


def test_gpu_transfer(loaders):

    assert torch.cuda.is_available()

    batch = next(iter(loaders["train"]))

    keys = [
        "image",
        "targets",
        "weights"
    ]

    if "anatomy_masks" in batch:

        keys.extend([
            "anatomy_masks",
            "anatomy_union"
        ])

    transferred = {
        key: batch[key].to(
            "cuda:0",
            non_blocking=True
        )
        for key in keys
    }

    torch.cuda.synchronize()

    for key in keys:

        assert transferred[key].device.type == "cuda"

        assert torch.equal(
            transferred[key].cpu(),
            batch[key]
        )

    del transferred


def test_dataset_close(
    experiment,
    specifications
):

    result = create_training_loaders(
        experiment,
        specifications
    )

    dataset = result["train"].dataset

    try:

        _ = dataset[0]

    finally:

        for loader in result.values():

            close_dataloader(loader)

    with pytest.raises(RuntimeError):

        _ = dataset[0]
