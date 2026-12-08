import pickle

from pathlib import Path
from copy import deepcopy

import numpy as np
import pytest
import torch

from aur_net.utils.config import (
    load_config,
    read_json
)

from aur_net.data.storage import (
    ArrayStorage,
    StorageError
)

from aur_net.data.dataset import (
    AURDataset,
    DatasetError
)

ROOT = Path(r"D:\Datasets\AUR-Net")
PROJECT = ROOT / "project"

torch.set_num_threads(1)


@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture(scope="module")
def specifications():
    report = read_json(
        ROOT / "environment_reports"
        / "dataset_contract_v1.json"
    )

    assert report["passed"]

    return {
        item["name"]: {
            "shape": item["shape"],
            "dtype": item["dtype"]
        }
        for item in report["arrays"]
    }


def test_storage_lazy_loading(config, specifications):
    with ArrayStorage(config, specifications) as storage:

        assert not storage.opened_arrays

        indices = storage.split_indices("train")

        assert len(indices) == 16234

        storage.read("images", int(indices[0]))

        assert "images" in storage.opened_arrays
        assert "masks" not in storage.opened_arrays


def test_storage_readonly(config, specifications):
    with ArrayStorage(config, specifications) as storage:

        info = storage.describe("images")

        assert info["memory_mapped"]
        assert info["read_only"]


def test_storage_large_copy_rejected(
    config, specifications
):
    with ArrayStorage(config, specifications) as storage:

        with pytest.raises(StorageError):
            storage.read_small_array("images")


def test_storage_mutation_isolated(
    config, specifications
):
    with ArrayStorage(config, specifications) as storage:

        index = int(storage.split_indices("train")[0])

        first = storage.read("images", index)
        original = first.copy()

        first[:] = 0

        assert np.array_equal(
            storage.read("images", index),
            original
        )


@pytest.mark.parametrize("split,count", [
    ("train", 16234),
    ("validate", 1766),
    ("test", 2000)
])
def test_split_length(config, specifications, split, count):

    with AURDataset(
        config, specifications, split=split
    ) as dataset:

        assert len(dataset) == count
        assert len(np.unique(dataset.indices)) == count


def test_split_disjoint(config, specifications):

    with ArrayStorage(config, specifications) as storage:

        train = set(storage.split_indices("train"))
        val = set(storage.split_indices("validate"))
        test = set(storage.split_indices("test"))

    assert not train & val
    assert not train & test
    assert not val & test

    assert train | val | test == set(range(20000))


@pytest.mark.parametrize("strategy", [
    "u_zero",
    "u_one",
    "u_ignore",
    "u_soft",
    "aur_weighted_soft"
])
def test_label_strategies(
    config, specifications, strategy
):
    cfg = deepcopy(config)

    cfg["data"]["train_label_strategy"] = strategy

    with AURDataset(
        cfg, specifications, split="train"
    ) as dataset:

        with ArrayStorage(cfg, specifications) as storage:

            for position in [0, 100, 1000]:

                sample = dataset[position]
                index = sample["array_index"]

                assert np.array_equal(
                    sample["targets"].numpy(),
                    storage.read(
                        f"{strategy}_targets", index
                    )
                )

                assert np.array_equal(
                    sample["weights"].numpy(),
                    storage.read(
                        f"{strategy}_weights", index
                    )
                )


EXPERIMENTS = sorted(
    (PROJECT / "configs" / "experiments").glob("e*.json")
)


def test_experiment_count():
    assert len(EXPERIMENTS) == 8


@pytest.mark.parametrize(
    "experiment",
    EXPERIMENTS,
    ids=[p.stem for p in EXPERIMENTS]
)
def test_ablation_dataset(
    specifications, experiment
):
    cfg = load_config(experiment_path=experiment)

    expected_anatomy = (
        cfg["model"]["anatomy_enabled"]
        or cfg["model"]["robustness_enabled"]
    )

    expected_strategy = (
        "aur_weighted_soft"
        if cfg["model"]["uncertainty_enabled"]
        else "u_ignore"
    )

    with AURDataset(
        cfg, specifications, split="train"
    ) as dataset:

        sample = dataset[0]

        assert dataset.include_anatomy == expected_anatomy

        assert dataset.label_strategy == expected_strategy

        assert (
            "anatomy_masks" in sample
        ) == expected_anatomy

        assert (
            "anatomy_union" in sample
        ) == expected_anatomy

        assert sample["image"].shape == (3, 224, 224)

    with AURDataset(
        cfg, specifications, split="validate"
    ) as dataset:

        sample = dataset[0]

        assert not dataset.include_anatomy
        assert "anatomy_masks" not in sample

        assert torch.equal(
            sample["targets"],
            sample["evaluation_targets"]
        )

        assert torch.equal(
            sample["weights"],
            sample["evaluation_mask"].float()
        )


def test_validation_strategy_independent(
    config, specifications
):
    first = deepcopy(config)
    second = deepcopy(config)

    first["data"]["train_label_strategy"] = "u_ignore"

    second["data"]["train_label_strategy"] = (
        "aur_weighted_soft"
    )

    with AURDataset(
        first, specifications, split="validate"
    ) as a:

        with AURDataset(
            second, specifications, split="validate"
        ) as b:

            for position in [0, 50, 100]:

                x = a[position]
                y = b[position]

                for key in x:

                    if isinstance(x[key], torch.Tensor):
                        assert torch.equal(x[key], y[key])
                    else:
                        assert x[key] == y[key]


def test_dataset_deterministic(config, specifications):

    with AURDataset(
        config, specifications
    ) as dataset:

        first = dataset[0]
        second = dataset[0]

        for key in first:

            if isinstance(first[key], torch.Tensor):
                assert torch.equal(first[key], second[key])
            else:
                assert first[key] == second[key]


def test_dataset_pickle(config, specifications):

    with AURDataset(
        config, specifications
    ) as dataset:

        first = dataset[0]

        restored = pickle.loads(
            pickle.dumps(dataset)
        )

        try:

            assert restored._storage is None

            second = restored[0]

            assert torch.equal(
                first["image"], second["image"]
            )

        finally:
            restored.close()


@pytest.mark.parametrize("index", [-1, 16234])
def test_dataset_invalid_index(
    config, specifications, index
):
    with AURDataset(
        config, specifications
    ) as dataset:

        with pytest.raises(IndexError):
            dataset[index]


def test_dataset_closed(config, specifications):

    dataset = AURDataset(config, specifications)
    dataset.close()

    with pytest.raises(RuntimeError):
        dataset[0]


def test_invalid_split(config, specifications):

    with pytest.raises(DatasetError):
        AURDataset(
            config, specifications, split="invalid"
        )
