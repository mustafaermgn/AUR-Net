import json
import hashlib

from copy import deepcopy
from pathlib import Path

import pytest
import torch

from aur_net.utils.config import (
    load_config,
    validate_config,
    ConfigError
)

from aur_net.data.dataloader import (
    LoaderError,
    create_dataloader,
    close_dataloader
)

from aur_net.data.augmented_dataloader import (
    create_augmented_dataloader,
    set_loader_epoch
)


PROJECT = Path(__file__).resolve().parents[2]

ROOT = PROJECT.parent

EXPERIMENTS = sorted(
    (PROJECT / "configs/experiments").glob("*.json")
)

POLICY = (
    PROJECT / "configs/augmentation_policy_v2.json"
)


@pytest.fixture(scope="module")
def specifications():

    contract = json.loads(
        (
            ROOT
            / "environment_reports"
            / "dataset_contract_v1.json"
        ).read_text(encoding="utf-8-sig")
    )

    return {
        item["name"]: {
            "shape": item["shape"],
            "dtype": item["dtype"]
        }
        for item in contract["arrays"]
    }


@pytest.fixture
def baseline():

    return load_config(
        experiment_path=(
            PROJECT
            / "configs/experiments/e00_baseline.json"
        )
    )


@pytest.fixture
def aur():

    return load_config(
        experiment_path=(
            PROJECT
            / "configs/experiments/e07_aur_net.json"
        )
    )


def first_batch(loader):

    return next(iter(loader))


def test_policy_hash(
    baseline,
    specifications
):

    loader = create_augmented_dataloader(
        baseline,
        specifications
    )

    try:

        expected = hashlib.sha256(
            POLICY.read_bytes()
        ).hexdigest()

        assert (
            loader.augmentation_policy_sha256
            == expected
        )

        assert (
            baseline["augmentation"]["policy_sha256"]
            == expected
        )

    finally:
        close_dataloader(loader)


def test_modified_policy_rejected(
    baseline,
    specifications,
    tmp_path
):

    modified = tmp_path / "modified_policy.json"

    modified.write_bytes(
        POLICY.read_bytes() + b"\n"
    )

    with pytest.raises(
        LoaderError,
        match="hash mismatch"
    ):

        create_augmented_dataloader(
            baseline,
            specifications,
            policy_path=modified
        )


def test_test_split_blocked(
    baseline,
    specifications
):

    with pytest.raises(LoaderError):

        create_augmented_dataloader(
            baseline,
            specifications,
            split="test"
        )


def test_disabled_augmentation(
    baseline,
    specifications
):

    config = deepcopy(baseline)

    config["augmentation"]["enabled"] = False

    augmented = create_augmented_dataloader(
        config,
        specifications
    )

    original = create_dataloader(
        config,
        specifications,
        split="train"
    )

    try:

        a = first_batch(augmented)
        b = first_batch(original)

        assert not (
            augmented.dataset.augmentation_enabled
        )

        for key in (
            "array_index",
            "image",
            "targets",
            "weights"
        ):

            assert torch.equal(
                a[key], b[key]
            )

        assert "perturbed_image" not in a

    finally:

        close_dataloader(augmented)
        close_dataloader(original)


def test_robustness_requires_augmentation(aur):

    config = deepcopy(aur)

    config["augmentation"]["enabled"] = False

    with pytest.raises(ConfigError):
        validate_config(config)


@pytest.mark.parametrize(
    "experiment",
    EXPERIMENTS,
    ids=[p.stem for p in EXPERIMENTS]
)
def test_experiment_batch(
    experiment,
    specifications
):

    config = load_config(
        experiment_path=experiment
    )

    loader = create_augmented_dataloader(
        config,
        specifications
    )

    try:

        set_loader_epoch(loader, 3)

        batch = first_batch(loader)

        assert batch["image"].shape == (
            8, 3, 224, 224
        )

        assert batch["targets"].shape == (
            8, 6
        )

        assert batch["weights"].shape == (
            8, 6
        )

        assert torch.isfinite(
            batch["image"]
        ).all()

        robustness = config[
            "model"
        ]["robustness_enabled"]

        anatomy = config[
            "model"
        ]["anatomy_enabled"]

        assert (
            "perturbed_image" in batch
        ) == robustness

        assert (
            "anatomy_masks" in batch
        ) == (anatomy or robustness)

        if robustness:

            assert (
                batch["perturbed_image"].shape
                == batch["image"].shape
            )

            assert torch.isfinite(
                batch["perturbed_image"]
            ).all()

    finally:
        close_dataloader(loader)


def test_common_ablation_equivalence(
    specifications
):

    reference = None

    for path in EXPERIMENTS:

        config = load_config(
            experiment_path=path
        )

        loader = create_augmented_dataloader(
            config,
            specifications
        )

        try:

            set_loader_epoch(loader, 3)

            batch = first_batch(loader)

            if reference is None:

                reference = {
                    key: batch[key].clone()
                    for key in (
                        "array_index",
                        "image"
                    )
                }

            else:

                for key in reference:

                    assert torch.equal(
                        reference[key],
                        batch[key]
                    )

        finally:
            close_dataloader(loader)


def test_validation_unchanged(
    aur,
    specifications
):

    augmented = create_augmented_dataloader(
        aur,
        specifications,
        split="validate"
    )

    original = create_dataloader(
        aur,
        specifications,
        split="validate"
    )

    try:

        a = first_batch(augmented)
        b = first_batch(original)

        assert a.keys() == b.keys()

        for key in a:

            assert torch.equal(
                a[key], b[key]
            )

        assert "perturbed_image" not in a

    finally:

        close_dataloader(augmented)
        close_dataloader(original)


def test_epoch_reproducibility(
    aur,
    specifications
):

    loader = create_augmented_dataloader(
        aur,
        specifications
    )

    try:

        dataset = loader.dataset

        set_loader_epoch(loader, 3)

        first = dataset[0]

        set_loader_epoch(loader, 4)

        changed = dataset[0]

        set_loader_epoch(loader, 3)

        replay = dataset[0]

        for key in (
            "image",
            "perturbed_image",
            "targets",
            "weights",
            "anatomy_masks"
        ):

            assert torch.equal(
                first[key],
                replay[key]
            )

        for key in (
            "targets",
            "weights",
            "anatomy_masks"
        ):

            assert torch.equal(
                first[key],
                changed[key]
            )

        assert first["array_index"] == (
            changed["array_index"]
        )

    finally:
        close_dataloader(loader)


def test_epoch_variation(
    aur,
    specifications
):

    loader = create_augmented_dataloader(
        aur,
        specifications
    )

    try:

        dataset = loader.dataset

        changed = 0

        for index in range(16):

            set_loader_epoch(loader, 3)
            a = dataset[index]

            set_loader_epoch(loader, 4)
            b = dataset[index]

            if not torch.equal(
                a["image"], b["image"]
            ):

                changed += 1

        assert changed > 0

    finally:
        close_dataloader(loader)
