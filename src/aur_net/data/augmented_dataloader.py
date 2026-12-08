"""Augmentation-aware DataLoader factory."""

import hashlib
import json
import numbers

from pathlib import Path

import numpy as np
import torch

from torch.utils.data import DataLoader

from aur_net.utils.config import (
    validate_config,
    read_json
)

from aur_net.data.dataloader import (
    LoaderError,
    seed_worker,
    create_dataloader,
    close_dataloader
)

from aur_net.data.augmented_dataset import (
    AugmentedAURDataset
)


def create_augmented_dataloader(
    config,
    specifications,
    policy_path=None,
    split="train"
):

    validate_config(config)

    if split not in ("train", "validate"):
        raise LoaderError(
            "Only train and validation are allowed"
        )

    if split == "validate":

        return create_dataloader(
            config,
            specifications,
            split="validate"
        )

    if policy_path is None:

        policy_path = (
            Path(config["paths"]["project_root"])
            / "configs"
            / "augmentation_policy_v2.json"
        )

    policy_path = Path(policy_path)

    policy_bytes = policy_path.read_bytes()

    policy_digest = hashlib.sha256(
        policy_bytes
    ).hexdigest()

    if policy_digest != (
        config["augmentation"]["policy_sha256"]
    ):
        raise LoaderError(
            "Augmentation policy hash mismatch"
        )

    policy = json.loads(
        policy_bytes.decode("utf-8-sig")
    )

    if policy.get("version") != (
        config["augmentation"]["policy_version"]
    ):
        raise LoaderError(
            "Augmentation policy version mismatch"
        )

    settings = config["dataloader"]
    training = config["training"]

    if settings["num_workers"] != 0:

        raise LoaderError(
            "Augmented loader currently requires "
            "num_workers=0"
        )

    if (
        settings["pin_memory"]
        and training["device"] == "cpu"
    ):

        raise LoaderError(
            "Pinned memory requires GPU workflow"
        )

    generator = torch.Generator(
        device="cpu"
    )

    generator.manual_seed(
        training["seed"]
    )

    dataset = AugmentedAURDataset(
        config,
        specifications,
        policy,
        split="train",
        enable_augmentation=(
            config["augmentation"]["enabled"]
        )
    )

    try:

        loader = DataLoader(
            dataset=dataset,
            batch_size=training["batch_size"],
            shuffle=settings["train_shuffle"],
            num_workers=0,
            pin_memory=settings["pin_memory"],
            drop_last=False,
            persistent_workers=False,
            generator=generator,
            worker_init_fn=seed_worker
        )

        loader.augmentation_policy_sha256 = policy_digest

    except Exception:

        dataset.close()
        raise

    return loader


def create_augmented_training_loaders(
    config,
    specifications,
    policy_path=None
):

    train = create_augmented_dataloader(
        config,
        specifications,
        policy_path=policy_path,
        split="train"
    )

    try:

        validate = create_augmented_dataloader(
            config,
            specifications,
            policy_path=policy_path,
            split="validate"
        )

    except Exception:

        close_dataloader(train)
        raise

    return {
        "train": train,
        "validate": validate
    }


def set_loader_epoch(loader, epoch):

    if (
        isinstance(epoch, (bool, np.bool_))
        or not isinstance(
            epoch, numbers.Integral
        )
        or not 0 <= epoch < 2 ** 32
    ):

        raise LoaderError(
            "Invalid epoch"
        )

    if not isinstance(
        loader.dataset,
        AugmentedAURDataset
    ):

        raise LoaderError(
            "Expected augmented training dataset"
        )

    if loader.dataset.split != "train":

        raise LoaderError(
            "Epoch augmentation is train-only"
        )

    loader.dataset.set_epoch(
        int(epoch)
    )


def close_augmented_training_loaders(loaders):

    for loader in loaders.values():

        close_dataloader(loader)
