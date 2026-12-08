'''AUR-Net DataLoader factory.'''

import random

import numpy as np
import torch

from torch.utils.data import DataLoader

from aur_net.utils.config import validate_config
from aur_net.data.dataset import AURDataset


class LoaderError(ValueError):
    '''Invalid DataLoader configuration.'''


def seed_worker(worker_id):
    '''Initialize NumPy and Python worker RNGs.'''

    worker_seed = torch.initial_seed() % (2 ** 32)

    np.random.seed(worker_seed)
    random.seed(worker_seed)


def create_dataloader(
    config,
    specifications,
    split="train",
    *,
    allow_test=False
):
    '''Create a configured AUR-Net DataLoader.'''

    validate_config(config)

    if split not in ("train", "validate", "test"):
        raise LoaderError(
            f"Unsupported split: {split}"
        )

    if not isinstance(allow_test, bool):
        raise LoaderError(
            "allow_test must be boolean"
        )

    if split == "test" and not allow_test:
        raise LoaderError(
            "Test access is disabled by default"
        )

    training = config["training"]
    settings = config["dataloader"]

    batch_size = training["batch_size"]
    workers = settings["num_workers"]

    shuffle = (
        settings["train_shuffle"]
        if split == "train"
        else settings["evaluation_shuffle"]
    )

    pin_memory = settings["pin_memory"]

    if not isinstance(pin_memory, bool):
        raise LoaderError(
            "pin_memory must be boolean"
        )

    if pin_memory and training["device"] == "cpu":
        raise LoaderError(
            "Pinned memory requires a GPU workflow"
        )

    seed_offsets = {
        "train": 0,
        "validate": 1,
        "test": 2
    }

    seed = (
        training["seed"] + seed_offsets[split]
    ) % (2 ** 32)

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)

    dataset = AURDataset(
        config,
        specifications,
        split=split
    )

    try:

        loader = DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=workers,
            pin_memory=pin_memory,
            drop_last=False,
            persistent_workers=False,
            generator=generator,
            worker_init_fn=seed_worker
        )

    except Exception:
        dataset.close()
        raise

    return loader


def close_dataloader(loader):
    '''Release parent Dataset resources.'''

    loader.dataset.close()


def create_training_loaders(
    config,
    specifications
):
    '''Create train and validation loaders only.'''

    train = create_dataloader(
        config,
        specifications,
        split="train"
    )

    try:

        validate = create_dataloader(
            config,
            specifications,
            split="validate"
        )

    except Exception:
        close_dataloader(train)
        raise

    return {
        "train": train,
        "validate": validate
    }
