"""Memory-efficient AUR-Net dataset."""

import os
import operator

from copy import deepcopy

import numpy as np
import torch

from torch.utils.data import Dataset

from aur_net.data.storage import ArrayStorage
from aur_net.data.masks import decode_masks

from aur_net.data.transforms import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    image_to_tensor,
    masks_to_tensor,
    union_to_tensor,
    targets_to_tensor,
    weights_to_tensor,
    evaluation_targets_to_tensor,
    evaluation_mask_to_tensor
)


class DatasetError(ValueError):
    """Raised for invalid dataset configuration."""


class AURDataset(Dataset):
    """Read one MIMIC-CXR-JPG sample at a time."""

    VALID_SPLITS = (
        "train",
        "validate",
        "test"
    )

    def __init__(
        self,
        config,
        specifications,
        split="train",
        include_anatomy=None
    ):

        if split not in self.VALID_SPLITS:

            raise DatasetError(
                f"Invalid split: {split}"
            )

        self.config = deepcopy(config)

        self.specifications = deepcopy(
            specifications
        )

        self.split = split

        self.label_strategy = (
            self.config["data"]["train_label_strategy"]
        )

        if self.label_strategy not in (
            self.config["data"]["available_label_strategies"]
        ):

            raise DatasetError(
                "Invalid label strategy"
            )

        normalization = (
            self.config["data"]["normalization"]
        )

        if (
            normalization["type"] != "imagenet"
            or tuple(normalization["mean"]) != IMAGENET_MEAN
            or tuple(normalization["std"]) != IMAGENET_STD
        ):

            raise DatasetError(
                "Unsupported normalization"
            )

        if include_anatomy is None:

            include_anatomy = (
                split == "train"
                and (
                    self.config["model"]["anatomy_enabled"]
                    or self.config["model"]["robustness_enabled"]
                )
            )

        if not isinstance(include_anatomy, bool):

            raise DatasetError(
                "include_anatomy must be boolean"
            )

        self.include_anatomy = include_anatomy

        self._storage = None
        self._pid = None
        self._closed = False

        with ArrayStorage(
            self.config,
            self.specifications
        ) as storage:

            self.indices = np.array(
                storage.split_indices(split),
                dtype=np.int64,
                copy=True
            )

        expected_count = (
            self.config["data"][f"{split}_images"]
        )

        if len(self.indices) != expected_count:

            raise DatasetError(
                "Unexpected split size"
            )

        self.indices.flags.writeable = False

    def __len__(self):

        return len(self.indices)

    def _get_storage(self):

        if self._closed:

            raise RuntimeError(
                "Dataset is closed"
            )

        pid = os.getpid()

        if self._storage is None or self._pid != pid:

            if self._storage is not None:

                self._storage.__exit__(
                    None, None, None
                )

            storage = ArrayStorage(
                self.config,
                self.specifications
            )

            storage.__enter__()

            self._storage = storage
            self._pid = pid

        return self._storage

    def __getitem__(self, index):

        if isinstance(index, (bool, np.bool_)):

            raise TypeError(
                "Boolean index is not supported"
            )

        index = operator.index(index)

        if index < 0 or index >= len(self):

            raise IndexError(
                f"Index outside dataset: {index}"
            )

        storage = self._get_storage()

        array_index = int(
            self.indices[index]
        )

        image = image_to_tensor(
            storage.read("images", array_index)
        )

        evaluation_targets = (
            evaluation_targets_to_tensor(
                storage.read(
                    "evaluation_targets",
                    array_index
                )
            )
        )

        evaluation_mask = (
            evaluation_mask_to_tensor(
                storage.read(
                    "evaluation_mask",
                    array_index
                )
            )
        )

        if self.split == "train":

            targets = targets_to_tensor(
                storage.read(
                    f"{self.label_strategy}_targets",
                    array_index
                )
            )

            weights = weights_to_tensor(
                storage.read(
                    f"{self.label_strategy}_weights",
                    array_index
                )
            )

        else:

            targets = evaluation_targets.clone()

            weights = evaluation_mask.to(
                torch.float32
            )

        sample = {
            "image": image,
            "targets": targets,
            "weights": weights,
            "evaluation_targets": evaluation_targets,
            "evaluation_mask": evaluation_mask,
            "array_index": array_index
        }

        if self.include_anatomy:

            masks = decode_masks(
                storage.read(
                    "masks", array_index
                )
            )

            sample["anatomy_masks"] = (
                masks_to_tensor(masks)
            )

            sample["anatomy_union"] = (
                union_to_tensor(masks)
            )

        return sample

    def close(self):

        if self._storage is not None:

            self._storage.__exit__(
                None, None, None
            )

            self._storage = None

        self._pid = None
        self._closed = True

    def __enter__(self):

        if self._closed:

            raise RuntimeError(
                "Dataset is closed"
            )

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback
    ):

        self.close()

    def __getstate__(self):

        state = self.__dict__.copy()

        state["_storage"] = None
        state["_pid"] = None

        return state
