"""Augmentation-enabled AUR-Net dataset."""

import numbers
from copy import deepcopy

import numpy as np
import torch

from aur_net.data.dataset import (
    AURDataset,
    DatasetError
)

from aur_net.data.transforms import (
    IMAGENET_MEAN,
    IMAGENET_STD
)

from aur_net.data.augmentation import (
    validate_image,
    make_sample_rng,
    CommonIntensityAugmentation
)

from aur_net.data.robustness import (
    RobustnessPerturbation
)


_MEAN = torch.tensor(
    IMAGENET_MEAN,
    dtype=torch.float32
).view(3, 1, 1)

_STD = torch.tensor(
    IMAGENET_STD,
    dtype=torch.float32
).view(3, 1, 1)


def float_image_to_tensor(image):

    validate_image(image)

    tensor = torch.from_numpy(
        np.array(
            image,
            dtype=np.float32,
            copy=True,
            order="C"
        )
    )

    tensor = tensor.unsqueeze(0).repeat(
        3, 1, 1
    )

    return tensor.sub_(
        _MEAN
    ).div_(
        _STD
    ).contiguous()


class AugmentedAURDataset(AURDataset):

    def __init__(
        self,
        config,
        specifications,
        policy,
        split="train",
        *,
        enable_augmentation=True
    ):

        if not isinstance(
            enable_augmentation, bool
        ):
            raise DatasetError(
                "enable_augmentation must be boolean"
            )

        if policy["version"] != (
            "augmentation_policy_v2"
        ):
            raise DatasetError(
                "Unsupported augmentation policy"
            )

        if policy["image_size"] != (
            config["data"]["image_size"]
        ):
            raise DatasetError(
                "Image size mismatch"
            )

        if not policy["splits"]["train"]:
            raise DatasetError(
                "Training augmentation disabled by policy"
            )

        if any(
            value
            for name, value in policy["splits"].items()
            if name != "train"
        ):
            raise DatasetError(
                "Evaluation augmentation is forbidden"
            )

        if not policy["apply_before_normalization"]:
            raise DatasetError(
                "Invalid normalization order"
            )

        if not policy["online_augmentation"]:
            raise DatasetError(
                "Online augmentation required"
            )

        if policy["save_augmented_images"]:
            raise DatasetError(
                "Augmented disk copies forbidden"
            )

        common = policy["common_augmentation"]

        if not common[
            "shared_across_ablation_experiments"
        ]:
            raise DatasetError(
                "Common augmentation must be shared"
            )

        if (
            common["rotation"]["enabled"]
            or common["translation"]["enabled"]
        ):
            raise DatasetError(
                "Spatial augmentation not integrated"
            )

        super().__init__(
            config,
            specifications,
            split=split
        )

        self.policy = deepcopy(policy)

        self.augmentation_enabled = (
            enable_augmentation
            and config["augmentation"]["enabled"]
            and split == "train"
        )

        self.robustness_enabled = (
            self.augmentation_enabled
            and config["model"]["robustness_enabled"]
        )

        self.seed = int(
            config["training"]["seed"]
        )

        self.epoch = 0

        self.common_augmentation = (
            CommonIntensityAugmentation(
                self.policy
            )
        )

        self.robustness_perturbation = (
            RobustnessPerturbation()
        )


    def set_epoch(self, epoch):

        if self._closed:
            raise RuntimeError(
                "Dataset is closed"
            )

        if (
            isinstance(epoch, (bool, np.bool_))
            or not isinstance(
                epoch, numbers.Integral
            )
            or not 0 <= epoch < 2 ** 32
        ):
            raise DatasetError(
                "Invalid epoch"
            )

        self.epoch = int(epoch)


    def __getitem__(self, index):

        sample = super().__getitem__(index)

        if not self.augmentation_enabled:
            return sample

        array_index = sample["array_index"]

        storage = self._get_storage()

        raw = storage.read(
            "images", array_index
        )

        image = (
            raw.astype(np.float32)
            / np.float32(255.0)
        )

        rng = make_sample_rng(
            self.seed,
            self.epoch,
            array_index,
            stream=0
        )

        reference, common_trace = (
            self.common_augmentation(
                image, rng
            )
        )

        sample["image"] = (
            float_image_to_tensor(reference)
        )

        if self.robustness_enabled:

            masks = (
                sample["anatomy_masks"]
                .numpy()
                .astype(np.uint8)
            )

            perturbed, robustness_trace = (
                self.robustness_perturbation(
                    reference,
                    masks,
                    self.seed,
                    self.epoch,
                    array_index
                )
            )

            sample["perturbed_image"] = (
                float_image_to_tensor(
                    perturbed
                )
            )

        return sample
