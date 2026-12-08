"""Deterministic CPU tensor transformations."""

import numpy as np
import torch

from aur_net.data.masks import (
    validate_masks,
    anatomy_union
)


IMAGE_SIZE = 224

NUM_CLASSES = 6

IMAGENET_MEAN = (
    0.485, 0.456, 0.406
)

IMAGENET_STD = (
    0.229, 0.224, 0.225
)

_MEAN = torch.tensor(
    IMAGENET_MEAN,
    dtype=torch.float32,
    device="cpu"
).view(3, 1, 1)

_STD = torch.tensor(
    IMAGENET_STD,
    dtype=torch.float32,
    device="cpu"
).view(3, 1, 1)


class TransformError(ValueError):
    """Raised for invalid transformation inputs."""


def image_to_tensor(image):
    """Convert grayscale uint8 image to normalized CHW."""

    if not isinstance(image, np.ndarray):

        raise TransformError(
            "Image must be a NumPy array"
        )

    if image.shape != (IMAGE_SIZE, IMAGE_SIZE):

        raise TransformError(
            f"Invalid image shape: {image.shape}"
        )

    if image.dtype != np.uint8:

        raise TransformError(
            f"Invalid image dtype: {image.dtype}"
        )

    tensor = torch.from_numpy(
        np.array(image, copy=True, order="C")
    ).to(torch.float32)

    tensor = tensor.div_(255.0)

    tensor = tensor.unsqueeze(0).repeat(
        3, 1, 1
    )

    tensor.sub_(_MEAN).div_(_STD)

    return tensor.contiguous()


def denormalize_image(tensor):
    """Recover display-ready RGB values in [0, 1]."""

    if not isinstance(tensor, torch.Tensor):

        raise TransformError(
            "Expected PyTorch tensor"
        )

    if tensor.shape != (
        3, IMAGE_SIZE, IMAGE_SIZE
    ):

        raise TransformError(
            "Invalid tensor shape"
        )

    if tensor.dtype != torch.float32:

        raise TransformError(
            "Expected float32 tensor"
        )

    if not torch.isfinite(tensor).all():

        raise TransformError(
            "Nonfinite image tensor"
        )

    mean = _MEAN.to(tensor.device)

    std = _STD.to(tensor.device)

    return (
        tensor * std + mean
    ).clamp(0.0, 1.0)


def masks_to_tensor(masks):
    """Convert binary organ masks without normalization."""

    validate_masks(masks)

    return torch.from_numpy(
        np.array(masks, copy=True, order="C")
    ).to(torch.float32)


def union_to_tensor(masks):
    """Convert the anatomy union to a one-channel tensor."""

    union = anatomy_union(masks)

    return torch.from_numpy(
        union
    ).to(torch.float32).unsqueeze(0)


def _validate_vector(array, name, dtype):

    if not isinstance(array, np.ndarray):

        raise TransformError(
            f"{name} must be a NumPy array"
        )

    if array.shape != (NUM_CLASSES,):

        raise TransformError(
            f"Invalid {name} shape"
        )

    if array.dtype != np.dtype(dtype):

        raise TransformError(
            f"Invalid {name} dtype"
        )


def _float_vector(array, name):

    _validate_vector(
        array, name, np.float32
    )

    if not np.isfinite(array).all():

        raise TransformError(
            f"Nonfinite {name}"
        )

    if np.any(array < 0) or np.any(array > 1):

        raise TransformError(
            f"{name} outside [0, 1]"
        )

    return torch.from_numpy(
        np.array(array, copy=True, order="C")
    )


def targets_to_tensor(targets):

    return _float_vector(
        targets, "targets"
    )


def weights_to_tensor(weights):

    return _float_vector(
        weights, "weights"
    )


def evaluation_targets_to_tensor(targets):

    _validate_vector(
        targets,
        "evaluation targets",
        np.uint8
    )

    if np.any(targets > 1):

        raise TransformError(
            "Evaluation targets must be binary"
        )

    return torch.from_numpy(
        np.array(targets, copy=True, order="C")
    ).to(torch.float32)


def evaluation_mask_to_tensor(mask):

    _validate_vector(
        mask,
        "evaluation mask",
        np.bool_
    )

    return torch.from_numpy(
        np.array(mask, copy=True, order="C")
    )
