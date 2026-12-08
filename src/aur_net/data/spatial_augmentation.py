"""Synchronized spatial augmentation for AUR-Net."""

import math
import numbers

import cv2
import numpy as np

from aur_net.data.augmentation import (
    AugmentationError,
    validate_image
)


IMAGE_SIZE = 224
MAX_ROTATION = 5.0
MAX_TRANSLATION = 0.02


def validate_masks(masks):

    if not isinstance(masks, np.ndarray):
        raise AugmentationError(
            "Masks must be a NumPy array"
        )

    if masks.shape != (3, 224, 224):
        raise AugmentationError(
            f"Invalid mask shape: {masks.shape}"
        )

    if masks.dtype != np.uint8:
        raise AugmentationError(
            "Masks must have uint8 dtype"
        )

    if not np.all(
        (masks == 0) | (masks == 1)
    ):
        raise AugmentationError(
            "Masks must be binary"
        )

    if np.any(
        masks.sum(axis=(1, 2)) == 0
    ):
        raise AugmentationError(
            "Anatomical masks cannot be empty"
        )


def validate_parameter(value, limit, name):

    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, numbers.Real)
        or not math.isfinite(float(value))
        or abs(value) > limit
    ):
        raise AugmentationError(
            f"Invalid {name}: {value}"
        )

    return float(value)


def build_affine_matrix(
    angle=0.0,
    translate_x=0.0,
    translate_y=0.0
):

    angle = validate_parameter(
        angle, MAX_ROTATION, "rotation"
    )

    translate_x = validate_parameter(
        translate_x,
        MAX_TRANSLATION,
        "translation_x"
    )

    translate_y = validate_parameter(
        translate_y,
        MAX_TRANSLATION,
        "translation_y"
    )

    center = (
        (IMAGE_SIZE - 1) / 2.0,
        (IMAGE_SIZE - 1) / 2.0
    )

    matrix = cv2.getRotationMatrix2D(
        center,
        angle,
        1.0
    )

    matrix[0, 2] += (
        translate_x * IMAGE_SIZE
    )

    matrix[1, 2] += (
        translate_y * IMAGE_SIZE
    )

    return matrix


def apply_spatial_transform(
    image,
    masks=None,
    angle=0.0,
    translate_x=0.0,
    translate_y=0.0
):

    validate_image(image)

    if masks is not None:
        validate_masks(masks)

    matrix = build_affine_matrix(
        angle,
        translate_x,
        translate_y
    )

    identity = (
        angle == 0
        and translate_x == 0
        and translate_y == 0
    )

    if identity:

        transformed_image = image.copy()

        transformed_masks = (
            masks.copy()
            if masks is not None
            else None
        )

    else:

        transformed_image = cv2.warpAffine(
            image,
            matrix,
            (IMAGE_SIZE, IMAGE_SIZE),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )

        transformed_image = np.clip(
            transformed_image,
            0.0,
            1.0
        ).astype(
            np.float32,
            copy=False
        )

        transformed_masks = None

        if masks is not None:

            transformed_masks = np.stack([
                cv2.warpAffine(
                    mask,
                    matrix,
                    (IMAGE_SIZE, IMAGE_SIZE),
                    flags=cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0
                )
                for mask in masks
            ]).astype(
                np.uint8,
                copy=False
            )

    validate_image(transformed_image)

    union = None

    if transformed_masks is not None:

        validate_masks(transformed_masks)

        union = np.max(
            transformed_masks,
            axis=0,
            keepdims=True
        )

    trace = {
        "angle": float(angle),
        "translate_x_fraction": float(
            translate_x
        ),
        "translate_y_fraction": float(
            translate_y
        ),
        "translate_x_pixels": float(
            translate_x * IMAGE_SIZE
        ),
        "translate_y_pixels": float(
            translate_y * IMAGE_SIZE
        ),
        "affine_matrix": matrix.tolist(),
        "identity": bool(identity)
    }

    return (
        transformed_image,
        transformed_masks,
        union,
        trace
    )
