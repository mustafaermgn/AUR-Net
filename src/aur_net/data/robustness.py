"""Controlled robustness perturbations for AUR-Net."""

import math
import numbers

import cv2
import numpy as np

from aur_net.data.augmentation import (
    AugmentationError,
    validate_image,
    make_sample_rng
)

from aur_net.data.spatial_augmentation import (
    validate_masks
)


def validate_scalar(value, low, high, name):

    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, numbers.Real)
        or not math.isfinite(float(value))
        or not low <= value <= high
    ):
        raise AugmentationError(
            f"Invalid {name}: {value}"
        )

    return float(value)


def validate_rng(rng):

    if not isinstance(rng, np.random.Generator):

        raise AugmentationError(
            "Explicit NumPy Generator required"
        )


def gaussian_noise(image, std, rng):

    validate_image(image)
    validate_rng(rng)

    std = validate_scalar(
        std, 0.005, 0.015, "noise std"
    )

    noise = rng.normal(
        0.0, std, image.shape
    ).astype(np.float32)

    result = np.clip(
        image + noise, 0.0, 1.0
    ).astype(np.float32, copy=False)

    validate_image(result)

    return result


def gamma_correction(image, gamma):

    validate_image(image)

    gamma = validate_scalar(
        gamma, 0.9, 1.1, "gamma"
    )

    result = np.power(
        image,
        np.float32(gamma)
    ).astype(np.float32, copy=False)

    validate_image(result)

    return result


def build_protection_map(masks):

    validate_masks(masks)

    union = masks.max(
        axis=0
    ).astype(np.uint8)

    outside = (
        1 - union
    ).astype(np.uint8)

    distance = cv2.distanceTransform(
        outside,
        cv2.DIST_L2,
        cv2.DIST_MASK_PRECISE
    )

    # Protect anatomy and a 12-pixel margin.
    # Gradually increase perturbation over
    # the following 8 pixels.

    weight = np.clip(
        (distance - 12.0) / 8.0,
        0.0,
        1.0
    ).astype(np.float32)

    return weight


def anatomy_aware_noise(
    image,
    masks,
    std,
    rng
):

    validate_image(image)
    validate_rng(rng)

    std = validate_scalar(
        std, 0.005, 0.015, "noise std"
    )

    weight = build_protection_map(
        masks
    )

    noise = rng.normal(
        0.0,
        std,
        image.shape
    ).astype(np.float32)

    result = np.clip(
        image + weight * noise,
        0.0,
        1.0
    ).astype(np.float32, copy=False)

    validate_image(result)

    return result, weight


class RobustnessPerturbation:

    METHODS = (
        "gaussian_noise",
        "gamma",
        "anatomy_aware_noise"
    )

    PROBABILITIES = (
        0.4,
        0.3,
        0.3
    )

    def __call__(
        self,
        image,
        masks,
        seed,
        epoch,
        array_index
    ):

        validate_image(image)
        validate_masks(masks)

        rng = make_sample_rng(
            seed,
            epoch,
            array_index,
            stream=1
        )

        method = str(
            rng.choice(
                self.METHODS,
                p=self.PROBABILITIES
            )
        )

        trace = {
            "method": method,
            "stream": 1,
            "seed": int(seed),
            "epoch": int(epoch),
            "array_index": int(array_index)
        }

        if method == "gaussian_noise":

            std = float(
                rng.uniform(0.005, 0.015)
            )

            output = gaussian_noise(
                image, std, rng
            )

            trace["std"] = std

        elif method == "gamma":

            gamma = float(
                rng.uniform(0.9, 1.1)
            )

            output = gamma_correction(
                image, gamma
            )

            trace["gamma"] = gamma

        else:

            std = float(
                rng.uniform(0.005, 0.015)
            )

            output, weight = anatomy_aware_noise(
                image, masks, std, rng
            )

            trace["std"] = std

            trace["protected_fraction"] = float(
                (weight == 0).mean()
            )

            trace["transition_fraction"] = float(
                (
                    (weight > 0)
                    & (weight < 1)
                ).mean()
            )

        return output, trace
