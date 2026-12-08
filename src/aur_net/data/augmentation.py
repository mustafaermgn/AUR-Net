"""Controlled intensity augmentation for AUR-Net."""

import math
import numbers

import numpy as np


class AugmentationError(ValueError):
    """Invalid augmentation input or configuration."""


def validate_image(image):

    if not isinstance(image, np.ndarray):
        raise AugmentationError(
            "Image must be a NumPy array"
        )

    if image.shape != (224, 224):
        raise AugmentationError(
            f"Invalid image shape: {image.shape}"
        )

    if image.dtype != np.float32:
        raise AugmentationError(
            "Image dtype must be float32"
        )

    if not np.isfinite(image).all():
        raise AugmentationError(
            "Image contains non-finite values"
        )

    if image.min() < 0 or image.max() > 1:
        raise AugmentationError(
            "Image values must be in [0, 1]"
        )


def validate_factor(factor):

    if (
        isinstance(factor, (bool, np.bool_))
        or not isinstance(factor, numbers.Real)
        or not math.isfinite(float(factor))
        or not 0.9 <= factor <= 1.1
    ):
        raise AugmentationError(
            "Factor must be in [0.9, 1.1]"
        )

    return np.float32(factor)


def adjust_brightness(image, factor):
    """Gamma-based brightness preserving intensity endpoints."""

    validate_image(image)
    factor = validate_factor(factor)

    if factor == 1.0:
        return image.copy()

    gamma = 1.0 / float(factor)

    result = np.power(
        image, gamma
    ).astype(np.float32)

    validate_image(result)

    return result


def adjust_contrast(image, factor):
    """Soft nonlinear contrast preserving intensity endpoints."""

    validate_image(image)
    factor = validate_factor(factor)

    if factor == 1.0:
        return image.copy()

    left = np.power(image, factor)

    right = np.power(
        1.0 - image, factor
    )

    result = (
        left / (left + right)
    ).astype(np.float32)

    validate_image(result)

    return result


def make_sample_rng(
    seed,
    epoch,
    array_index,
    stream=0
):

    values = (
        seed,
        epoch,
        array_index,
        stream
    )

    for value in values:

        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(
                value, numbers.Integral
            )
            or not 0 <= value < 2 ** 32
        ):
            raise AugmentationError(
                "RNG identifiers must be "
                "unsigned 32-bit integers"
            )

    sequence = np.random.SeedSequence(
        [int(value) for value in values]
    )

    return np.random.default_rng(sequence)


class CommonIntensityAugmentation:

    def __init__(self, policy):

        if policy.get("version") != (
            "augmentation_policy_v2"
        ):
            raise AugmentationError(
                "Unsupported intensity policy version"
            )

        common = policy["common_augmentation"]

        if common["brightness"].get("method") != (
            "gamma_inverse_factor"
        ):
            raise AugmentationError(
                "Unsupported brightness method"
            )

        if common["contrast"].get("method") != (
            "soft_nonlinear"
        ):
            raise AugmentationError(
                "Unsupported contrast method"
            )

        self.brightness = self._validate_rule(
            common["brightness"]
        )

        self.contrast = self._validate_rule(
            common["contrast"]
        )

    @staticmethod
    def _validate_rule(rule):

        enabled = rule["enabled"]
        probability = rule["probability"]
        low, high = rule["factor_range"]

        if not isinstance(enabled, bool):
            raise AugmentationError(
                "Enabled must be boolean"
            )

        if (
            isinstance(probability, bool)
            or not isinstance(
                probability, numbers.Real
            )
            or not math.isfinite(probability)
            or not 0 <= probability <= 1
        ):
            raise AugmentationError(
                "Invalid probability"
            )

        validate_factor(low)
        validate_factor(high)

        if low > high:
            raise AugmentationError(
                "Invalid factor range"
            )

        return {
            "enabled": enabled,
            "probability": float(probability),
            "factor_range": (
                float(low), float(high)
            )
        }

    def __call__(self, image, rng):

        validate_image(image)

        if not isinstance(
            rng, np.random.Generator
        ):
            raise AugmentationError(
                "Explicit NumPy Generator required"
            )

        result = image.copy()

        trace = {
            "brightness_applied": False,
            "brightness_factor": 1.0,
            "contrast_applied": False,
            "contrast_factor": 1.0
        }

        # Fixed number of random draws.
        # Keeps the two decisions independent.

        brightness_draw = rng.random()
        brightness_factor = rng.uniform(
            *self.brightness["factor_range"]
        )

        contrast_draw = rng.random()
        contrast_factor = rng.uniform(
            *self.contrast["factor_range"]
        )

        if (
            self.brightness["enabled"]
            and brightness_draw
            < self.brightness["probability"]
        ):

            result = adjust_brightness(
                result, brightness_factor
            )

            trace["brightness_applied"] = True

            trace["brightness_factor"] = float(
                brightness_factor
            )

        if (
            self.contrast["enabled"]
            and contrast_draw
            < self.contrast["probability"]
        ):

            result = adjust_contrast(
                result, contrast_factor
            )

            trace["contrast_applied"] = True

            trace["contrast_factor"] = float(
                contrast_factor
            )

        validate_image(result)

        return result, trace
