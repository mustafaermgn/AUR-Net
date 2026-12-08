"""Binary anatomical mask utilities."""

import numpy as np


IMAGE_SIZE = 224

NUM_ORGANS = 3

NUM_PIXELS = IMAGE_SIZE * IMAGE_SIZE

PACKED_SIZE = (NUM_PIXELS + 7) // 8

BITORDER = "big"

ORGANS = (
    "Left Lung",
    "Right Lung",
    "Heart"
)


class MaskError(ValueError):
    """Raised when an anatomical mask is invalid."""


def validate_masks(
    masks,
    require_nonempty=True
):
    """Validate decoded anatomical masks."""

    if not isinstance(masks, np.ndarray):

        raise MaskError(
            "Masks must be a NumPy array"
        )

    expected_shape = (
        NUM_ORGANS,
        IMAGE_SIZE,
        IMAGE_SIZE
    )

    if masks.shape != expected_shape:

        raise MaskError(
            f"Invalid mask shape: {masks.shape}"
        )

    if masks.dtype != np.uint8:

        raise MaskError(
            f"Invalid mask dtype: {masks.dtype}"
        )

    if np.any(masks > 1):

        raise MaskError(
            "Masks must contain only 0 and 1"
        )

    if require_nonempty:

        areas = masks.sum(
            axis=(1, 2),
            dtype=np.int64
        )

        if np.any(areas == 0):

            raise MaskError(
                "Anatomical mask is empty"
            )

        if np.any(areas == NUM_PIXELS):

            raise MaskError(
                "Anatomical mask covers entire image"
            )


def decode_masks(
    packed,
    validate=True
):
    """Decode packed uint8 masks into binary CHW masks."""

    if not isinstance(packed, np.ndarray):

        raise MaskError(
            "Packed masks must be a NumPy array"
        )

    expected_shape = (
        NUM_ORGANS,
        PACKED_SIZE
    )

    if packed.shape != expected_shape:

        raise MaskError(
            f"Invalid packed shape: {packed.shape}"
        )

    if packed.dtype != np.uint8:

        raise MaskError(
            "Packed masks must use uint8"
        )

    masks = np.unpackbits(
        packed,
        axis=-1,
        count=NUM_PIXELS,
        bitorder=BITORDER
    ).reshape(
        NUM_ORGANS,
        IMAGE_SIZE,
        IMAGE_SIZE
    )

    if validate:

        validate_masks(masks)

    return masks


def encode_masks(masks):
    """Pack binary masks using the original bit order."""

    validate_masks(masks)

    return np.packbits(
        masks.reshape(
            NUM_ORGANS,
            NUM_PIXELS
        ),
        axis=-1,
        bitorder=BITORDER
    )


def mask_area_ratios(masks):
    """Return organ area fractions in the full image."""

    validate_masks(masks)

    areas = masks.sum(
        axis=(1, 2),
        dtype=np.int64
    )

    return (
        areas / NUM_PIXELS
    ).astype(np.float32)


def anatomy_union(masks):
    """Return the binary union of all organ masks."""

    validate_masks(masks)

    return np.any(
        masks != 0,
        axis=0
    ).astype(np.uint8)
