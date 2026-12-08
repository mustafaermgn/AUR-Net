import numpy as np
import pytest
import torch

from aur_net.data.masks import (
    decode_masks,
    anatomy_union,
    MaskError
)

from aur_net.data.transforms import (
    TransformError,
    image_to_tensor,
    denormalize_image,
    masks_to_tensor,
    union_to_tensor,
    targets_to_tensor,
    weights_to_tensor,
    evaluation_targets_to_tensor,
    evaluation_mask_to_tensor
)

torch.set_num_threads(1)


@pytest.fixture
def masks():
    result = np.zeros((3, 224, 224), dtype=np.uint8)

    result[0, 20:100, 20:80] = 1
    result[1, 20:100, 140:200] = 1
    result[2, 80:150, 70:150] = 1

    return result


@pytest.mark.parametrize("pixel", [0, 1, 64, 128, 254, 255])
def test_image_roundtrip(pixel):
    image = np.full(
        (224, 224), pixel, dtype=np.uint8
    )

    tensor = image_to_tensor(image)

    assert tensor.shape == (3, 224, 224)
    assert tensor.dtype == torch.float32
    assert tensor.device.type == "cpu"
    assert tensor.is_contiguous()

    restored = denormalize_image(tensor)

    assert torch.allclose(
        restored,
        torch.full_like(restored, pixel / 255),
        atol=1e-6
    )


@pytest.mark.parametrize("shape", [
    (128, 128),
    (224, 224, 3),
    (1, 224, 224)
])
def test_invalid_image_shape(shape):
    with pytest.raises(TransformError):
        image_to_tensor(
            np.zeros(shape, dtype=np.uint8)
        )


@pytest.mark.parametrize("dtype", [
    np.float32,
    np.float64,
    np.int32
])
def test_invalid_image_dtype(dtype):
    with pytest.raises(TransformError):
        image_to_tensor(
            np.zeros((224, 224), dtype=dtype)
        )


def test_image_source_unchanged():
    image = np.full(
        (224, 224), 128, dtype=np.uint8
    )

    tensor = image_to_tensor(image)
    tensor.zero_()

    assert np.all(image == 128)


def test_mask_roundtrip(masks):
    packed = np.packbits(
        masks.reshape(3, -1),
        axis=1,
        bitorder="big"
    )

    decoded = decode_masks(packed)

    assert np.array_equal(decoded, masks)


def test_mask_union(masks):
    result = anatomy_union(masks)

    expected = np.any(
        masks != 0, axis=0
    )

    assert np.array_equal(result, expected)


def test_mask_tensor(masks):
    tensor = masks_to_tensor(masks)

    assert tensor.shape == (3, 224, 224)
    assert tensor.dtype == torch.float32
    assert np.array_equal(tensor.numpy(), masks)


def test_union_tensor(masks):
    tensor = union_to_tensor(masks)

    assert tensor.shape == (1, 224, 224)
    assert tensor.dtype == torch.float32

    assert np.array_equal(
        tensor[0].numpy(),
        np.any(masks != 0, axis=0)
    )


def test_invalid_packed_mask():
    with pytest.raises(MaskError):
        decode_masks(
            np.zeros((3, 100), dtype=np.uint8)
        )


@pytest.mark.parametrize("value", [0.0, 0.5, 1.0])
def test_valid_targets(value):
    array = np.full(
        6, value, dtype=np.float32
    )

    tensor = targets_to_tensor(array)

    assert tensor.dtype == torch.float32
    assert np.array_equal(tensor.numpy(), array)


@pytest.mark.parametrize("value", [
    -1.0, 2.0, np.nan, np.inf
])
def test_invalid_targets(value):
    with pytest.raises(TransformError):
        targets_to_tensor(
            np.full(6, value, dtype=np.float32)
        )


@pytest.mark.parametrize("value", [
    0.0, 0.3, 0.7, 1.0
])
def test_valid_weights(value):
    array = np.full(
        6, value, dtype=np.float32
    )

    assert np.array_equal(
        weights_to_tensor(array).numpy(),
        array
    )


@pytest.mark.parametrize("value", [
    -0.1, 1.1, np.nan, np.inf
])
def test_invalid_weights(value):
    with pytest.raises(TransformError):
        weights_to_tensor(
            np.full(6, value, dtype=np.float32)
        )


def test_evaluation_targets():
    array = np.array(
        [1, 0, 1, 0, 1, 0],
        dtype=np.uint8
    )

    tensor = evaluation_targets_to_tensor(array)

    assert tensor.dtype == torch.float32
    assert np.array_equal(tensor.numpy(), array)


def test_evaluation_mask():
    array = np.array(
        [True, False, True, False, True, False]
    )

    tensor = evaluation_mask_to_tensor(array)

    assert tensor.dtype == torch.bool
    assert np.array_equal(tensor.numpy(), array)


def test_invalid_evaluation_mask():
    with pytest.raises(TransformError):
        evaluation_mask_to_tensor(
            np.ones(6, dtype=np.uint8)
        )
