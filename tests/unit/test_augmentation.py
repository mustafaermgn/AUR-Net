import json

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from aur_net.data.augmentation import (
    AugmentationError,
    adjust_brightness,
    adjust_contrast,
    make_sample_rng,
    CommonIntensityAugmentation
)


PROJECT = Path(__file__).resolve().parents[2]


@pytest.fixture
def policy():

    path = (
        PROJECT / "configs/augmentation_policy_v2.json"
    )

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


@pytest.fixture
def image():

    return np.linspace(
        0.0,
        1.0,
        224 * 224,
        dtype=np.float32
    ).reshape(224, 224)


@pytest.mark.parametrize(
    "transform",
    [adjust_brightness, adjust_contrast]
)
@pytest.mark.parametrize(
    "factor",
    [0.9, 0.95, 1.0, 1.05, 1.1]
)
def test_transform_invariants(
    transform,
    factor,
    image
):

    original = image.copy()

    result = transform(image, factor)

    assert result.shape == (224, 224)
    assert result.dtype == np.float32

    assert np.isfinite(result).all()

    assert result.min() >= 0
    assert result.max() <= 1

    assert np.array_equal(image, original)

    assert np.all(result[image == 0] == 0)
    assert np.all(result[image == 1] == 1)

    interior = (image > 0) & (image < 1)

    assert np.all(result[interior] > 0)
    assert np.all(result[interior] < 1)

    assert np.all(
        np.diff(result.reshape(-1)) >= 0
    )


@pytest.mark.parametrize(
    "transform",
    [adjust_brightness, adjust_contrast]
)
def test_identity(transform, image):

    result = transform(image, 1.0)

    np.testing.assert_allclose(
        result,
        image,
        atol=1e-7,
        rtol=1e-6
    )


@pytest.mark.parametrize(
    "factor",
    [0.0, 0.89, 1.11, 2.0, np.nan, np.inf]
)
@pytest.mark.parametrize(
    "transform",
    [adjust_brightness, adjust_contrast]
)
def test_invalid_factor(
    factor,
    transform,
    image
):

    with pytest.raises(AugmentationError):
        transform(image, factor)


@pytest.mark.parametrize(
    "factor",
    [0.9, 1.0, 1.1]
)
def test_brightness_formula(image, factor):

    expected = np.power(
        image,
        1.0 / factor
    )

    actual = adjust_brightness(
        image,
        factor
    )

    np.testing.assert_allclose(
        actual,
        expected,
        atol=1e-7,
        rtol=1e-6
    )


@pytest.mark.parametrize(
    "factor",
    [0.9, 1.0, 1.1]
)
def test_contrast_formula(image, factor):

    a = np.power(image, factor)

    b = np.power(
        1.0 - image,
        factor
    )

    expected = a / (a + b)

    actual = adjust_contrast(
        image,
        factor
    )

    np.testing.assert_allclose(
        actual,
        expected,
        atol=1e-7,
        rtol=1e-6
    )


def test_rng_reproducibility():

    a = make_sample_rng(
        42, 3, 100, stream=0
    ).random(32)

    b = make_sample_rng(
        42, 3, 100, stream=0
    ).random(32)

    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(
    "parameters",
    [
        (43, 3, 100, 0),
        (42, 4, 100, 0),
        (42, 3, 101, 0),
        (42, 3, 100, 1)
    ]
)
def test_rng_independence(parameters):

    reference = make_sample_rng(
        42, 3, 100, stream=0
    ).random(32)

    alternative = make_sample_rng(
        *parameters
    ).random(32)

    assert not np.array_equal(
        reference,
        alternative
    )


def test_policy_version_rejected(policy):

    invalid = deepcopy(policy)

    invalid["version"] = "invalid"

    with pytest.raises(AugmentationError):
        CommonIntensityAugmentation(invalid)


@pytest.mark.parametrize(
    "method",
    ["brightness", "contrast"]
)
def test_policy_method_rejected(
    policy,
    method
):

    invalid = deepcopy(policy)

    invalid["common_augmentation"][
        method
    ]["method"] = "invalid"

    with pytest.raises(AugmentationError):
        CommonIntensityAugmentation(invalid)


def test_common_augmentation_replay(
    policy,
    image
):

    augmentation = (
        CommonIntensityAugmentation(policy)
    )

    a, trace_a = augmentation(
        image,
        make_sample_rng(42, 3, 100)
    )

    b, trace_b = augmentation(
        image,
        make_sample_rng(42, 3, 100)
    )

    np.testing.assert_array_equal(a, b)

    assert trace_a == trace_b


def test_common_no_new_saturation(
    policy,
    image
):

    augmentation = (
        CommonIntensityAugmentation(policy)
    )

    interior = (image > 0) & (image < 1)

    for index in range(32):

        result, _ = augmentation(
            image,
            make_sample_rng(42, 3, index)
        )

        assert np.all(
            result[interior] > 0
        )

        assert np.all(
            result[interior] < 1
        )

        assert np.all(
            result[image == 0] == 0
        )

        assert np.all(
            result[image == 1] == 1
        )
