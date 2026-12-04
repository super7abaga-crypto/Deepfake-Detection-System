"""Validation, preprocessing and tensor conversion for uploaded images."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from backend.services.image_service import (
    image_to_tensor,
    preprocess_image,
    validate_image,
)
from tests.conftest import make_image

TARGET = 224
GREY = (127, 127, 127)


# --------------------------------------------------------------------------- #
# validate_image
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP", "BMP"])
def test_validate_image_accepts_real_images(tmp_path, fmt):
    path = tmp_path / f"picture.{fmt.lower()}"
    make_image().save(path, format=fmt)

    result = validate_image(path)

    assert result == {"valid": True, "message": "Image is valid."}


def test_validate_image_accepts_a_string_path(image_path):
    result = validate_image(str(image_path))

    assert result["valid"] is True


def test_validate_image_rejects_bytes_that_are_not_an_image(tmp_path):
    path = tmp_path / "fake.png"
    path.write_bytes(b"this is definitely not a png")

    result = validate_image(path)

    assert result["valid"] is False
    assert result["message"] == "Invalid or corrupted image."


def test_validate_image_rejects_a_truncated_png(tmp_path):
    path = tmp_path / "truncated.png"
    make_image().save(path)
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 3])

    result = validate_image(path)

    assert result["valid"] is False


def test_validate_image_rejects_a_missing_file(tmp_path):
    result = validate_image(tmp_path / "does_not_exist.png")

    assert result["valid"] is False
    assert result["message"] == "Invalid or corrupted image."


def test_validate_image_rejects_an_empty_file(tmp_path):
    path = tmp_path / "empty.png"
    path.write_bytes(b"")

    assert validate_image(path)["valid"] is False


# --------------------------------------------------------------------------- #
# preprocess_image
# --------------------------------------------------------------------------- #


def test_preprocess_returns_a_224_square_in_rgb(image_path):
    processed = preprocess_image(image_path)

    assert processed.size == (TARGET, TARGET)
    assert processed.mode == "RGB"


def test_preprocess_letterboxes_a_wide_image_with_grey_bars(wide_image_path):
    processed = preprocess_image(wide_image_path)

    # 400x200 fits to 224x112, centred vertically: bars of 56px top and bottom.
    assert processed.getpixel((112, 5)) == GREY
    assert processed.getpixel((112, TARGET - 5)) == GREY
    assert processed.getpixel((112, TARGET // 2)) != GREY


def test_preprocess_letterboxes_a_tall_image_with_grey_pillars(tall_image_path):
    processed = preprocess_image(tall_image_path)

    # 100x400 fits to 56x224, centred horizontally: pillars of 84px each side.
    assert processed.getpixel((5, 112)) == GREY
    assert processed.getpixel((TARGET - 5, 112)) == GREY
    assert processed.getpixel((TARGET // 2, 112)) != GREY


def test_preprocess_does_not_stretch_a_square_image(image_path):
    processed = preprocess_image(image_path)

    assert processed.getpixel((2, 2)) != GREY
    assert processed.getpixel((TARGET - 3, TARGET - 3)) != GREY


def test_preprocess_preserves_the_aspect_ratio(wide_image_path):
    processed = preprocess_image(wide_image_path)

    # Every non-grey pixel should be inside the 224x112 content band.
    pixels = np.asarray(processed)
    non_grey_rows = np.where((pixels != GREY).any(axis=(1, 2)))[0]

    assert non_grey_rows.min() >= 55
    assert non_grey_rows.max() <= 168
    assert len(non_grey_rows) == pytest.approx(112, abs=2)


@pytest.mark.parametrize(
    "mode, suffix",
    [("RGBA", ".png"), ("LA", ".png"), ("P", ".png"), ("L", ".png"), ("CMYK", ".jpg")],
)
def test_preprocess_converts_unusual_modes_to_rgb(tmp_path, mode, suffix):
    path = tmp_path / f"mode_{mode}{suffix}"
    make_image(mode=mode).save(path)

    processed = preprocess_image(path)

    assert processed.mode == "RGB"
    assert processed.size == (TARGET, TARGET)


def test_preprocess_accepts_a_string_path(image_path):
    processed = preprocess_image(str(image_path))

    assert processed.size == (TARGET, TARGET)


# --------------------------------------------------------------------------- #
# image_to_tensor
# --------------------------------------------------------------------------- #


def test_image_to_tensor_shape_and_dtype(image_path):
    torch = pytest.importorskip("torch")

    tensor = image_to_tensor(preprocess_image(image_path))

    assert tensor.shape == (1, 3, TARGET, TARGET)
    assert tensor.dtype == torch.float32


def test_image_to_tensor_scales_pixels_into_zero_to_one(image_path):
    pytest.importorskip("torch")

    tensor = image_to_tensor(preprocess_image(image_path))

    assert float(tensor.min()) >= 0.0
    assert float(tensor.max()) <= 1.0


def test_image_to_tensor_keeps_channels_in_rgb_order(tmp_path):
    torch = pytest.importorskip("torch")

    path = tmp_path / "red.png"
    Image.new("RGB", (64, 64), (255, 0, 0)).save(path)

    tensor = image_to_tensor(preprocess_image(path))

    assert float(tensor[0, 0].mean()) == pytest.approx(1.0, abs=1e-3)
    assert float(tensor[0, 1].mean()) == pytest.approx(0.0, abs=1e-3)
    assert float(tensor[0, 2].mean()) == pytest.approx(0.0, abs=1e-3)


def test_image_to_tensor_preserves_the_grey_letterbox_value(wide_image_path):
    pytest.importorskip("torch")

    tensor = image_to_tensor(preprocess_image(wide_image_path))

    expected = 127 / 255.0
    assert float(tensor[0, :, 2, TARGET // 2].mean()) == pytest.approx(expected, abs=1e-3)
