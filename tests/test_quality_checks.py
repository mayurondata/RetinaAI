"""Image upload checks with synthetic, non-patient images."""
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from retinaai import quality_checks


def encode(array, fmt="PNG"):
    buffer = BytesIO()
    Image.fromarray(array).save(buffer, format=fmt)
    return buffer.getvalue()


@pytest.fixture
def rgb_image():
    array = np.zeros((256, 256, 3), dtype=np.uint8)
    array[:, :128] = (255, 0, 0)
    array[:, 128:] = (0, 255, 0)
    return array


def test_decode_png_returns_bgr(rgb_image):
    decoded = quality_checks.decode_image(encode(rgb_image))
    assert decoded.shape == (256, 256, 3)
    assert decoded.dtype == np.uint8
    np.testing.assert_array_equal(decoded, rgb_image[:, :, ::-1])


def test_decode_jpeg_returns_color_image(rgb_image):
    decoded = quality_checks.decode_image(encode(rgb_image, "JPEG"))
    assert decoded.shape == (256, 256, 3)
    assert decoded.dtype == np.uint8
    assert decoded.std() > 2


@pytest.mark.parametrize(
    "data, message",
    [(b"", "Empty image"), (b"not an image", "Unable to decode")],
)
def test_decode_rejects_invalid_bytes(data, message):
    with pytest.raises(ValueError, match=message):
        quality_checks.decode_image(data)


def test_decode_rejects_unsupported_format(rgb_image):
    with pytest.raises(ValueError, match="JPEG and PNG"):
        quality_checks.decode_image(encode(rgb_image, "BMP"))


def test_decode_rejects_grayscale():
    image = np.zeros((256, 256), dtype=np.uint8)
    with pytest.raises(ValueError, match="RGB color"):
        quality_checks.decode_image(encode(image))


def test_decode_rejects_small_resolution():
    image = np.zeros((128, 128, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="resolution"):
        quality_checks.decode_image(encode(image))


def test_decode_rejects_blank_image():
    image = np.zeros((256, 256, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="blank"):
        quality_checks.decode_image(encode(image))


def test_decode_rejects_oversized_file(monkeypatch, rgb_image):
    data = encode(rgb_image)
    monkeypatch.setattr(quality_checks, "MAX_FILE_BYTES", len(data) - 1)
    with pytest.raises(ValueError, match="limit"):
        quality_checks.decode_image(data)


def test_decode_rejects_excessive_pixel_count(monkeypatch, rgb_image):
    monkeypatch.setattr(quality_checks, "MAX_PIXELS", 256 * 256 - 1)
    with pytest.raises(ValueError, match="dimensions"):
        quality_checks.decode_image(encode(rgb_image))
