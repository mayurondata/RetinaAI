"""Deterministic tests for segmentation postprocessing and geometry."""
import numpy as np
import pytest

from retinaai.core import (
    RetinaAnalyzer,
    calculate_cdr,
    crop_and_pad,
    largest_connected_component,
    postprocess_masks,
    restore_original_mask,
    touches_boundary,
)


def test_cdr_known_rectangles():
    od = np.zeros((24, 24), dtype=np.uint8)
    oc = np.zeros_like(od)
    od[4:16, 3:19] = 1  # 12 x 16
    oc[7:13, 7:15] = 1  # 6 x 8
    result = calculate_cdr(od, oc)
    assert result["vertical_cdr"] == pytest.approx(0.5)
    assert result["horizontal_cdr"] == pytest.approx(0.5)
    assert result["area_ratio"] == pytest.approx(0.25)


def test_cdr_accepts_255_encoded_masks():
    od = np.zeros((12, 12), dtype=np.uint8)
    oc = np.zeros_like(od)
    od[2:10, 2:10] = 255
    oc[4:8, 4:8] = 255
    assert calculate_cdr(od, oc)["area_ratio"] == pytest.approx(0.25)


@pytest.mark.parametrize("empty", ["od", "oc", "both"])
def test_cdr_empty_mask_returns_nan(empty):
    od = np.ones((8, 8), dtype=np.uint8)
    oc = np.ones_like(od)
    if empty in ("od", "both"):
        od[:] = 0
    if empty in ("oc", "both"):
        oc[:] = 0
    result = calculate_cdr(od, oc)
    assert all(np.isnan(value) for value in result.values())


def test_largest_component_removes_isolated_noise():
    mask = np.zeros((12, 12), dtype=np.uint8)
    mask[3:8, 3:8] = 255
    mask[0, 0] = 255
    result = largest_connected_component(mask)
    assert result.dtype == np.uint8
    assert set(np.unique(result)) == {0, 1}
    assert result.sum() == 25
    assert result[0, 0] == 0


def test_largest_component_empty_mask():
    mask = np.zeros((8, 8), dtype=np.uint8)
    np.testing.assert_array_equal(largest_connected_component(mask), mask)


def test_postprocessing_enforces_cup_containment():
    od = np.zeros((16, 16), dtype=np.uint8)
    oc = np.zeros_like(od)
    od[3:13, 3:13] = 1
    od[0, 0] = 1  # disconnected noise
    oc[6:15, 6:15] = 1  # extends outside the disc
    od_clean, oc_clean = postprocess_masks(od, oc)
    assert od_clean.sum() == 100
    assert oc_clean.sum() == 49
    assert not np.any((oc_clean > 0) & (od_clean == 0))
    assert od_clean[0, 0] == 0


@pytest.mark.parametrize("row,col", [(0, 4), (7, 4), (4, 0), (4, 7)])
def test_boundary_touch_detects_each_edge(row, col):
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[row, col] = 1
    assert touches_boundary(mask) is True


def test_interior_mask_does_not_touch_boundary():
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[2:6, 2:6] = 1
    assert touches_boundary(mask) is False


def test_crop_preserves_intended_geometry_at_border():
    image = np.full((6, 6, 3), 123, dtype=np.uint8)
    crop, x1, y1 = crop_and_pad(image, cx=1, cy=1, size=4)
    assert crop.shape == (4, 4, 3)
    assert (x1, y1) == (-1, -1)
    assert np.all(crop[0, :, :] == 0)
    assert np.all(crop[:, 0, :] == 0)
    assert np.all(crop[1:, 1:, :] == 123)


def test_restore_mask_interior():
    mask = np.ones((4, 4), dtype=np.uint8)
    metadata = {
        "crop_size": 4, "crop_x1": 2, "crop_y1": 1,
        "original_height": 8, "original_width": 8,
    }
    expected = np.zeros((8, 8), dtype=np.uint8)
    expected[1:5, 2:6] = 1
    np.testing.assert_array_equal(restore_original_mask(mask, metadata), expected)


def test_restore_mask_removes_padding():
    mask = np.ones((4, 4), dtype=np.uint8)
    metadata = {
        "crop_size": 4, "crop_x1": -1, "crop_y1": -1,
        "original_height": 6, "original_width": 6,
    }
    expected = np.zeros((6, 6), dtype=np.uint8)
    expected[:3, :3] = 1
    np.testing.assert_array_equal(restore_original_mask(mask, metadata), expected)


def test_analyzer_accepts_structurally_valid_image():
    image = np.zeros((256, 256, 3), dtype=np.uint8)
    image[:, 128:] = 200
    assert RetinaAnalyzer.validate_image(image) is True


@pytest.mark.parametrize(
    "image, message",
    [
        (None, "could not be loaded"),
        ("invalid", "NumPy array"),
        (np.zeros((256, 256), dtype=np.uint8), "three-channel"),
        (np.zeros((256, 256, 3), dtype=np.float32), "8-bit"),
        (np.zeros((64, 64, 3), dtype=np.uint8), "resolution"),
        (np.zeros((256, 256, 3), dtype=np.uint8), "blank"),
    ],
)
def test_analyzer_rejects_invalid_image(image, message):
    with pytest.raises(ValueError, match=message):
        RetinaAnalyzer.validate_image(image)
