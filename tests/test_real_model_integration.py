"""Opt-in real-model regression checks; no files are uploaded or generated."""
from pathlib import Path

import numpy as np
import pytest
import torch

from retinaai.model_loader import (
    DEFAULT_MODEL, MODEL_REGISTRY, MODELS_DIR, SETTINGS, create_analyzer,
)
from retinaai.quality_checks import decode_image

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[1]
DEMO_PATH = ROOT / "assets" / "demo_fundus.png"

# Experimental predictions recorded on 2026-12-19 for this exact demo image.
# These are regression baselines, not ground-truth or clinical measurements.
BASELINES = {
    "Vanilla U-Net": (0.6392961876832844, 0.6890243902439024, 0.4329026680435148),
    "MobileNetV2 U-Net": (0.7312138728323699, 0.759375, 0.5412502769453222),
    "ResNet34 U-Net": (0.7159763313609467, 0.7064220183486238, 0.5094599202756253),
    "Attention U-Net": (0.6492753623188405, 0.7046153846153846, 0.452810442144873),
}
REGRESSION_TOLERANCE = 0.005  # Absolute engineering tolerance for numeric drift.


@pytest.fixture(scope="module")
def demo_image():
    if not DEMO_PATH.is_file():
        pytest.skip("Local authorized demo image is unavailable.")
    return decode_image(DEMO_PATH.read_bytes())


@pytest.fixture(scope="module", autouse=True)
def cpu_thread_limit():
    old_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        yield
    finally:
        torch.set_num_threads(old_threads)


@pytest.mark.parametrize("model_name, expected", BASELINES.items())
def test_trained_model_demo_regression(model_name, expected, demo_image):
    checkpoint = MODELS_DIR / MODEL_REGISTRY[model_name]["filename"]
    if not checkpoint.is_file():
        pytest.skip(f"Local checkpoint unavailable: {model_name}")

    # Factory also verifies frozen hash, architecture, metadata, and parameters.
    analyzer = create_analyzer(model_name=model_name, device="cpu")
    assert not analyzer.model.training
    assert not any(p.requires_grad for p in analyzer.model.parameters())
    result = analyzer.predict(demo_image.copy())

    assert result["model"] == model_name
    assert result["status"] == "success"
    assert result["research_only"] is True
    assert result["warnings"] == []

    for key in ("od_mask", "oc_mask"):
        mask = result[key]
        assert mask.shape == demo_image.shape[:2]
        assert np.isin(mask, [0, 1]).all()
        assert mask.any()

    for key in ("roi_od", "roi_oc"):
        assert result[key].shape == (512, 512)
        assert np.isin(result[key], [0, 1]).all()

    assert result["overlay"].shape == demo_image.shape
    assert not np.any((result["oc_mask"] > 0) & (result["od_mask"] == 0))

    for key, expected_value in zip(
        ("vertical_cdr", "horizontal_cdr", "area_ratio"), expected
    ):
        value = result[key]
        assert value is not None and np.isfinite(value)
        assert 0 <= value <= 1
        assert value == pytest.approx(expected_value, abs=REGRESSION_TOLERANCE)

    if model_name == DEFAULT_MODEL:
        assert result["cdr_threshold"] == SETTINGS["cdr_threshold"]
        assert result["threshold_exceeded"] is True
    else:
        assert result["cdr_threshold"] is None
        assert result["threshold_exceeded"] is None

    assert np.isfinite(result["processing_time_ms"])
    assert result["processing_time_ms"] >= 0
