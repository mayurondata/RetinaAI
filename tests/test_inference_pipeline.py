"""Exercise the shared inference pipeline with controlled synthetic logits."""
import numpy as np
import pytest
import torch

from retinaai import core


class ControlledSegmentationModel(torch.nn.Module):
    """No learned weights; produces predetermined two-channel logits."""

    def __init__(self, scenario):
        super().__init__()
        self.scenario = scenario
        self.anchor = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

    def forward(self, tensor):
        assert tuple(tensor.shape) == (1, 3, 512, 512)
        logits = tensor.new_full((1, 2, 512, 512), -12.0)
        if self.scenario == "boundary":
            logits[:, 0, :300, 100:300] = 12.0
        else:
            logits[:, 0, 100:300, 100:300] = 12.0
        if self.scenario != "empty_cup":
            logits[:, 1, 150:250, 150:250] = 12.0
        return logits


@pytest.fixture
def synthetic_image(monkeypatch):
    image = np.zeros((512, 512, 3), dtype=np.uint8)
    image[:, 256:] = 160

    def controlled_preprocess(image_bgr):
        # Isolate inference and postprocessing from ONH localization.
        metadata = {
            "center_x": 256, "center_y": 256,
            "crop_x1": 0, "crop_y1": 0,
            "crop_size": 512, "output_size": 512,
            "original_height": 512, "original_width": 512,
        }
        return image_bgr.copy(), metadata

    monkeypatch.setattr(core, "preprocess_image", controlled_preprocess)
    return image


@pytest.mark.parametrize("threshold", [0.69, None])
def test_controlled_valid_prediction(synthetic_image, threshold):
    analyzer = core.RetinaAnalyzer(
        model=ControlledSegmentationModel("valid"),
        cdr_threshold=threshold,
        model_name="Synthetic model",
    )
    result = analyzer.predict(synthetic_image)
    assert result["status"] == "success"
    assert result["model"] == "Synthetic model"
    assert result["vertical_cdr"] == pytest.approx(0.5)
    assert result["horizontal_cdr"] == pytest.approx(0.5)
    assert result["area_ratio"] == pytest.approx(0.25)
    assert result["od_mask"].shape == (512, 512)
    assert result["oc_mask"].shape == (512, 512)
    assert result["overlay"].shape == synthetic_image.shape
    assert result["od_mask"].sum() == 40_000
    assert result["oc_mask"].sum() == 10_000
    assert not np.any((result["oc_mask"] > 0) & (result["od_mask"] == 0))
    assert result["cdr_threshold"] == threshold
    if threshold is None:
        assert result["threshold_exceeded"] is None
    else:
        assert result["threshold_exceeded"] is False
    assert result["warnings"] == []


@pytest.mark.parametrize("scenario, warning", [
    ("empty_cup", "Empty segmentation mask."),
    ("boundary", "Segmentation touches ROI boundary."),
])
def test_controlled_invalid_prediction_requires_review(synthetic_image, scenario, warning):
    analyzer = core.RetinaAnalyzer(
        model=ControlledSegmentationModel(scenario),
        cdr_threshold=0.69,
        model_name="Synthetic model",
    )
    result = analyzer.predict(synthetic_image)
    assert result["status"] == "needs_review"
    assert result["vertical_cdr"] is None
    assert result["horizontal_cdr"] is None
    assert result["area_ratio"] is None
    assert result["threshold_exceeded"] is None
    assert warning in result["warnings"]
