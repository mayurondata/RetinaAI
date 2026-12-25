"""Model loader checks without deserializing trained checkpoints."""
import hashlib

import pytest
import torch

from retinaai import model_loader as loader


EXPECTED = {
    "Vanilla U-Net": 7_763_074,
    "MobileNetV2 U-Net": 4_135_202,
    "ResNet34 U-Net": 22_569_314,
    "Attention U-Net": 7_850_838,
}


def test_model_registry():
    assert loader.DEFAULT_MODEL == "MobileNetV2 U-Net"
    assert set(loader.MODEL_REGISTRY) == set(EXPECTED)
    for name, parameters in EXPECTED.items():
        assert loader.MODEL_REGISTRY[name]["parameters"] == parameters


def test_discovery_only_returns_local_files(tmp_path, monkeypatch):
    monkeypatch.setattr(loader, "MODELS_DIR", tmp_path)
    assert loader.get_available_models() == []
    path = tmp_path / loader.MODEL_REGISTRY[loader.DEFAULT_MODEL]["filename"]
    path.write_bytes(b"placeholder")
    assert loader.get_available_models() == [loader.DEFAULT_MODEL]
    info = loader.get_model_info(loader.DEFAULT_MODEL)
    assert info["available"] is True
    assert info["size_mib"] == pytest.approx(len(b"placeholder") / 1024**2)


def test_unknown_model_rejected():
    with pytest.raises(ValueError, match="Unknown model"):
        loader.load_model(model_name="Not a RetinaAI model")


def test_missing_checkpoint_rejected(tmp_path):
    with pytest.raises(FileNotFoundError, match="Checkpoint missing"):
        loader.load_model(checkpoint_path=tmp_path / "missing.pth")


def test_sha256_file(tmp_path):
    data = b"synthetic integrity test"
    path = tmp_path / "test.pth"
    path.write_bytes(data)
    assert loader.sha256_file(path) == hashlib.sha256(data).hexdigest()


def test_hash_validated_before_torch_load(tmp_path, monkeypatch):
    path = tmp_path / "tampered.pth"
    path.write_bytes(b"not a trusted checkpoint")
    monkeypatch.setitem(
        loader.FROZEN_CONFIG["checkpoint_hashes"], loader.DEFAULT_MODEL,
        hashlib.sha256(b"expected bytes").hexdigest(),
    )
    def forbidden_load(*args, **kwargs):
        pytest.fail("torch.load must not be called for an unverified checkpoint")
    monkeypatch.setattr(loader.torch, "load", forbidden_load)
    with pytest.raises(RuntimeError, match="integrity verification failed"):
        loader.load_model(checkpoint_path=path)


@pytest.fixture
def valid_metadata():
    config = loader.FROZEN_CONFIG
    return {
        "image_size": config["image_size"],
        "threshold": config["threshold"],
        "mean": tuple(config["normalization_mean"]),
        "std": tuple(config["normalization_std"]),
    }


def test_frozen_metadata_accepted(valid_metadata):
    loader.verify_preprocessing(valid_metadata)


@pytest.mark.parametrize("field, value", [
    ("image_size", -1),
    ("threshold", -1),
    ("mean", (0, 0, 0)),
    ("std", (0, 0, 0)),
])
def test_mismatched_metadata_rejected(valid_metadata, field, value):
    valid_metadata[field] = value
    with pytest.raises(RuntimeError, match=f"Preprocessing mismatch for {field}"):
        loader.verify_preprocessing(valid_metadata)


@pytest.mark.parametrize("model_name", EXPECTED)
def test_analyzer_factory_threshold_and_model_identity(monkeypatch, model_name):
    # A tiny untrained module substitutes for the heavy segmentation network.
    dummy = torch.nn.Conv2d(3, 2, kernel_size=1)
    def fake_load_model(checkpoint_path=None, device="cpu", model_name=loader.DEFAULT_MODEL):
        return dummy
    monkeypatch.setattr(loader, "load_model", fake_load_model)
    analyzer = loader.create_analyzer(model_name=model_name)
    assert analyzer.model_name == model_name
    assert analyzer.model is dummy
    assert not analyzer.model.training
    if model_name == loader.DEFAULT_MODEL:
        assert analyzer.cdr_threshold == loader.SETTINGS["cdr_threshold"]
    else:
        assert analyzer.cdr_threshold is None
