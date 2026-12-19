
"""RetinaAI generalized multi-model inference loader."""

import json
import hashlib
from pathlib import Path

import torch
import segmentation_models_pytorch as smp

from .core import RetinaAnalyzer
from .architectures import UNet, AttentionUNet


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"

with Path(__file__).with_name("settings.json").open(
    encoding="utf-8-sig"
) as f:
    SETTINGS = json.load(f)

FROZEN_CONFIG = SETTINGS["frozen_config"]

DEFAULT_MODEL = "MobileNetV2 U-Net"


# ============================================================
# MODEL REGISTRY
# ============================================================

MODEL_REGISTRY = {
    "Vanilla U-Net": {
        "filename": "vanilla_unet.pth",
        "architecture": None,
        "parameters": 7_763_074,
        "epoch": 88,
    },

    "MobileNetV2 U-Net": {
        "filename": "mobilenetv2_unet.pth",
        "architecture": "MobileNetV2_UNet",
        "parameters": 4_135_202,
        "epoch": 40,
    },

    "ResNet34 U-Net": {
        "filename": "resnet34_unet.pth",
        "architecture": "ResNet34_UNet",
        "parameters": 22_569_314,
        "epoch": 27,
    },

    "Attention U-Net": {
        "filename": "attention_unet.pth",
        "architecture": "Attention_UNet",
        "parameters": 7_850_838,
        "epoch": 76,
    },
}


# ============================================================
# MODEL DISCOVERY
# ============================================================

def get_available_models():
    """Return models whose checkpoint files exist locally."""

    return [
        name
        for name, config in MODEL_REGISTRY.items()
        if (MODELS_DIR / config["filename"]).is_file()
    ]


def get_model_info(model_name=DEFAULT_MODEL):
    """Return registered model metadata."""

    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model_name}")

    info = MODEL_REGISTRY[model_name].copy()

    path = MODELS_DIR / info["filename"]

    info["name"] = model_name
    info["checkpoint_path"] = str(path)
    info["available"] = path.is_file()

    info["size_mib"] = (
        path.stat().st_size / (1024 ** 2)
        if path.is_file()
        else None
    )

    return info


# ============================================================
# CHECKPOINT INTEGRITY
# ============================================================

def sha256_file(path):
    """Calculate SHA-256 without loading the entire file."""

    sha = hashlib.sha256()

    with Path(path).open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            sha.update(chunk)

    return sha.hexdigest()


def verify_checkpoint_integrity(path, model_name):

    expected_hash = FROZEN_CONFIG[
        "checkpoint_hashes"
    ][model_name]

    actual_hash = sha256_file(path)

    if actual_hash.lower() != expected_hash.lower():
        raise RuntimeError(
            f"Checkpoint integrity verification failed "
            f"for {model_name}."
        )


# ============================================================
# PREPROCESSING VERIFICATION
# ============================================================

def verify_preprocessing(checkpoint):

    expected_metadata = {
        "image_size": FROZEN_CONFIG["image_size"],
        "threshold": FROZEN_CONFIG["threshold"],
        "mean": tuple(
            FROZEN_CONFIG["normalization_mean"]
        ),
        "std": tuple(
            FROZEN_CONFIG["normalization_std"]
        ),
    }

    for field, expected in expected_metadata.items():

        actual = checkpoint[field]

        if field in ("mean", "std"):
            actual = tuple(actual)

        if actual != expected:
            raise RuntimeError(
                f"Preprocessing mismatch for {field}: "
                f"{actual} != {expected}"
            )


# ============================================================
# ARCHITECTURE RECONSTRUCTION
# ============================================================

def build_model(model_name, checkpoint):

    if model_name == "Vanilla U-Net":

        return UNet(
            in_channels=3,
            out_channels=2,
            features=checkpoint["features"]
        )

    if model_name == "Attention U-Net":

        return AttentionUNet(
            **checkpoint["model_config"]
        )

    if model_name in (
        "MobileNetV2 U-Net",
        "ResNet34 U-Net"
    ):

        if checkpoint.get("smp_version") != smp.__version__:
            raise RuntimeError(
                "Segmentation Models PyTorch version mismatch."
            )

        config = checkpoint["model_config"].copy()

        # Prevent unnecessary pretrained weight downloads.
        config["encoder_weights"] = None

        return smp.Unet(**config)

    raise ValueError(
        f"Unsupported architecture: {model_name}"
    )


# ============================================================
# GENERALIZED MODEL LOADER
# ============================================================

def load_model(
    checkpoint_path=None,
    device="cpu",
    model_name=DEFAULT_MODEL
):
    """
    Load a verified RetinaAI segmentation model.

    Existing V1 calls remain supported:
        load_model(checkpoint_path, device)

    V2 model selection:
        load_model(model_name="ResNet34 U-Net")
    """

    if model_name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model: {model_name}"
        )

    model_info = MODEL_REGISTRY[model_name]

    if checkpoint_path is None:
        checkpoint_path = (
            MODELS_DIR / model_info["filename"]
        )

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint missing: {checkpoint_path}"
        )

    device = torch.device(device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    # Verify checkpoint hash before deserialization.
    verify_checkpoint_integrity(
        checkpoint_path,
        model_name
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    # Verify architecture metadata.
    expected_architecture = model_info["architecture"]

    if expected_architecture is not None:

        if checkpoint.get("architecture") != expected_architecture:
            raise RuntimeError(
                f"Incorrect architecture for {model_name}."
            )

    # Verify frozen checkpoint epoch.
    if checkpoint["epoch"] != model_info["epoch"]:
        raise RuntimeError(
            f"Unexpected checkpoint epoch for {model_name}."
        )

    # Verify preprocessing configuration.
    verify_preprocessing(checkpoint)

    # Reconstruct architecture.
    model = build_model(
        model_name,
        checkpoint
    )

    # Strictly restore trained weights.
    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    # Verify parameter count.
    total_parameters = sum(
        p.numel() for p in model.parameters()
    )

    if total_parameters != model_info["parameters"]:
        raise RuntimeError(
            f"Unexpected parameter count for {model_name}: "
            f"{total_parameters:,}"
        )

    # Prepare frozen inference model.
    model = model.to(device).float()

    model.eval()
    model.requires_grad_(False)

    return model


# ============================================================
# ANALYZER FACTORY
# ============================================================


def create_analyzer(
    checkpoint_path=None,
    device="cpu",
    model_name=DEFAULT_MODEL
):
    """Create a RetinaAI analyzer for any registered model."""

    model = load_model(
        checkpoint_path=checkpoint_path,
        device=device,
        model_name=model_name
    )

    # Use the calibrated experimental CDR threshold
    # only for the original MobileNetV2 model.
    cdr_threshold = (
        SETTINGS["cdr_threshold"]
        if model_name == DEFAULT_MODEL
        else None
    )

    return RetinaAnalyzer(
        model=model,
        cdr_threshold=cdr_threshold,
        model_name=model_name
    )
