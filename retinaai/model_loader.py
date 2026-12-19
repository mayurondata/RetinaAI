
import json
import hashlib

from pathlib import Path

import torch
import segmentation_models_pytorch as smp

from .core import RetinaAnalyzer


with open(
    Path(__file__).with_name("settings.json")
) as f:

    SETTINGS = json.load(f)


def load_model(checkpoint_path, device="cpu"):

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.is_file():

        raise FileNotFoundError(
            f"Checkpoint missing: {checkpoint_path}"
        )

    # Verify model integrity
    expected_hash = SETTINGS[
        "frozen_config"
    ]["checkpoint_hashes"][
        "MobileNetV2 U-Net"
    ]

    actual_hash = hashlib.sha256(
        checkpoint_path.read_bytes()
    ).hexdigest()

    if actual_hash != expected_hash:

        raise RuntimeError(
            "Checkpoint integrity verification failed."
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    if checkpoint["architecture"] != "MobileNetV2_UNet":

        raise RuntimeError(
            "Incorrect model architecture."
        )

    config = checkpoint["model_config"].copy()

    config["encoder_weights"] = None

    model = smp.Unet(**config)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model = model.to(device)

    model.eval()
    model.requires_grad_(False)

    total_parameters = sum(
        p.numel() for p in model.parameters()
    )

    if total_parameters != SETTINGS["expected_parameters"]:

        raise RuntimeError(
            "Unexpected parameter count."
        )

    return model


def create_analyzer(checkpoint_path, device="cpu"):

    model = load_model(
        checkpoint_path,
        device=device
    )

    return RetinaAnalyzer(
        model=model,
        cdr_threshold=SETTINGS["cdr_threshold"]
    )
