"""Read-only CPU checkpoint verification for RetinaAI V1."""
import gc
import hashlib
import json
import sys
from pathlib import Path

import torch
import segmentation_models_pytorch as smp

from retinaai.architectures import UNet, AttentionUNet

ROOT = Path(__file__).resolve().parent

# Parameter counts from the original notebook's four-model comparison.
MODELS = [
    ("Vanilla U-Net", "vanilla_unet.pth", None, 7_763_074),
    ("MobileNetV2 U-Net", "mobilenetv2_unet.pth", "MobileNetV2_UNet", 4_135_202),
    ("ResNet34 U-Net", "resnet34_unet.pth", "ResNet34_UNet", 22_569_314),
    ("Attention U-Net", "attention_unet.pth", "Attention_UNet", 7_850_838),
]


def sha256_file(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def verify_model(name, filename, architecture, expected_parameters, frozen):
    path = ROOT / "models" / filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {path}")

    expected_hash = frozen["checkpoint_hashes"].get(name)
    if not expected_hash:
        raise RuntimeError(f"No frozen SHA-256 hash recorded for {name}.")
    actual_hash = sha256_file(path)
    if actual_hash.lower() != expected_hash.lower():
        raise RuntimeError(
            f"SHA-256 mismatch for {name}.\n"
            f"  Expected: {expected_hash}\n  Actual:   {actual_hash}\n"
            "  Do not replace the frozen hash until provenance is reconciled."
        )
    print("  SHA-256: PASS")

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if architecture is not None and checkpoint.get("architecture") != architecture:
        raise RuntimeError(f"Unexpected architecture: {checkpoint.get('architecture')}")

    for field, expected in [
        ("image_size", frozen["image_size"]),
        ("threshold", frozen["threshold"]),
        ("mean", tuple(frozen["normalization_mean"])),
        ("std", tuple(frozen["normalization_std"])),
    ]:
        actual = checkpoint[field]
        if field in ("mean", "std"):
            actual = tuple(actual)
        if actual != expected:
            raise RuntimeError(f"Preprocessing mismatch for {field}: {actual} != {expected}")
    print("  Frozen preprocessing metadata: PASS")

    if name == "Vanilla U-Net":
        model = UNet(in_channels=3, out_channels=2, features=checkpoint["features"])
    elif name == "Attention U-Net":
        model = AttentionUNet(**checkpoint["model_config"])
    else:
        if checkpoint.get("smp_version") != smp.__version__:
            raise RuntimeError(
                f"SMP version mismatch: checkpoint={checkpoint.get('smp_version')}, "
                f"installed={smp.__version__}"
            )
        config = checkpoint["model_config"].copy()
        config["encoder_weights"] = None  # Never download pretrained weights.
        model = smp.Unet(**config)

    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    print("  Strict state_dict loading: PASS")
    model.cpu().float().eval()
    model.requires_grad_(False)

    parameters = sum(p.numel() for p in model.parameters())
    if parameters != expected_parameters:
        raise RuntimeError(f"Parameter count mismatch: {parameters:,} != {expected_parameters:,}")
    print(f"  Parameters: {parameters:,} (PASS)")
    print(f"  Checkpoint epoch: {checkpoint['epoch']}")
    print(f"  Recorded best Dice: {checkpoint['best_dice']:.6f}")

    size = frozen["image_size"]
    with torch.inference_mode():
        logits = model(torch.zeros(1, 3, size, size, dtype=torch.float32))
        if tuple(logits.shape) != (1, 2, size, size):
            raise RuntimeError(f"Unexpected output shape: {tuple(logits.shape)}")
        if not torch.isfinite(logits).all().item():
            raise RuntimeError("Non-finite logits.")
    print(f"  CPU forward pass: {tuple(logits.shape)} (PASS)")
    print("  RESULT: PASS")


def main():
    print("RETINAAI - FOUR-MODEL CHECKPOINT VERIFICATION")
    print(f"PyTorch: {torch.__version__} | SMP: {smp.__version__}")
    torch.set_num_threads(2)
    with (ROOT / "retinaai" / "settings.json").open(encoding="utf-8-sig") as f:
        frozen = json.load(f)["frozen_config"]

    passed = 0
    for arguments in MODELS:
        print("\n" + "=" * 64)
        print(arguments[0])
        try:
            verify_model(*arguments, frozen)
            passed += 1
        except Exception as exc:
            print(f"  RESULT: FAIL - {type(exc).__name__}: {exc}")
        finally:
            gc.collect()

    print("\n" + "=" * 64)
    print(f"VERIFICATION SUMMARY: {passed}/{len(MODELS)} models passed.")
    print("This verifies checkpoint compatibility, not segmentation quality.")
    return 0 if passed == len(MODELS) else 1


if __name__ == "__main__":
    sys.exit(main())
