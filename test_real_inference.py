
"""RetinaAI four-model real-image inference test."""

import gc
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from retinaai.model_loader import (
    MODEL_REGISTRY,
    DEFAULT_MODEL,
    create_analyzer
)

from retinaai.quality_checks import decode_image


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

DEMO_PATH = ROOT / "assets" / "demo_fundus.png"

OUTPUT_DIR = ROOT / "inference_test_outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(2)


# ============================================================
# LOAD DEMO IMAGE
# ============================================================

if not DEMO_PATH.is_file():
    raise FileNotFoundError(
        f"Demo image not found: {DEMO_PATH}"
    )

image = decode_image(DEMO_PATH.read_bytes())

print("=" * 70)
print("RETINAAI - FOUR-MODEL REAL-IMAGE INFERENCE TEST")
print("=" * 70)

print("Input image:", DEMO_PATH.name)
print("Image shape:", image.shape)
print("Inference device: CPU")


# ============================================================
# TEST ALL FOUR MODELS
# ============================================================

results = []
passed = 0

for model_name, info in MODEL_REGISTRY.items():

    print("\n" + "=" * 70)
    print("MODEL:", model_name)
    print("=" * 70)

    analyzer = None
    result = None

    try:

        analyzer = create_analyzer(
            model_name=model_name,
            device="cpu"
        )

        result = analyzer.predict(image.copy())

        # Verify model identity.
        assert result["model"] == model_name

        # Verify original-resolution mask dimensions.
        assert result["od_mask"].shape == image.shape[:2]
        assert result["oc_mask"].shape == image.shape[:2]

        # Verify overlay dimensions.
        assert result["overlay"].shape == image.shape

        # Verify binary segmentation masks.
        assert np.isin(
            result["od_mask"], [0, 1]
        ).all()

        assert np.isin(
            result["oc_mask"], [0, 1]
        ).all()

        # Verify optic cup containment.
        od_mask = result["od_mask"] > 0
        oc_mask = result["oc_mask"] > 0

        assert not np.any(
            oc_mask & ~od_mask
        ), "Optic cup extends outside optic disc."

        # Verify model-specific threshold behavior.
        if model_name == DEFAULT_MODEL:

            assert result["cdr_threshold"] is not None

        else:

            assert result["cdr_threshold"] is None
            assert result["threshold_exceeded"] is None

        assert result["status"] in (
            "success", "needs_review"
        )

        if result["status"] == "success":

            for metric in (
                "vertical_cdr",
                "horizontal_cdr",
                "area_ratio"
            ):

                value = result[metric]

                assert value is not None
                assert np.isfinite(value)
                assert 0 <= value <= 1

        else:

            assert result["vertical_cdr"] is None
            assert result["horizontal_cdr"] is None
            assert result["area_ratio"] is None

        # Prepare research summary.
        summary = {
            "model": model_name,
            "parameters": info["parameters"],
            "status": result["status"],
            "vertical_cdr": result["vertical_cdr"],
            "horizontal_cdr": result["horizontal_cdr"],
            "area_ratio": result["area_ratio"],
            "cdr_threshold": result["cdr_threshold"],
            "threshold_exceeded": result[
                "threshold_exceeded"
            ],
            "processing_time_ms": result[
                "processing_time_ms"
            ],
            "warnings": result["warnings"],
            "research_only": True
        }

        # Save segmentation overlay and masks.
        stem = Path(info["filename"]).stem

        output_images = {
            "overlay": result["overlay"],
            "od_mask": od_mask.astype(np.uint8) * 255,
            "oc_mask": oc_mask.astype(np.uint8) * 255
        }

        for suffix, output_image in output_images.items():

            output_path = (
                OUTPUT_DIR / f"{stem}_{suffix}.png"
            )

            if not cv2.imwrite(
                str(output_path), output_image
            ):
                raise RuntimeError(
                    f"Could not save {output_path}"
                )

        # Ensure summary is JSON serializable.
        json.dumps(summary, allow_nan=False)

        results.append(summary)

        print("Status:", result["status"])
        print("Vertical CDR:", result["vertical_cdr"])
        print("Horizontal CDR:", result["horizontal_cdr"])
        print("Area ratio:", result["area_ratio"])
        print("CDR threshold:", result["cdr_threshold"])

        print(
            "Threshold exceeded:",
            result["threshold_exceeded"]
        )

        print(
            "Processing time:",
            f'{result["processing_time_ms"] / 1000:.3f} s'
        )

        print("Warnings:", result["warnings"])

        print("Model identity: PASS")
        print("Mask dimensions: PASS")
        print("Binary masks: PASS")
        print("Anatomical containment: PASS")
        print("Threshold behavior: PASS")
        print("RESULT: PASS")

        passed += 1

    except Exception as error:

        print("RESULT: FAIL")
        print(type(error).__name__, str(error))

        results.append({
            "model": model_name,
            "status": "error",
            "error": str(error)
        })

    finally:

        del analyzer, result
        gc.collect()


# ============================================================
# SAVE COMPARATIVE RESULTS
# ============================================================

report_path = OUTPUT_DIR / "model_comparison.json"

with report_path.open("w", encoding="utf-8") as f:

    json.dump(
        results,
        f,
        indent=4,
        allow_nan=False
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FINAL SUMMARY")
print("=" * 70)

print(f"Models passed: {passed}/{len(MODEL_REGISTRY)}")

print("Results saved to:", OUTPUT_DIR)

if passed == len(MODEL_REGISTRY):

    print("SUCCESS: All four inference pipelines executed.")

else:

    raise SystemExit(1)

print(
    "Note: This verifies inference functionality, "
    "not clinical or segmentation accuracy."
)
