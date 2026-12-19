
import gc
import torch

from retinaai.model_loader import (
    MODEL_REGISTRY,
    get_available_models,
    get_model_info,
    load_model,
    DEFAULT_MODEL,
    MODELS_DIR,
)

torch.set_num_threads(2)

print("=" * 65)
print("RETINAAI - GENERALIZED MODEL LOADER TEST")
print("=" * 65)

available_models = get_available_models()

print("\nAvailable models:", len(available_models))

passed = 0

for model_name in MODEL_REGISTRY:

    print("\n" + "=" * 65)
    print("MODEL:", model_name)

    model = None
    logits = None

    try:

        info = get_model_info(model_name)

        model = load_model(
            model_name=model_name,
            device="cpu"
        )

        parameters = sum(
            p.numel() for p in model.parameters()
        )

        print(f"Parameters: {parameters:,}")
        print(f"Checkpoint epoch: {info['epoch']}")
        print(f"Checkpoint size: {info['size_mib']:.2f} MiB")
        print(f"Training mode: {model.training}")

        assert not model.training

        assert not any(
            p.requires_grad for p in model.parameters()
        )

        dummy_input = torch.zeros(
            1, 3, 512, 512
        )

        with torch.inference_mode():

            logits = model(dummy_input)

        assert logits.shape == (1, 2, 512, 512)

        assert torch.isfinite(logits).all().item()

        print("Output shape:", tuple(logits.shape))
        print("Finite outputs: PASS")
        print("Frozen parameters: PASS")
        print("RESULT: PASS")

        passed += 1

    except Exception as e:

        print("RESULT: FAIL")
        print(type(e).__name__, str(e))

    finally:

        del model, logits
        gc.collect()


# Verify compatibility with the original V1 calling convention.

print("\n" + "=" * 65)
print("V1 BACKWARD COMPATIBILITY TEST")

legacy_passed = False

try:

    model = load_model(
        MODELS_DIR / "mobilenetv2_unet.pth",
        "cpu"
    )

    assert sum(
        p.numel() for p in model.parameters()
    ) == MODEL_REGISTRY[DEFAULT_MODEL]["parameters"]

    print("Legacy model loader call: PASS")

    legacy_passed = True

    del model
    gc.collect()

except Exception as e:

    print("Legacy model loader call: FAIL")
    print(str(e))


print("\n" + "=" * 65)
print("FINAL SUMMARY")
print("=" * 65)

print(
    f"Models passed: {passed}/{len(MODEL_REGISTRY)}"
)

print(
    "Backward compatibility:",
    "PASS" if legacy_passed else "FAIL"
)

if passed == len(MODEL_REGISTRY) and legacy_passed:

    print("SUCCESS: Generalized model loader verified.")

else:

    raise SystemExit(1)
