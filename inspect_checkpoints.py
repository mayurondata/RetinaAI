
import torch
from pathlib import Path
from pprint import pprint

MODEL_DIR = Path("models")

print("=" * 70)
print("RETINAAI - CHECKPOINT INSPECTION")
print("=" * 70)

for checkpoint_path in sorted(MODEL_DIR.glob("*.pth")):

    print("\n" + "=" * 70)
    print("FILE:", checkpoint_path.name)
    print("=" * 70)

    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        print("\nCheckpoint keys:")
        pprint(list(checkpoint.keys()))

        print("\nArchitecture:")
        pprint(checkpoint.get("architecture", "Not recorded"))

        print("\nModel configuration:")
        pprint(checkpoint.get("model_config", "Not recorded"))

        print("\nCheckpoint epoch:")
        pprint(checkpoint.get("epoch", "Not recorded"))

        print("\nOther metadata:")

        for key, value in checkpoint.items():

            if key == "model_state_dict":
                continue

            if isinstance(
                value,
                (str, int, float, bool, type(None))
            ):
                print(f"{key}: {value}")

        state_dict = checkpoint.get("model_state_dict")

        if state_dict is not None:

            print("\nState dictionary entries:", len(state_dict))

            print("\nFirst 20 tensor names and shapes:")

            for name, tensor in list(state_dict.items())[:20]:

                print(f"{name}: {tuple(tensor.shape)}")

            print("\nLast 10 tensor names and shapes:")

            for name, tensor in list(state_dict.items())[-10:]:

                print(f"{name}: {tuple(tensor.shape)}")

        print("\nSUCCESS: Checkpoint inspected.")

    except Exception as error:

        print("\nERROR:", error)

print("\n" + "=" * 70)
print("CHECKPOINT INSPECTION COMPLETED")
print("=" * 70)
