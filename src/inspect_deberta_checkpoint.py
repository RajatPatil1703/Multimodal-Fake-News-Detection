from pathlib import Path
import torch


# ============================================================
# CHECKPOINT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "models"
    / "english_verification"
    / "classifier"
    / "best_model.pth"
)


# ============================================================
# INSPECT CHECKPOINT
# ============================================================

def main():

    print("=" * 60)
    print("       DEBERTA CHECKPOINT INSPECTION")
    print("=" * 60)

    if not CHECKPOINT_PATH.exists():

        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    print("\nCheckpoint found:")
    print(CHECKPOINT_PATH)

    print("\nLoading checkpoint on CPU...")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True
    )

    print("\nCheckpoint loaded successfully.")

    if isinstance(checkpoint, dict):

        print("\nTop-level keys:")

        for key, value in checkpoint.items():

            print(f"\nKey: {key}")

            if isinstance(value, dict):

                print("Type: Dictionary")
                print("Number of entries:", len(value))

                tensor_count = 0

                for name, tensor in value.items():

                    if isinstance(tensor, torch.Tensor):

                        tensor_count += 1

                        print(
                            f"  {name}: "
                            f"shape={tuple(tensor.shape)}, "
                            f"dtype={tensor.dtype}"
                        )

                    elif tensor_count < 3:

                        print(
                            f"  {name}: {type(tensor).__name__}"
                        )

                print("Tensor count:", tensor_count)

            elif isinstance(value, torch.Tensor):

                print("Type: Tensor")
                print("Shape:", tuple(value.shape))
                print("Dtype:", value.dtype)

            else:

                print("Type:", type(value).__name__)
                print("Value:", str(value)[:200])

    else:

        print("\nCheckpoint type:", type(checkpoint).__name__)

    print("\n" + "=" * 60)
    print("       INSPECTION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()