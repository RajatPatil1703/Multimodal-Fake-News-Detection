from pathlib import Path

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


# ============================================================
# PATH CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_NAME = "cross-encoder/nli-deberta-v3-small"

SAVE_PATH = (
    PROJECT_ROOT
    / "models"
    / "english_verification"
    / "nli-deberta-v3-small"
)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 55)
    print("       NLI MODEL DOWNLOAD")
    print("=" * 55)

    SAVE_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nSelected model:", MODEL_NAME)

    print("\nDownloading NLI tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    print("\nDownloading NLI model...")

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME
    )

    print("\nSaving tokenizer locally...")

    tokenizer.save_pretrained(
        SAVE_PATH
    )

    print("\nSaving model locally...")

    model.save_pretrained(
        SAVE_PATH
    )

    print("\n" + "=" * 55)
    print("       NLI MODEL DOWNLOADED")
    print("=" * 55)

    print("\nLocal model path:")
    print(SAVE_PATH)

    print("\nModel configuration:")

    print(
        "Number of labels:",
        model.config.num_labels
    )

    print(
        "Label mapping:",
        model.config.id2label
    )

    print(
        "Maximum sequence length:",
        tokenizer.model_max_length
    )

    print("\nNLI model download and verification successful!")


if __name__ == "__main__":
    main()