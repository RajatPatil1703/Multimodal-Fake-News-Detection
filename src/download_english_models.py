# ============================================================
# DEBERTA-V3-BASE DOWNLOADER
# ENGLISH NEWS VERIFICATION SYSTEM
# ============================================================

from pathlib import Path
import torch

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, AutoModel


# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_NAME = "microsoft/deberta-v3-base"

MODEL_DIRECTORY = (
    PROJECT_ROOT
    / "models"
    / "english_verification"
    / "deberta-v3-base"
)


# ------------------------------------------------------------
# DOWNLOAD MODEL
# ------------------------------------------------------------

def download_model():

    print("\n========================================")
    print("     DEBERTA-V3-BASE MODEL DOWNLOAD")
    print("========================================")

    MODEL_DIRECTORY.mkdir(parents=True, exist_ok=True)

    print(f"\nModel: {MODEL_NAME}")
    print(f"Storage: {MODEL_DIRECTORY}")

    print("\nDownloading model files...")

    snapshot_download(
        repo_id=MODEL_NAME,
        local_dir=str(MODEL_DIRECTORY),
    )

    print("\nDownload completed successfully!")


# ------------------------------------------------------------
# VERIFY MODEL
# ------------------------------------------------------------

def verify_model():

    print("\n========================================")
    print("           MODEL VERIFICATION")
    print("========================================")

    print("\nLoading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_DIRECTORY),
        local_files_only=True,
    )

    print("Tokenizer loaded successfully!")

    print("\nLoading pretrained model...")

    model = AutoModel.from_pretrained(
        str(MODEL_DIRECTORY),
        local_files_only=True,
    )

    model.eval()

    print("Model loaded successfully!")

    sample_text = (
        "Scientists announce a major breakthrough "
        "in renewable energy technology."
    )

    inputs = tokenizer(
        sample_text,
        return_tensors="pt",
        truncation=True,
        max_length=128,
    )

    with torch.inference_mode():

        outputs = model(**inputs)

    print("\nInference verification successful!")

    print("Input text:", sample_text)
    print("Output shape:", tuple(outputs.last_hidden_state.shape))
    print("Hidden dimensions:", model.config.hidden_size)
    print("Model parameters:", f"{sum(p.numel() for p in model.parameters()):,}")

    print("\n========================================")
    print("     DEBERTA MODEL READY")
    print("========================================")


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------

if __name__ == "__main__":

    try:

        download_model()
        verify_model()

    except Exception as error:

        print("\nMODEL DOWNLOAD / VERIFICATION FAILED")
        print("Error:", error)

        raise