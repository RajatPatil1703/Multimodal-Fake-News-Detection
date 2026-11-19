import argparse
from pathlib import Path
from functools import lru_cache

import torch
from PIL import Image
from torchvision import transforms

from device import DEVICE, USE_AMP
from model import FakeNewsModel
from tokenizer import TextTokenizer


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "expanded_model.pth"
TOKENIZER_PATH = MODEL_DIR / "expanded_tokenizer.pkl"

MAX_LENGTH = 40


# ==========================================
# LOAD AND CACHE MODEL
# ==========================================

@lru_cache(maxsize=1)
def load_model_and_tokenizer():
    """Load and cache the trained model and tokenizer."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not TOKENIZER_PATH.exists():
        raise FileNotFoundError(f"Tokenizer not found: {TOKENIZER_PATH}")

    print("\nLoading tokenizer...")

    tokenizer = TextTokenizer.load(TOKENIZER_PATH)

    print("\nLoading trained model...")

    model = FakeNewsModel(
        vocab_size=len(tokenizer.word_to_index)
    ).to(DEVICE)

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=True
        )
    )

    model.eval()

    print("\nModel and tokenizer loaded successfully!")

    return model, tokenizer


# ==========================================
# IMAGE PREPROCESSING
# ==========================================

def load_image(image_path):
    """Load and preprocess an input image."""

    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    with Image.open(image_path) as img:
        image = img.convert("RGB")
        image = transform(image)

    return image.unsqueeze(0).to(DEVICE)


# ==========================================
# FAKE NEWS PREDICTION
# ==========================================

def predict(headline, image_path):
    """Predict using headline and associated image."""

    if not headline.strip():
        raise ValueError("Please provide a non-empty headline.")

    if not Path(image_path).is_file():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    # Load cached model and tokenizer
    model, tokenizer = load_model_and_tokenizer()

    # Encode headline
    tokens = tokenizer.encode(headline)

    if len(tokens) == 0:
        raise ValueError("Headline contains no usable tokens.")

    # Pad headline
    if len(tokens) < MAX_LENGTH:

        padding = torch.zeros(
            MAX_LENGTH - len(tokens),
            dtype=torch.long
        )

        tokens = torch.cat((tokens, padding))

    tokens = tokens.unsqueeze(0).to(DEVICE)

    # Load image
    image = load_image(image_path)

    # ======================================
    # MODEL INFERENCE
    # ======================================

    with torch.inference_mode():

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=USE_AMP
        ):

            outputs = model(tokens, image)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

    # Extract class probabilities
    class_probabilities = (
        probabilities[0].float().cpu().tolist()
    )

    predicted_class = int(
        probabilities.argmax(dim=1).item()
    )

    confidence = (
        class_probabilities[predicted_class] * 100
    )

    # ======================================
    # DISPLAY RESULTS
    # ======================================

    print("\n===================================")
    print("       FAKE NEWS PREDICTION")
    print("===================================")

    print("Headline:", headline)
    print("Image:", image_path)

    print("Predicted Class:", predicted_class)

    print(f"Confidence: {confidence:.2f}%")

    print("\nClass Probabilities:")

    for class_index, probability in enumerate(
        class_probabilities
    ):

        print(
            f"Class {class_index}: "
            f"{probability * 100:.2f}%"
        )

    print("===================================")

    return (
        predicted_class,
        confidence,
        class_probabilities
    )


# ==========================================
# COMMAND LINE EXECUTION
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Multimodal Fake News Detection"
    )

    parser.add_argument(
        "--text",
        required=True,
        help="News headline to classify"
    )

    parser.add_argument(
        "--image",
        required=True,
        help="Path to associated news image"
    )

    args = parser.parse_args()

    predict(
        args.text,
        args.image
    )