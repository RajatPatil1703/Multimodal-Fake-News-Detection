import torch

from device import DEVICE
from model import FakeNewsModel
from tokenizer import TextTokenizer
from dataset import FakeNewsDataset

from pathlib import Path


def main():

    BASE_DIR = Path(__file__).resolve().parent.parent
    DATASET_DIR = BASE_DIR / "dataset"
    MODEL_DIR = BASE_DIR / "models"

    print("\nLoading dataset...")

    dataset = FakeNewsDataset(
        DATASET_DIR / "multimodal_train.csv"
    )

    print("Loading tokenizer...")

    tokenizer = TextTokenizer.load(
        MODEL_DIR / "tokenizer.pkl"
    )

    print("Creating model...")

    model = FakeNewsModel(
        vocab_size=len(tokenizer.word_to_index)
    )

    model = model.to(DEVICE)
    model.eval()

    # Prepare sample
    sample = dataset[0]

    text_tensor = tokenizer.encode(
        sample["text"]
    ).unsqueeze(0).to(DEVICE)

    image_tensor = sample["image"].unsqueeze(0).to(DEVICE)

    print("\nRunning GPU inference...")

    with torch.no_grad():

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16
        ):

            output = model(
                text_tensor,
                image_tensor
            )

    print("\nMODEL TEST SUCCESSFUL!")
    print("Device:", DEVICE)
    print("Text tensor shape:", text_tensor.shape)
    print("Image tensor shape:", image_tensor.shape)
    print("Output shape:", output.shape)
    print("Predicted class:", output.argmax(dim=1).item())

    print("\nGPU Memory:")
    print(
        f"Allocated: {torch.cuda.memory_allocated(DEVICE) / 1024**2:.2f} MB"
    )


if __name__ == "__main__":
    main()