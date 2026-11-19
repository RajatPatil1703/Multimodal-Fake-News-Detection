import torch

from torch.utils.data import DataLoader
from pathlib import Path
from datetime import datetime

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from device import DEVICE, USE_AMP
from dataset import FakeNewsDataset
from model import FakeNewsModel
from tokenizer import TextTokenizer

from train import collate_fn


BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

BATCH_SIZE = 16


def main():

    RESULTS_DIR.mkdir(exist_ok=True)

    print("\nLoading tokenizer...")

    tokenizer = TextTokenizer.load(
        MODEL_DIR / "expanded_tokenizer.pkl"
    )

    print("\nLoading test dataset...")

    test_dataset = FakeNewsDataset(
        DATASET_DIR / "multimodal_test.csv"
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        collate_fn=lambda batch: collate_fn(
            batch, tokenizer
        )
    )

    print("\nLoading trained model...")

    model = FakeNewsModel(
        vocab_size=len(tokenizer.word_to_index)
    ).to(DEVICE)

    model.load_state_dict(
        torch.load(
            MODEL_DIR / "expanded_model.pth",
            map_location=DEVICE,
            weights_only=True
        )
    )

    model.eval()

    all_predictions = []
    all_labels = []

    print("\nEvaluating model...")

    with torch.no_grad():

        for texts, images, labels in test_loader:

            texts = texts.to(DEVICE)
            images = images.to(DEVICE)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=USE_AMP
            ):

                outputs = model(texts, images)

            predictions = outputs.argmax(dim=1)

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_labels.extend(
                labels.tolist()
            )

    # Calculate evaluation metrics

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    report = classification_report(
        all_labels,
        all_predictions,
        labels=[0, 1],
        target_names=["Class 0", "Class 1"],
        zero_division=0
    )

    matrix = confusion_matrix(
        all_labels,
        all_predictions,
        labels=[0, 1]
    )

    # Display results

    print("\n===================================")
    print("       TEST RESULTS")
    print("===================================")

    print(f"Test Accuracy: {accuracy * 100:.2f}%")

    print("\nClassification Report:")
    print(report)

    print("Confusion Matrix:")
    print(matrix)

    # Save results

    evaluation_time = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    results = f"""
========================================
 MULTIMODAL FAKE NEWS DETECTION
          FINAL TEST RESULTS
========================================

Evaluation Date: {evaluation_time}

Dataset: Fakeddit v2.0
Model: CNN + BiLSTM
Test Samples: {len(test_dataset)}

Test Accuracy: {accuracy * 100:.2f}%

Classification Report:

{report}

Confusion Matrix:

{matrix}

========================================
"""

    results_path = (
        RESULTS_DIR / "expanded_test_results.txt"
    )

    with open(results_path, "w", encoding="utf-8") as file:
        file.write(results)

    print("\nResults saved successfully!")
    print("File:", results_path)


if __name__ == "__main__":
    main()