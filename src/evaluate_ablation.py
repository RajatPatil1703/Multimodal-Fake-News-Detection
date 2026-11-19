import torch
import pandas as pd

from PIL import Image, UnidentifiedImageError
from pathlib import Path
from tqdm import tqdm

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from device import DEVICE, USE_AMP
from tokenizer import TextTokenizer
from model import FakeNewsModel
from ablation_models import TextOnlyModel, ImageOnlyModel


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results" / "ablation"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
MAX_LENGTH = 40

TOKENIZER_PATH = MODEL_DIR / "expanded_tokenizer.pkl"

TEXT_MODEL_PATH = MODEL_DIR / "text_only_model.pth"
IMAGE_MODEL_PATH = MODEL_DIR / "image_only_model.pth"
MULTIMODAL_MODEL_PATH = MODEL_DIR / "expanded_model.pth"

TEST_CSV = DATASET_DIR / "multimodal_test.csv"

SUMMARY_PATH = RESULTS_DIR / "ablation_comparison.csv"
REPORT_PATH = RESULTS_DIR / "ablation_test_report.txt"


# ============================================================
# IMAGE TRANSFORMATIONS
# ============================================================

IMAGE_TRANSFORM = transforms.Compose([

    transforms.Resize((128, 128)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

])


# ============================================================
# COMMON TEST DATASET
# ============================================================

class AblationTestDataset(Dataset):

    def __init__(self, csv_file):

        self.data = pd.read_csv(csv_file)

        self.data = self.data.reset_index(drop=True)

        self.valid_indices = []

        print("\nChecking common test images...")

        for index, row in tqdm(
            self.data.iterrows(),
            total=len(self.data)
        ):

            image_path = Path(row["image_path"])

            try:

                with Image.open(image_path) as img:
                    img.verify()

                self.valid_indices.append(index)

            except (
                FileNotFoundError,
                UnidentifiedImageError,
                OSError
            ):

                continue

        self.data = self.data.iloc[
            self.valid_indices
        ].reset_index(drop=True)

        print("\nOriginal test samples:", len(pd.read_csv(csv_file)))

        print("Common valid test samples:", len(self.data))

        print(
            "Excluded samples:",
            len(pd.read_csv(csv_file)) - len(self.data)
        )

    def __len__(self):

        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        text = str(row["title"])

        image_path = Path(row["image_path"])

        with Image.open(image_path) as img:

            image = img.convert("RGB")

            image = IMAGE_TRANSFORM(image)

        label = torch.tensor(
            int(row["label"]),
            dtype=torch.long
        )

        return text, image, label


# ============================================================
# TEXT COLLATION
# ============================================================

def collate_fn(batch, tokenizer):

    texts = []

    images = []

    labels = []

    for text, image, label in batch:

        encoded = tokenizer.encode(text)

        padding = torch.zeros(
            max(0, MAX_LENGTH - len(encoded)),
            dtype=torch.long
        )

        encoded = torch.cat(
            [encoded, padding]
        )[:MAX_LENGTH]

        texts.append(encoded)

        images.append(image)

        labels.append(label)

    return (
        torch.stack(texts),
        torch.stack(images),
        torch.stack(labels)
    )


# ============================================================
# MODEL LOADING
# ============================================================

def load_model(model_class, model_path, **kwargs):

    model = model_class(**kwargs).to(DEVICE)

    model.load_state_dict(
        torch.load(
            model_path,
            map_location=DEVICE,
            weights_only=True
        )
    )

    model.eval()

    print("Loaded:", model_path.name)

    return model


# ============================================================
# MODEL EVALUATION
# ============================================================

def evaluate_model(model, loader, model_type):

    all_predictions = []

    all_labels = []

    print(f"\nEvaluating {model_type} model...")

    with torch.inference_mode():

        for texts, images, labels in tqdm(loader):

            texts = texts.to(
                DEVICE,
                non_blocking=True
            )

            images = images.to(
                DEVICE,
                non_blocking=True
            )

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=USE_AMP
            ):

                if model_type == "text":

                    outputs = model(texts)

                elif model_type == "image":

                    outputs = model(images)

                elif model_type == "multimodal":

                    outputs = model(texts, images)

                else:

                    raise ValueError(
                        "Unknown model type."
                    )

            predictions = outputs.argmax(dim=1)

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_labels.extend(
                labels.tolist()
            )

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    macro_precision = precision_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    macro_recall = recall_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        all_labels,
        all_predictions,
        average="weighted",
        zero_division=0
    )

    report = classification_report(
        all_labels,
        all_predictions,
        labels=[0, 1],
        target_names=["Fake News", "Real News"],
        zero_division=0
    )

    matrix = confusion_matrix(
        all_labels,
        all_predictions,
        labels=[0, 1]
    )

    return {

        "accuracy": accuracy,

        "macro_precision": macro_precision,

        "macro_recall": macro_recall,

        "macro_f1": macro_f1,

        "weighted_f1": weighted_f1,

        "report": report,

        "confusion_matrix": matrix,

        "predictions": all_predictions,

        "labels": all_labels

    }


# ============================================================
# MAIN EVALUATION
# ============================================================

def main():

    print("\n===================================")

    print("       ABLATION STUDY EVALUATION")

    print("===================================")

    print("Device:", DEVICE)

    # --------------------------------------------------------
    # LOAD TOKENIZER
    # --------------------------------------------------------

    print("\nLoading tokenizer...")

    tokenizer = TextTokenizer.load(
        TOKENIZER_PATH
    )

    print(
        "Vocabulary size:",
        len(tokenizer.word_to_index)
    )

    # --------------------------------------------------------
    # LOAD COMMON TEST DATASET
    # --------------------------------------------------------

    dataset = AblationTestDataset(TEST_CSV)

    if len(dataset) == 0:

        raise RuntimeError(
            "No valid test images found."
        )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        collate_fn=lambda batch: collate_fn(
            batch,
            tokenizer
        )
    )

    # --------------------------------------------------------
    # LOAD THREE MODELS
    # --------------------------------------------------------

    print("\nLoading models...")

    text_model = load_model(
        TextOnlyModel,
        TEXT_MODEL_PATH,
        vocab_size=len(tokenizer.word_to_index)
    )

    image_model = load_model(
        ImageOnlyModel,
        IMAGE_MODEL_PATH
    )

    multimodal_model = load_model(
        FakeNewsModel,
        MULTIMODAL_MODEL_PATH,
        vocab_size=len(tokenizer.word_to_index)
    )

    # --------------------------------------------------------
    # EVALUATE MODELS
    # --------------------------------------------------------

    results = {}

    results["Text-only BiLSTM"] = evaluate_model(
        text_model,
        loader,
        "text"
    )

    results["Image-only CNN"] = evaluate_model(
        image_model,
        loader,
        "image"
    )

    results["Multimodal CNN + BiLSTM"] = evaluate_model(
        multimodal_model,
        loader,
        "multimodal"
    )

    # --------------------------------------------------------
    # VERIFY COMMON LABELS
    # --------------------------------------------------------

    reference_labels = results[
        "Text-only BiLSTM"
    ]["labels"]

    for model_name, result in results.items():

        if result["labels"] != reference_labels:

            raise RuntimeError(
                f"Label mismatch in {model_name}"
            )

    # --------------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------------

    print("\n===================================")

    print("       ABLATION STUDY RESULTS")

    print("===================================")

    summary = []

    report_content = []

    report_content.append(
        "MULTIMODAL FAKE NEWS DETECTION - ABLATION STUDY"
    )

    report_content.append(
        f"Common Test Samples: {len(dataset)}"
    )

    report_content.append("")

    for model_name, result in results.items():

        print(f"\n{model_name}")

        print("-" * 45)

        print(
            f"Accuracy: {result['accuracy'] * 100:.2f}%"
        )

        print(
            f"Macro Precision: {result['macro_precision']:.4f}"
        )

        print(
            f"Macro Recall: {result['macro_recall']:.4f}"
        )

        print(
            f"Macro F1: {result['macro_f1']:.4f}"
        )

        print(
            f"Weighted F1: {result['weighted_f1']:.4f}"
        )

        print("\nClassification Report:")

        print(result["report"])

        print("Confusion Matrix:")

        print(result["confusion_matrix"])

        summary.append({

            "Model": model_name,

            "Accuracy": result["accuracy"],

            "Macro Precision": result["macro_precision"],

            "Macro Recall": result["macro_recall"],

            "Macro F1": result["macro_f1"],

            "Weighted F1": result["weighted_f1"],

            "Test Samples": len(dataset)

        })

        report_content.append("\n" + "=" * 55)

        report_content.append(model_name)

        report_content.append("=" * 55)

        report_content.append(
            f"Accuracy: {result['accuracy'] * 100:.2f}%"
        )

        report_content.append(
            f"Macro Precision: {result['macro_precision']:.4f}"
        )

        report_content.append(
            f"Macro Recall: {result['macro_recall']:.4f}"
        )

        report_content.append(
            f"Macro F1: {result['macro_f1']:.4f}"
        )

        report_content.append(
            f"Weighted F1: {result['weighted_f1']:.4f}"
        )

        report_content.append("\nClassification Report:")

        report_content.append(result["report"])

        report_content.append("Confusion Matrix:")

        report_content.append(
            str(result["confusion_matrix"])
        )

    # --------------------------------------------------------
    # SAVE COMPARISON CSV
    # --------------------------------------------------------

    summary_df = pd.DataFrame(summary)

    summary_df.to_csv(
        SUMMARY_PATH,
        index=False
    )

    # --------------------------------------------------------
    # SAVE TEXT REPORT
    # --------------------------------------------------------

    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("\n".join(report_content))

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n===================================")

    print("       EVALUATION COMPLETED")

    print("===================================")

    print("\nComparison CSV:", SUMMARY_PATH)

    print("Detailed Report:", REPORT_PATH)

    print("\nAll three models evaluated successfully.")


if __name__ == "__main__":

    main()