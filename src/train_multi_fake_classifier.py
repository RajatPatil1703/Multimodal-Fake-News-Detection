import gc
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

RESULTS = ROOT / "results/recent_datasets"
MODELS = ROOT / "models/recent_datasets"

TEXT_FILE = RESULTS / "multi_fake_text_features.npz"
IMAGE_FILE = RESULTS / "multi_fake_image_features.npz"
METADATA_FILE = RESULTS / "multi_fake_feature_metadata.csv"

MODELS.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

EPOCHS = 100
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.01

SEED = 42


# ============================================================
# REPRODUCIBILITY
# ============================================================

torch.manual_seed(SEED)
np.random.seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# CLASSIFIER
# ============================================================

class FusionClassifier(nn.Module):

    def __init__(self, num_classes):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(1280, 128),

            nn.ReLU(),

            nn.Dropout(0.3),

            nn.Linear(128, 64),

            nn.ReLU(),

            nn.Dropout(0.2),

            nn.Linear(64, num_classes)

        )

    def forward(self, x):

        return self.network(x)


# ============================================================
# LOAD FEATURES
# ============================================================

def load_features():

    text_data = np.load(TEXT_FILE)

    image_data = np.load(IMAGE_FILE)

    text_features = text_data["features"]

    image_features = image_data["features"]

    text_ids = text_data["ids"]

    image_ids = image_data["ids"]

    metadata = pd.read_csv(
        METADATA_FILE,
        encoding="utf-8-sig"
    )

    if not np.array_equal(text_ids, image_ids):
        raise ValueError("Text and image IDs do not match.")

    if not np.array_equal(
        text_ids,
        metadata["ID"].to_numpy()
    ):
        raise ValueError("Metadata IDs do not match.")

    features = np.concatenate(
        [text_features, image_features],
        axis=1
    ).astype(np.float32)

    labels = metadata["Label"].to_numpy(dtype=np.int64)

    if not np.isfinite(features).all():
        raise ValueError("Non-finite feature values detected.")

    print("Feature shape:", features.shape)

    print("Label distribution:")
    print(pd.Series(labels).value_counts().sort_index())

    return features, labels, metadata


# ============================================================
# TRAIN ONE FOLD
# ============================================================

def train_fold(
    X_train,
    y_train,
    X_test,
    num_classes,
    fold_name
):

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train).astype(np.float32)

    X_test = scaler.transform(X_test).astype(np.float32)

    train_x = torch.tensor(
        X_train,
        dtype=torch.float32,
        device=DEVICE
    )

    train_y = torch.tensor(
        y_train,
        dtype=torch.long,
        device=DEVICE
    )

    test_x = torch.tensor(
        X_test,
        dtype=torch.float32,
        device=DEVICE
    )

    model = FusionClassifier(num_classes).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    criterion = nn.CrossEntropyLoss()

    model.train()

    for epoch in range(EPOCHS):

        optimizer.zero_grad()

        outputs = model(train_x)

        loss = criterion(outputs, train_y)

        loss.backward()

        optimizer.step()

    model.eval()

    with torch.no_grad():

        logits = model(test_x)

        probabilities = torch.softmax(logits, dim=1)

        predictions = probabilities.argmax(dim=1)

    predictions = predictions.cpu().numpy()

    probabilities = probabilities.cpu().numpy()

    checkpoint_path = (
        MODELS / f"{fold_name}.pth"
    )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "num_classes": num_classes,
            "input_features": 1280,
            "fold": fold_name,
            "epochs": EPOCHS,
            "seed": SEED
        },
        checkpoint_path
    )

    del model, optimizer, criterion
    del train_x, train_y, test_x, logits

    gc.collect()

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    return predictions, probabilities


# ============================================================
# CROSS-VALIDATION
# ============================================================

def run_experiment(
    features,
    original_labels,
    metadata,
    mode
):

    print("\n" + "=" * 65)
    print(f"{mode.upper()} CLASSIFICATION")
    print("=" * 65)

    if mode == "four_class":

        labels = original_labels.copy()

        num_classes = 4

        class_names = [
            "Certainly Fake",
            "Probably Fake",
            "Probably Real",
            "Certainly Real"
        ]

        # Label 0 has only two samples.
        # Two-fold CV is the maximum feasible stratified split.

        n_splits = 2

    elif mode == "binary":

        labels = np.where(
            original_labels <= 1,
            0,
            1
        )

        num_classes = 2

        class_names = ["Fake", "Real"]

        # Binary grouping has 17 Fake and 88 Real samples.

        n_splits = 5

    else:

        raise ValueError("Unknown classification mode.")

    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=SEED
    )

    oof_predictions = np.full(
        len(labels),
        -1,
        dtype=np.int64
    )

    oof_probabilities = np.full(
        (len(labels), num_classes),
        np.nan,
        dtype=np.float32
    )

    fold_results = []

    for fold, (train_indices, test_indices) in enumerate(
        splitter.split(features, labels),
        start=1
    ):

        print(f"\nTraining fold {fold}/{n_splits}")

        X_train = features[train_indices]

        X_test = features[test_indices]

        y_train = labels[train_indices]

        y_test = labels[test_indices]

        predictions, probabilities = train_fold(
            X_train,
            y_train,
            X_test,
            num_classes,
            f"{mode}_fold_{fold}"
        )

        oof_predictions[test_indices] = predictions

        oof_probabilities[test_indices] = probabilities

        accuracy = accuracy_score(
            y_test,
            predictions
        )

        balanced_accuracy = balanced_accuracy_score(
            y_test,
            predictions
        )

        fold_results.append({
            "Fold": fold,
            "Accuracy": accuracy,
            "Balanced_Accuracy": balanced_accuracy
        })

        print(f"Accuracy: {accuracy:.4f}")

        print(
            f"Balanced accuracy: {balanced_accuracy:.4f}"
        )

    # --------------------------------------------------------
    # Overall out-of-fold metrics
    # --------------------------------------------------------

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            labels,
            oof_predictions,
            labels=list(range(num_classes)),
            zero_division=0
        )
    )

    accuracy = accuracy_score(
        labels,
        oof_predictions
    )

    balanced_accuracy = balanced_accuracy_score(
        labels,
        oof_predictions
    )

    print("\nOVERALL OUT-OF-FOLD RESULTS")

    print("Accuracy:", round(accuracy, 4))

    print(
        "Balanced accuracy:",
        round(balanced_accuracy, 4)
    )

    print("\nClassification report:")

    print(
        classification_report(
            labels,
            oof_predictions,
            labels=list(range(num_classes)),
            target_names=class_names,
            zero_division=0
        )
    )

    print("Confusion matrix:")

    cm = confusion_matrix(
        labels,
        oof_predictions,
        labels=list(range(num_classes))
    )

    print(cm)

    # --------------------------------------------------------
    # Save predictions
    # --------------------------------------------------------

    prediction_df = metadata[
        ["ID", "Label"]
    ].copy()

    prediction_df["Evaluation_Label"] = labels

    prediction_df["Predicted_Label"] = oof_predictions

    prediction_df["Correct"] = (
        labels == oof_predictions
    )

    for class_index in range(num_classes):

        prediction_df[
            f"Probability_Class_{class_index}"
        ] = oof_probabilities[:, class_index]

    prediction_df.to_csv(
        RESULTS / f"multi_fake_{mode}_oof_predictions.csv",
        index=False
    )

    pd.DataFrame(fold_results).to_csv(
        RESULTS / f"multi_fake_{mode}_fold_metrics.csv",
        index=False
    )

    pd.DataFrame(
        cm,
        index=class_names,
        columns=class_names
    ).to_csv(
        RESULTS / f"multi_fake_{mode}_confusion_matrix.csv"
    )

    metrics_df = pd.DataFrame({
        "Class": class_names,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "Support": support
    })

    metrics_df.to_csv(
        RESULTS / f"multi_fake_{mode}_class_metrics.csv",
        index=False
    )

    return {
        "Mode": mode,
        "Accuracy": accuracy,
        "Balanced_Accuracy": balanced_accuracy,
        "Macro_Precision": precision.mean(),
        "Macro_Recall": recall.mean(),
        "Macro_F1": f1.mean()
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("MULTI-FAKE-DETECTIVE FUSION CLASSIFIER")
    print("=" * 65)

    print("Device:", DEVICE)

    if DEVICE.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    features, labels, metadata = load_features()

    four_class_results = run_experiment(
        features,
        labels,
        metadata,
        "four_class"
    )

    binary_results = run_experiment(
        features,
        labels,
        metadata,
        "binary"
    )

    summary = pd.DataFrame([
        four_class_results,
        binary_results
    ])

    summary.to_csv(
        RESULTS / "multi_fake_classifier_summary.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("EXPERIMENTS COMPLETED")
    print("=" * 65)

    print(summary.to_string(index=False))

    print("\nResults directory:", RESULTS)

    print("Model directory:", MODELS)


if __name__ == "__main__":
    main()