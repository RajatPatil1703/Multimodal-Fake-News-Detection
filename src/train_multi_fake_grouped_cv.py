import gc
import json
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

RESULTS = ROOT / "results/recent_datasets"

REVIEW_FILE = (
    RESULTS / "multi_fake_image_manual_review_finalized.csv"
)

METADATA_FILE = (
    RESULTS / "multi_fake_feature_metadata.csv"
)

TEXT_FILE = RESULTS / "multi_fake_text_features.npz"

IMAGE_FILE = RESULTS / "multi_fake_image_features.npz"

OUTPUT = RESULTS / "grouped_cv"

MODEL_OUTPUT = ROOT / "models/recent_datasets/grouped_cv"

OUTPUT.mkdir(parents=True, exist_ok=True)
MODEL_OUTPUT.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

SEED = 42

N_SPLITS = 5

MAX_EPOCHS = 200

PATIENCE = 20

LEARNING_RATE = 0.001

WEIGHT_DECAY = 0.01

BATCH_SIZE = 32


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)


set_seed(SEED)


# ============================================================
# CLASSIFIER
# ============================================================

class FusionClassifier(nn.Module):

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(1280, 128),

            nn.ReLU(),

            nn.Dropout(0.3),

            nn.Linear(128, 64),

            nn.ReLU(),

            nn.Dropout(0.2),

            nn.Linear(64, 2)

        )

    def forward(self, x):

        return self.network(x)


# ============================================================
# LOAD DATA AND IMAGE HASH GROUPS
# ============================================================

def load_data():

    print("\nLoading feature data...")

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

    review = pd.read_csv(
        REVIEW_FILE,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # Validate feature alignment
    # --------------------------------------------------------

    if not np.array_equal(text_ids, image_ids):

        raise ValueError(
            "Text and image feature IDs do not match."
        )

    if not np.array_equal(
        text_ids,
        metadata["ID"].to_numpy()
    ):

        raise ValueError(
            "Feature metadata IDs do not match."
        )

    # --------------------------------------------------------
    # Validate review information
    # --------------------------------------------------------

    required_columns = [
        "ID",
        "Image_Hash",
        "Review_Decision"
    ]

    for column in required_columns:

        if column not in review.columns:

            raise ValueError(
                f"Missing review column: {column}"
            )

    review["ID"] = pd.to_numeric(
        review["ID"],
        errors="coerce"
    )

    review["Image_Hash"] = (
        review["Image_Hash"]
        .astype(str)
        .str.strip()
    )

    review["Review_Decision"] = (
        review["Review_Decision"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    # Only approved images are eligible.
    approved = review[
        review["Review_Decision"] == "KEEP"
    ].copy()

    # --------------------------------------------------------
    # Ensure each article has one unambiguous image hash
    # --------------------------------------------------------

    hash_counts = (
        approved.groupby("ID")["Image_Hash"]
        .nunique()
    )

    ambiguous_ids = hash_counts[hash_counts > 1]

    if len(ambiguous_ids) > 0:

        raise ValueError(
            "Some article IDs have multiple image hashes: "
            f"{ambiguous_ids.index.tolist()}"
        )

    approved = approved.drop_duplicates(
        subset=["ID"]
    )

    hash_mapping = approved.set_index(
        "ID"
    )["Image_Hash"]

    metadata["ID"] = pd.to_numeric(
        metadata["ID"],
        errors="raise"
    )

    metadata["Image_Hash"] = (
        metadata["ID"].map(hash_mapping)
    )

    if metadata["Image_Hash"].isna().any():

        missing_ids = metadata.loc[
            metadata["Image_Hash"].isna(),
            "ID"
        ].tolist()

        raise ValueError(
            "Missing approved image hashes for IDs: "
            f"{missing_ids}"
        )

    if (
        metadata["Image_Hash"]
        .astype(str)
        .str.lower()
        .isin(["", "nan", "none"])
        .any()
    ):

        raise ValueError("Invalid image hash detected.")

    # --------------------------------------------------------
    # Binary labels
    # --------------------------------------------------------

    original_labels = metadata[
        "Label"
    ].to_numpy(dtype=np.int64)

    labels = np.where(
        original_labels <= 1,
        0,
        1
    ).astype(np.int64)

    # 0 = Fake
    # 1 = Real

    # --------------------------------------------------------
    # Feature fusion
    # --------------------------------------------------------

    features = np.concatenate(
        [
            text_features,
            image_features
        ],
        axis=1
    ).astype(np.float32)

    if features.shape[1] != 1280:

        raise ValueError(
            f"Expected 1280 features, got {features.shape[1]}"
        )

    if not np.isfinite(features).all():

        raise ValueError(
            "Non-finite feature values detected."
        )

    groups = metadata[
        "Image_Hash"
    ].to_numpy()

    print("\nDATASET SUMMARY")

    print("Samples:", len(metadata))

    print("Feature dimensions:", features.shape[1])

    print("Unique image hashes:", len(np.unique(groups)))

    print("\nBinary label distribution:")

    print(
        pd.Series(labels)
        .value_counts()
        .sort_index()
        .rename({
            0: "Fake",
            1: "Real"
        })
    )

    print("\nDuplicate image groups:")

    duplicate_groups = (
        metadata.groupby("Image_Hash")
        .filter(lambda x: len(x) > 1)
    )

    if duplicate_groups.empty:

        print("None")

    else:

        print(
            duplicate_groups[
                ["ID", "Image_Hash", "Label"]
            ].to_string(index=False)
        )

    return features, labels, groups, metadata


# ============================================================
# CLASS WEIGHTS
# ============================================================

def calculate_class_weights(labels):

    counts = np.bincount(
        labels,
        minlength=2
    )

    if np.any(counts == 0):

        raise ValueError(
            "A training split is missing a class."
        )

    weights = len(labels) / (
        2.0 * counts
    )

    return torch.tensor(
        weights,
        dtype=torch.float32,
        device=DEVICE
    )


# ============================================================
# TRAINING FUNCTION
# ============================================================

def train_model(
    X_train,
    y_train,
    X_validation=None,
    y_validation=None,
    max_epochs=MAX_EPOCHS,
    use_early_stopping=True
):

    model = FusionClassifier().to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    class_weights = calculate_class_weights(
        y_train
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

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

    if use_early_stopping:

        validation_x = torch.tensor(
            X_validation,
            dtype=torch.float32,
            device=DEVICE
        )

        validation_y = torch.tensor(
            y_validation,
            dtype=torch.long,
            device=DEVICE
        )

    best_loss = float("inf")

    best_state = None

    best_epoch = max_epochs

    patience_counter = 0

    history = []

    for epoch in range(max_epochs):

        model.train()

        permutation = torch.randperm(
            len(train_x),
            device=DEVICE
        )

        epoch_loss = 0.0

        for start in range(
            0,
            len(train_x),
            BATCH_SIZE
        ):

            indices = permutation[
                start:start + BATCH_SIZE
            ]

            batch_x = train_x[indices]

            batch_y = train_y[indices]

            optimizer.zero_grad()

            outputs = model(batch_x)

            loss = criterion(
                outputs,
                batch_y
            )

            loss.backward()

            optimizer.step()

            epoch_loss += (
                loss.item() * len(indices)
            )

        epoch_loss /= len(train_x)

        validation_loss = None

        if use_early_stopping:

            model.eval()

            with torch.no_grad():

                validation_outputs = model(
                    validation_x
                )

                validation_loss = criterion(
                    validation_outputs,
                    validation_y
                ).item()

            history.append({
                "Epoch": epoch + 1,
                "Training_Loss": epoch_loss,
                "Validation_Loss": validation_loss
            })

            if validation_loss < best_loss:

                best_loss = validation_loss

                best_epoch = epoch + 1

                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }

                patience_counter = 0

            else:

                patience_counter += 1

            if patience_counter >= PATIENCE:

                break

        else:

            history.append({
                "Epoch": epoch + 1,
                "Training_Loss": epoch_loss,
                "Validation_Loss": np.nan
            })

    if use_early_stopping:

        if best_state is None:

            raise RuntimeError(
                "Early stopping failed to select a model."
            )

        model.load_state_dict(best_state)

    del train_x, train_y

    if use_early_stopping:

        del validation_x, validation_y

    return model, best_epoch, pd.DataFrame(history)


# ============================================================
# PREDICTION
# ============================================================

def predict(model, X):

    model.eval()

    test_x = torch.tensor(
        X,
        dtype=torch.float32,
        device=DEVICE
    )

    with torch.no_grad():

        logits = model(test_x)

        probabilities = torch.softmax(
            logits,
            dim=1
        )

    probabilities = probabilities.cpu().numpy()

    predictions = probabilities.argmax(axis=1)

    return predictions, probabilities


# ============================================================
# MAJORITY BASELINE
# ============================================================

def evaluate_baseline(labels):

    # Always predict Real.

    predictions = np.ones(
        len(labels),
        dtype=np.int64
    )

    fake_scores = np.zeros(
        len(labels),
        dtype=np.float32
    )

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            labels,
            predictions,
            labels=[0, 1],
            zero_division=0
        )
    )

    return {
        "Model": "Majority Baseline",
        "Accuracy": accuracy_score(
            labels,
            predictions
        ),
        "Balanced_Accuracy": balanced_accuracy_score(
            labels,
            predictions
        ),
        "Fake_Precision": precision[0],
        "Fake_Recall": recall[0],
        "Fake_F1": f1[0],
        "Macro_F1": f1.mean(),
        "ROC_AUC": 0.5,
        "Fake_Average_Precision": average_precision_score(
            labels == 0,
            fake_scores
        )
    }


# ============================================================
# GROUPED CROSS-VALIDATION
# ============================================================

def run_grouped_cv(
    features,
    labels,
    groups,
    metadata
):

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=SEED
    )

    oof_predictions = np.full(
        len(labels),
        -1,
        dtype=np.int64
    )

    oof_probabilities = np.full(
        (len(labels), 2),
        np.nan,
        dtype=np.float32
    )

    fold_results = []

    for fold, (
        train_indices,
        test_indices
    ) in enumerate(
        splitter.split(
            features,
            labels,
            groups
        ),
        start=1
    ):

        print("\n" + "=" * 65)

        print(
            f"OUTER FOLD {fold}/{N_SPLITS}"
        )

        print("=" * 65)

        X_train_outer = features[
            train_indices
        ]

        y_train_outer = labels[
            train_indices
        ]

        X_test_outer = features[
            test_indices
        ]

        y_test_outer = labels[
            test_indices
        ]

        train_groups = groups[
            train_indices
        ]

        test_groups = groups[
            test_indices
        ]

        # ----------------------------------------------------
        # Verify no image-hash leakage
        # ----------------------------------------------------

        overlap = set(train_groups).intersection(
            set(test_groups)
        )

        if overlap:

            raise RuntimeError(
                f"Image leakage detected in fold {fold}."
            )

        print("Training samples:", len(train_indices))

        print("Testing samples:", len(test_indices))

        print(
            "Training Fake:",
            int((y_train_outer == 0).sum())
        )

        print(
            "Testing Fake:",
            int((y_test_outer == 0).sum())
        )

        # ----------------------------------------------------
        # Inner group-aware validation split
        # ----------------------------------------------------

        inner_splitter = StratifiedGroupKFold(
            n_splits=4,
            shuffle=True,
            random_state=SEED + fold
        )

        inner_train, inner_validation = next(
            inner_splitter.split(
                X_train_outer,
                y_train_outer,
                train_groups
            )
        )

        X_inner_train = X_train_outer[
            inner_train
        ]

        y_inner_train = y_train_outer[
            inner_train
        ]

        X_inner_validation = X_train_outer[
            inner_validation
        ]

        y_inner_validation = y_train_outer[
            inner_validation
        ]

        # ----------------------------------------------------
        # Inner-fold scaling
        # ----------------------------------------------------

        inner_scaler = StandardScaler()

        X_inner_train_scaled = (
            inner_scaler.fit_transform(
                X_inner_train
            ).astype(np.float32)
        )

        X_inner_validation_scaled = (
            inner_scaler.transform(
                X_inner_validation
            ).astype(np.float32)
        )

        # ----------------------------------------------------
        # Early stopping
        # ----------------------------------------------------

        validation_model, best_epoch, history = train_model(
            X_inner_train_scaled,
            y_inner_train,
            X_inner_validation_scaled,
            y_inner_validation,
            use_early_stopping=True
        )

        print(
            "Selected training epochs:",
            best_epoch
        )

        history.to_csv(
            OUTPUT / f"fold_{fold}_training_history.csv",
            index=False
        )

        del validation_model

        gc.collect()

        if DEVICE.type == "cuda":

            torch.cuda.empty_cache()

        # ----------------------------------------------------
        # Refit on complete outer training fold
        # ----------------------------------------------------

        outer_scaler = StandardScaler()

        X_train_scaled = (
            outer_scaler.fit_transform(
                X_train_outer
            ).astype(np.float32)
        )

        X_test_scaled = (
            outer_scaler.transform(
                X_test_outer
            ).astype(np.float32)
        )

        final_model, _, _ = train_model(
            X_train_scaled,
            y_train_outer,
            max_epochs=best_epoch,
            use_early_stopping=False
        )

        # ----------------------------------------------------
        # Evaluate untouched outer test fold
        # ----------------------------------------------------

        predictions, probabilities = predict(
            final_model,
            X_test_scaled
        )

        oof_predictions[test_indices] = predictions

        oof_probabilities[test_indices] = probabilities

        accuracy = accuracy_score(
            y_test_outer,
            predictions
        )

        balanced_accuracy = balanced_accuracy_score(
            y_test_outer,
            predictions
        )

        fold_results.append({
            "Fold": fold,
            "Training_Samples": len(train_indices),
            "Testing_Samples": len(test_indices),
            "Training_Fake": int(
                (y_train_outer == 0).sum()
            ),
            "Testing_Fake": int(
                (y_test_outer == 0).sum()
            ),
            "Accuracy": accuracy,
            "Balanced_Accuracy": balanced_accuracy,
            "Selected_Epochs": best_epoch,
            "Image_Group_Overlap": len(overlap)
        })

        print("Accuracy:", round(accuracy, 4))

        print(
            "Balanced accuracy:",
            round(balanced_accuracy, 4)
        )

        # ----------------------------------------------------
        # Save fold model and scaler
        # ----------------------------------------------------

        torch.save(
            {
                "model_state_dict": final_model.state_dict(),
                "input_features": 1280,
                "num_classes": 2,
                "selected_epochs": best_epoch,
                "fold": fold,
                "seed": SEED
            },
            MODEL_OUTPUT / f"fold_{fold}.pth"
        )

        import joblib

        joblib.dump(
            outer_scaler,
            MODEL_OUTPUT / f"fold_{fold}_scaler.pkl"
        )

        del final_model

        gc.collect()

        if DEVICE.type == "cuda":

            torch.cuda.empty_cache()

    if np.any(oof_predictions < 0):

        raise RuntimeError(
            "Some samples did not receive out-of-fold predictions."
        )

    if not np.isfinite(oof_probabilities).all():

        raise RuntimeError(
            "Invalid out-of-fold probabilities."
        )

    return (
        oof_predictions,
        oof_probabilities,
        pd.DataFrame(fold_results)
    )


# ============================================================
# FINAL EVALUATION
# ============================================================

def evaluate_results(
    labels,
    predictions,
    probabilities
):

    fake_probabilities = probabilities[:, 0]

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            labels,
            predictions,
            labels=[0, 1],
            zero_division=0
        )
    )

    cm = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1]
    )

    metrics = {
        "Model": "Image-Grouped Fusion Classifier",
        "Accuracy": accuracy_score(
            labels,
            predictions
        ),
        "Balanced_Accuracy": balanced_accuracy_score(
            labels,
            predictions
        ),
        "Fake_Precision": precision[0],
        "Fake_Recall": recall[0],
        "Fake_F1": f1[0],
        "Real_Precision": precision[1],
        "Real_Recall": recall[1],
        "Real_F1": f1[1],
        "Macro_F1": f1.mean(),
        "ROC_AUC": roc_auc_score(
            labels == 0,
            fake_probabilities
        ),
        "Fake_Average_Precision": average_precision_score(
            labels == 0,
            fake_probabilities
        )
    }

    print("\nFINAL GROUPED CV RESULTS")

    for key, value in metrics.items():

        if key != "Model":

            print(
                f"{key}: {value:.4f}"
            )

    print("\nClassification Report")

    print(
        classification_report(
            labels,
            predictions,
            labels=[0, 1],
            target_names=["Fake", "Real"],
            zero_division=0
        )
    )

    print("Confusion Matrix")

    print(cm)

    pd.DataFrame(
        cm,
        index=["Actual Fake", "Actual Real"],
        columns=["Predicted Fake", "Predicted Real"]
    ).to_csv(
        OUTPUT / "grouped_cv_confusion_matrix.csv"
    )

    return metrics, cm


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)

    print("IMAGE-GROUPED MULTIMODAL CROSS-VALIDATION")

    print("=" * 65)

    print("Device:", DEVICE)

    if DEVICE.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    features, labels, groups, metadata = load_data()

    # --------------------------------------------------------
    # Majority baseline
    # --------------------------------------------------------

    baseline = evaluate_baseline(labels)

    print("\nMAJORITY BASELINE")

    print(
        json.dumps(
            baseline,
            indent=4
        )
    )

    # --------------------------------------------------------
    # Grouped cross-validation
    # --------------------------------------------------------

    predictions, probabilities, fold_metrics = (
        run_grouped_cv(
            features,
            labels,
            groups,
            metadata
        )
    )

    # --------------------------------------------------------
    # Overall evaluation
    # --------------------------------------------------------

    model_metrics, cm = evaluate_results(
        labels,
        predictions,
        probabilities
    )

    # --------------------------------------------------------
    # Save predictions
    # --------------------------------------------------------

    prediction_df = metadata[
        ["ID", "Label", "Image_Hash"]
    ].copy()

    prediction_df["Evaluation_Label"] = labels

    prediction_df["Predicted_Label"] = predictions

    prediction_df["Correct"] = (
        labels == predictions
    )

    prediction_df["Probability_Fake"] = (
        probabilities[:, 0]
    )

    prediction_df["Probability_Real"] = (
        probabilities[:, 1]
    )

    prediction_df.to_csv(
        OUTPUT / "grouped_cv_predictions.csv",
        index=False
    )

    fold_metrics.to_csv(
        OUTPUT / "grouped_cv_fold_metrics.csv",
        index=False
    )

    summary = pd.DataFrame([
        baseline,
        model_metrics
    ])

    summary.to_csv(
        OUTPUT / "grouped_cv_summary.csv",
        index=False
    )

    # --------------------------------------------------------
    # Save report
    # --------------------------------------------------------

    report = []

    report.append(
        "IMAGE-GROUPED MULTIMODAL CROSS-VALIDATION"
    )

    report.append("=" * 60)

    report.append(
        "\nDataset size: 105"
    )

    report.append(
        f"\nUnique image groups: {len(np.unique(groups))}"
    )

    report.append(
        "\nBinary labels: 0=Fake, 1=Real"
    )

    report.append(
        "\nEvaluation: StratifiedGroupKFold, 5 folds"
    )

    report.append(
        "\nFeature scaling: fitted within training folds"
    )

    report.append(
        "\nEarly stopping: group-aware internal validation"
    )

    report.append(
        "\nImage leakage: checked for every outer fold"
    )

    report.append("\n\nMETRICS")

    for key, value in model_metrics.items():

        if key != "Model":

            report.append(
                f"{key}: {value:.6f}"
            )

    report.append("\n\nMAJORITY BASELINE")

    for key, value in baseline.items():

        if key != "Model":

            report.append(
                f"{key}: {value:.6f}"
            )

    report.append("\n\nCONFUSION MATRIX")

    report.append(str(cm))

    report.append(
        "\n\nResults are exploratory cross-validation estimates."
    )

    report.append(
        "\nThey are not independent held-out test results."
    )

    with open(
        OUTPUT / "grouped_cv_report.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write("\n".join(report))

    print("\n" + "=" * 65)

    print("GROUPED CROSS-VALIDATION COMPLETED")

    print("=" * 65)

    print("\nResults:", OUTPUT)

    print("\nModels:", MODEL_OUTPUT)


if __name__ == "__main__":

    main()