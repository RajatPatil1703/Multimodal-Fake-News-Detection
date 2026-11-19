# ============================================================
# DEEP LEARNING ARCHITECTURE COMPARISON
# MULTI-FAKE-DETECTIVE DATASET
#
# Models:
# 1. Text-only neural network
# 2. Image-only neural network
# 3. Multimodal concatenation MLP
# 4. Attention-based multimodal fusion
#
# Evaluation:
# StratifiedGroupKFold - 5 folds
# Grouping by identical image SHA-256 hashes
#
# ============================================================

import gc
import json
import random
import joblib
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

OUTPUT = RESULTS / "dl_model_comparison"

MODEL_OUTPUT = (
    ROOT / "models/recent_datasets/dl_model_comparison"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

MODEL_OUTPUT.mkdir(parents=True, exist_ok=True)


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

SEED = 42

N_SPLITS = 5

MAX_EPOCHS = 150

PATIENCE = 15

BATCH_SIZE = 16

LEARNING_RATE = 0.0005

WEIGHT_DECAY = 0.02

DROPOUT = 0.40

HIDDEN_DIM = 128

NUM_CLASSES = 2


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True

    torch.backends.cudnn.benchmark = False


# ============================================================
# MODEL 1: TEXT-ONLY NEURAL NETWORK
# ============================================================

class TextOnlyModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(768, 128),

            nn.ReLU(),

            nn.BatchNorm1d(128),

            nn.Dropout(DROPOUT),

            nn.Linear(128, 64),

            nn.ReLU(),

            nn.Dropout(DROPOUT),

            nn.Linear(64, NUM_CLASSES)

        )

    def forward(self, text):

        return self.network(text)


# ============================================================
# MODEL 2: IMAGE-ONLY NEURAL NETWORK
# ============================================================

class ImageOnlyModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(512, 128),

            nn.ReLU(),

            nn.BatchNorm1d(128),

            nn.Dropout(DROPOUT),

            nn.Linear(128, 64),

            nn.ReLU(),

            nn.Dropout(DROPOUT),

            nn.Linear(64, NUM_CLASSES)

        )

    def forward(self, image):

        return self.network(image)


# ============================================================
# MODEL 3: MULTIMODAL CONCATENATION
# ============================================================

class ConcatenationFusionModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(1280, 256),

            nn.ReLU(),

            nn.BatchNorm1d(256),

            nn.Dropout(DROPOUT),

            nn.Linear(256, 128),

            nn.ReLU(),

            nn.Dropout(DROPOUT),

            nn.Linear(128, 64),

            nn.ReLU(),

            nn.Dropout(DROPOUT),

            nn.Linear(64, NUM_CLASSES)

        )

    def forward(self, text, image):

        combined = torch.cat(
            [text, image],
            dim=1
        )

        return self.network(combined)


# ============================================================
# MODEL 4: ATTENTION-BASED MULTIMODAL FUSION
# ============================================================

class AttentionFusionModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.text_projection = nn.Sequential(

            nn.Linear(768, HIDDEN_DIM),

            nn.LayerNorm(HIDDEN_DIM),

            nn.ReLU()

        )

        self.image_projection = nn.Sequential(

            nn.Linear(512, HIDDEN_DIM),

            nn.LayerNorm(HIDDEN_DIM),

            nn.ReLU()

        )

        self.attention = nn.MultiheadAttention(

            embed_dim=HIDDEN_DIM,

            num_heads=4,

            dropout=0.2,

            batch_first=True

        )

        self.norm1 = nn.LayerNorm(HIDDEN_DIM)

        self.feed_forward = nn.Sequential(

            nn.Linear(HIDDEN_DIM, 256),

            nn.ReLU(),

            nn.Dropout(DROPOUT),

            nn.Linear(256, HIDDEN_DIM)

        )

        self.norm2 = nn.LayerNorm(HIDDEN_DIM)

        self.classifier = nn.Sequential(

            nn.Linear(HIDDEN_DIM, 64),

            nn.ReLU(),

            nn.Dropout(DROPOUT),

            nn.Linear(64, NUM_CLASSES)

        )

    def forward(self, text, image):

        text_vector = self.text_projection(text)

        image_vector = self.image_projection(image)

        # Two modality-level tokens:
        # Token 1 = Text
        # Token 2 = Image

        tokens = torch.stack(
            [text_vector, image_vector],
            dim=1
        )

        attention_output, _ = self.attention(
            tokens,
            tokens,
            tokens,
            need_weights=False
        )

        tokens = self.norm1(
            tokens + attention_output
        )

        feed_forward_output = self.feed_forward(
            tokens
        )

        tokens = self.norm2(
            tokens + feed_forward_output
        )

        fused = tokens.mean(dim=1)

        return self.classifier(fused)


# ============================================================
# MODEL REGISTRY
# ============================================================

MODEL_CONFIGS = {

    "text_only": {
        "class": TextOnlyModel,
        "modalities": ["text"]
    },

    "image_only": {
        "class": ImageOnlyModel,
        "modalities": ["image"]
    },

    "multimodal_concat": {
        "class": ConcatenationFusionModel,
        "modalities": ["text", "image"]
    },

    "multimodal_attention": {
        "class": AttentionFusionModel,
        "modalities": ["text", "image"]
    }

}


# ============================================================
# LOAD DATA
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
    # Validate feature dimensions and alignment
    # --------------------------------------------------------

    if not np.array_equal(text_ids, image_ids):

        raise ValueError(
            "Text and image IDs do not match."
        )

    if not np.array_equal(
        text_ids,
        metadata["ID"].to_numpy()
    ):

        raise ValueError(
            "Feature metadata IDs do not match."
        )

    if text_features.shape[1] != 768:

        raise ValueError(
            "Expected 768 text features."
        )

    if image_features.shape[1] != 512:

        raise ValueError(
            "Expected 512 image features."
        )

    # --------------------------------------------------------
    # Map approved image hashes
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

    approved = review[
        review["Review_Decision"] == "KEEP"
    ].copy()

    hash_counts = (
        approved.groupby("ID")["Image_Hash"]
        .nunique()
    )

    if (hash_counts > 1).any():

        raise ValueError(
            "An article has multiple approved image hashes."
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

    metadata["Image_Hash"] = metadata[
        "ID"
    ].map(hash_mapping)

    if metadata["Image_Hash"].isna().any():

        raise ValueError(
            "Some samples have no approved image hash."
        )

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
    # Feature validation
    # --------------------------------------------------------

    if not np.isfinite(text_features).all():

        raise ValueError(
            "Invalid text features detected."
        )

    if not np.isfinite(image_features).all():

        raise ValueError(
            "Invalid image features detected."
        )

    groups = metadata[
        "Image_Hash"
    ].to_numpy()

    print("\nDATASET SUMMARY")

    print("Samples:", len(labels))

    print("Text feature dimensions:", text_features.shape[1])

    print("Image feature dimensions:", image_features.shape[1])

    print("Unique image groups:", len(np.unique(groups)))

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

    return (
        text_features.astype(np.float32),
        image_features.astype(np.float32),
        labels,
        groups,
        metadata
    )


# ============================================================
# CLASS WEIGHTS
# ============================================================

def get_class_weights(labels):

    counts = np.bincount(
        labels,
        minlength=NUM_CLASSES
    )

    if np.any(counts == 0):

        raise ValueError(
            "A training split is missing a class."
        )

    weights = len(labels) / (
        NUM_CLASSES * counts
    )

    return torch.tensor(
        weights,
        dtype=torch.float32,
        device=DEVICE
    )


# ============================================================
# PREPARE MODEL INPUTS
# ============================================================

def prepare_inputs(
    model_name,
    text_features,
    image_features
):

    if model_name == "text_only":

        return [text_features]

    if model_name == "image_only":

        return [image_features]

    return [
        text_features,
        image_features
    ]


# ============================================================
# MODEL FORWARD
# ============================================================

def forward_model(model, model_name, inputs):

    if model_name == "text_only":

        return model(inputs[0])

    if model_name == "image_only":

        return model(inputs[0])

    return model(
        inputs[0],
        inputs[1]
    )


# ============================================================
# TRAIN ONE MODEL
# ============================================================

def train_model(
    model_name,
    train_inputs,
    train_labels,
    validation_inputs=None,
    validation_labels=None,
    use_early_stopping=True,
    max_epochs=MAX_EPOCHS
):

    model_class = MODEL_CONFIGS[
        model_name
    ]["class"]

    model = model_class().to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=5
    )

    criterion = nn.CrossEntropyLoss(
        weight=get_class_weights(train_labels)
    )

    train_tensors = [

        torch.tensor(
            feature,
            dtype=torch.float32,
            device=DEVICE
        )

        for feature in train_inputs

    ]

    train_y = torch.tensor(
        train_labels,
        dtype=torch.long,
        device=DEVICE
    )

    if use_early_stopping:

        validation_tensors = [

            torch.tensor(
                feature,
                dtype=torch.float32,
                device=DEVICE
            )

            for feature in validation_inputs

        ]

        validation_y = torch.tensor(
            validation_labels,
            dtype=torch.long,
            device=DEVICE
        )

    best_loss = float("inf")

    best_state = None

    best_epoch = 1

    patience_counter = 0

    history = []

    for epoch in range(max_epochs):

        model.train()

        permutation = torch.randperm(
            len(train_y),
            device=DEVICE
        )

        total_loss = 0.0

        for start in range(
            0,
            len(train_y),
            BATCH_SIZE
        ):

            indices = permutation[
                start:start + BATCH_SIZE
            ]

            batch_inputs = [

                feature[indices]

                for feature in train_tensors

            ]

            batch_labels = train_y[indices]

            optimizer.zero_grad()

            outputs = forward_model(
                model,
                model_name,
                batch_inputs
            )

            loss = criterion(
                outputs,
                batch_labels
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            total_loss += (
                loss.item() * len(indices)
            )

        training_loss = (
            total_loss / len(train_y)
        )

        validation_loss = np.nan

        if use_early_stopping:

            model.eval()

            with torch.no_grad():

                validation_outputs = forward_model(
                    model,
                    model_name,
                    validation_tensors
                )

                validation_loss = criterion(
                    validation_outputs,
                    validation_y
                ).item()

            scheduler.step(validation_loss)

            history.append({

                "Epoch": epoch + 1,

                "Training_Loss": training_loss,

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

                "Training_Loss": training_loss,

                "Validation_Loss": np.nan

            })

    if use_early_stopping:

        if best_state is None:

            raise RuntimeError(
                "No best model checkpoint was selected."
            )

        model.load_state_dict(best_state)

    return (
        model,
        best_epoch,
        pd.DataFrame(history)
    )


# ============================================================
# PREDICTION
# ============================================================

def predict_model(
    model,
    model_name,
    inputs
):

    model.eval()

    tensors = [

        torch.tensor(
            feature,
            dtype=torch.float32,
            device=DEVICE
        )

        for feature in inputs

    ]

    with torch.no_grad():

        outputs = forward_model(
            model,
            model_name,
            tensors
        )

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

    probabilities = probabilities.cpu().numpy()

    predictions = probabilities.argmax(
        axis=1
    )

    return predictions, probabilities


# ============================================================
# GROUPED CROSS-VALIDATION
# ============================================================

def run_model_cv(
    model_name,
    text_features,
    image_features,
    labels,
    groups,
    metadata
):

    print("\n" + "=" * 70)

    print("MODEL:", model_name.upper())

    print("=" * 70)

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

    model_directory = MODEL_OUTPUT / model_name

    model_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    for fold, (
        train_indices,
        test_indices
    ) in enumerate(

        splitter.split(
            text_features,
            labels,
            groups
        ),

        start=1

    ):

        print(
            f"\nFold {fold}/{N_SPLITS}"
        )

        set_seed(
            SEED + fold
        )

        # ----------------------------------------------------
        # Outer split
        # ----------------------------------------------------

        X_text_train = text_features[
            train_indices
        ]

        X_image_train = image_features[
            train_indices
        ]

        y_train = labels[
            train_indices
        ]

        X_text_test = text_features[
            test_indices
        ]

        X_image_test = image_features[
            test_indices
        ]

        y_test = labels[
            test_indices
        ]

        train_groups = groups[
            train_indices
        ]

        test_groups = groups[
            test_indices
        ]

        overlap = set(
            train_groups
        ).intersection(
            set(test_groups)
        )

        if overlap:

            raise RuntimeError(
                f"Image leakage in {model_name}, fold {fold}"
            )

        print(
            "Training samples:",
            len(train_indices)
        )

        print(
            "Testing samples:",
            len(test_indices)
        )

        # ----------------------------------------------------
        # Inner group-aware validation
        # ----------------------------------------------------

        inner_splitter = StratifiedGroupKFold(
            n_splits=4,
            shuffle=True,
            random_state=SEED + fold
        )

        inner_train, inner_validation = next(
            inner_splitter.split(
                X_text_train,
                y_train,
                train_groups
            )
        )

        # ----------------------------------------------------
        # Fit scalers on inner training only
        # ----------------------------------------------------

        text_scaler_inner = StandardScaler()

        image_scaler_inner = StandardScaler()

        text_inner_train = (
            text_scaler_inner.fit_transform(
                X_text_train[inner_train]
            ).astype(np.float32)
        )

        image_inner_train = (
            image_scaler_inner.fit_transform(
                X_image_train[inner_train]
            ).astype(np.float32)
        )

        text_inner_validation = (
            text_scaler_inner.transform(
                X_text_train[inner_validation]
            ).astype(np.float32)
        )

        image_inner_validation = (
            image_scaler_inner.transform(
                X_image_train[inner_validation]
            ).astype(np.float32)
        )

        y_inner_train = y_train[
            inner_train
        ]

        y_inner_validation = y_train[
            inner_validation
        ]

        # ----------------------------------------------------
        # Select modalities
        # ----------------------------------------------------

        inner_train_inputs = prepare_inputs(
            model_name,
            text_inner_train,
            image_inner_train
        )

        inner_validation_inputs = prepare_inputs(
            model_name,
            text_inner_validation,
            image_inner_validation
        )

        # ----------------------------------------------------
        # Early stopping
        # ----------------------------------------------------

        validation_model, best_epoch, history = train_model(

            model_name,

            inner_train_inputs,

            y_inner_train,

            inner_validation_inputs,

            y_inner_validation,

            use_early_stopping=True

        )

        history.to_csv(

            OUTPUT / f"{model_name}_fold_{fold}_history.csv",

            index=False

        )

        print(
            "Selected epochs:",
            best_epoch
        )

        del validation_model

        gc.collect()

        if DEVICE.type == "cuda":

            torch.cuda.empty_cache()

        # ----------------------------------------------------
        # Refit scalers on complete outer training fold
        # ----------------------------------------------------

        text_scaler = StandardScaler()

        image_scaler = StandardScaler()

        text_train_scaled = (
            text_scaler.fit_transform(
                X_text_train
            ).astype(np.float32)
        )

        image_train_scaled = (
            image_scaler.fit_transform(
                X_image_train
            ).astype(np.float32)
        )

        text_test_scaled = (
            text_scaler.transform(
                X_text_test
            ).astype(np.float32)
        )

        image_test_scaled = (
            image_scaler.transform(
                X_image_test
            ).astype(np.float32)
        )

        # ----------------------------------------------------
        # Train final fold model
        # ----------------------------------------------------

        final_train_inputs = prepare_inputs(
            model_name,
            text_train_scaled,
            image_train_scaled
        )

        final_test_inputs = prepare_inputs(
            model_name,
            text_test_scaled,
            image_test_scaled
        )

        final_model, _, _ = train_model(

            model_name,

            final_train_inputs,

            y_train,

            max_epochs=best_epoch,

            use_early_stopping=False

        )

        # ----------------------------------------------------
        # Outer test evaluation
        # ----------------------------------------------------

        predictions, probabilities = predict_model(

            final_model,

            model_name,

            final_test_inputs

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

        precision, recall, f1, _ = (
            precision_recall_fscore_support(

                y_test,

                predictions,

                labels=[0, 1],

                zero_division=0

            )
        )

        fold_results.append({

            "Model": model_name,

            "Fold": fold,

            "Training_Samples": len(train_indices),

            "Testing_Samples": len(test_indices),

            "Accuracy": accuracy,

            "Balanced_Accuracy": balanced_accuracy,

            "Fake_Precision": precision[0],

            "Fake_Recall": recall[0],

            "Fake_F1": f1[0],

            "Real_F1": f1[1],

            "Selected_Epochs": best_epoch,

            "Image_Group_Overlap": len(overlap)

        })

        print(
            "Accuracy:",
            round(accuracy, 4)
        )

        print(
            "Balanced Accuracy:",
            round(balanced_accuracy, 4)
        )

        print(
            "Fake Recall:",
            round(recall[0], 4)
        )

        # ----------------------------------------------------
        # Save fold checkpoint and scalers
        # ----------------------------------------------------

        torch.save(

            {

                "model_name": model_name,

                "model_state_dict": final_model.state_dict(),

                "selected_epochs": best_epoch,

                "fold": fold,

                "seed": SEED,

                "text_features": 768,

                "image_features": 512

            },

            model_directory / f"fold_{fold}.pth"

        )

        joblib.dump(

            text_scaler,

            model_directory / f"fold_{fold}_text_scaler.pkl"

        )

        joblib.dump(

            image_scaler,

            model_directory / f"fold_{fold}_image_scaler.pkl"

        )

        del final_model

        gc.collect()

        if DEVICE.type == "cuda":

            torch.cuda.empty_cache()

    if np.any(oof_predictions < 0):

        raise RuntimeError(
            f"Missing predictions for {model_name}"
        )

    if not np.isfinite(oof_probabilities).all():

        raise RuntimeError(
            f"Invalid probabilities for {model_name}"
        )

    return (
        oof_predictions,
        oof_probabilities,
        pd.DataFrame(fold_results)
    )


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    model_name,
    labels,
    predictions,
    probabilities
):

    precision, recall, f1, support = (
        precision_recall_fscore_support(

            labels,

            predictions,

            labels=[0, 1],

            zero_division=0

        )
    )

    fake_probabilities = probabilities[:, 0]

    return {

        "Model": model_name,

        "Accuracy": accuracy_score(
            labels,
            predictions
        ),

        "Balanced_Accuracy": balanced_accuracy_score(
            labels,
            predictions
        ),

        "Macro_F1": f1.mean(),

        "Fake_Precision": precision[0],

        "Fake_Recall": recall[0],

        "Fake_F1": f1[0],

        "Real_Precision": precision[1],

        "Real_Recall": recall[1],

        "Real_F1": f1[1],

        "ROC_AUC": roc_auc_score(
            labels == 0,
            fake_probabilities
        ),

        "Fake_Average_Precision": average_precision_score(
            labels == 0,
            fake_probabilities
        )

    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)

    print("DEEP LEARNING ARCHITECTURE COMPARISON")

    print("=" * 70)

    print("Device:", DEVICE)

    if DEVICE.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    (
        text_features,
        image_features,
        labels,
        groups,
        metadata
    ) = load_data()

    all_metrics = []

    all_fold_metrics = []

    for model_name in MODEL_CONFIGS:

        (
            predictions,
            probabilities,
            fold_metrics
        ) = run_model_cv(

            model_name,

            text_features,

            image_features,

            labels,

            groups,

            metadata

        )

        metrics = calculate_metrics(

            model_name,

            labels,

            predictions,

            probabilities

        )

        all_metrics.append(metrics)

        all_fold_metrics.append(fold_metrics)

        # ----------------------------------------------------
        # Save OOF predictions
        # ----------------------------------------------------

        prediction_df = metadata[
            ["ID", "Label", "Image_Hash"]
        ].copy()

        prediction_df["Actual_Binary_Label"] = labels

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

            OUTPUT / f"{model_name}_predictions.csv",

            index=False

        )

        # ----------------------------------------------------
        # Save confusion matrix
        # ----------------------------------------------------

        cm = confusion_matrix(

            labels,

            predictions,

            labels=[0, 1]

        )

        pd.DataFrame(

            cm,

            index=["Actual Fake", "Actual Real"],

            columns=["Predicted Fake", "Predicted Real"]

        ).to_csv(

            OUTPUT / f"{model_name}_confusion_matrix.csv"

        )

        # ----------------------------------------------------
        # Save classification report
        # ----------------------------------------------------

        report = classification_report(

            labels,

            predictions,

            labels=[0, 1],

            target_names=["Fake", "Real"],

            zero_division=0

        )

        with open(

            OUTPUT / f"{model_name}_classification_report.txt",

            "w",

            encoding="utf-8"

        ) as file:

            file.write(report)

        print("\nMODEL SUMMARY:", model_name)

        print(
            json.dumps(
                metrics,
                indent=4
            )
        )

    # --------------------------------------------------------
    # Combined results
    # --------------------------------------------------------

    comparison = pd.DataFrame(
        all_metrics
    )

    comparison.to_csv(

        OUTPUT / "dl_model_comparison.csv",

        index=False

    )

    combined_folds = pd.concat(
        all_fold_metrics,
        ignore_index=True
    )

    combined_folds.to_csv(

        OUTPUT / "dl_model_fold_comparison.csv",

        index=False

    )

    print("\n" + "=" * 70)

    print("FINAL DEEP LEARNING COMPARISON")

    print("=" * 70)

    print(

        comparison.to_string(
            index=False
        )

    )

    print("\nResults saved to:")

    print(OUTPUT)

    print("\nModel checkpoints saved to:")

    print(MODEL_OUTPUT)

    print("\nEXPERIMENT COMPLETED SUCCESSFULLY")


if __name__ == "__main__":

    main()