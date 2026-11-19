# ============================================================
# DEBERTA-V3-BASE: ENGLISH NEWS CLASSIFIER
# ============================================================
# Dataset: Fakeddit
# Class 0: Fake News
# Class 1: Real News
#
# Encoder: DeBERTa-v3-base
# Strategy: Freeze first 8 layers, fine-tune last 4
# Training: Mixed precision + gradient accumulation
#
# Existing project models are NOT modified.
# Test dataset is NOT used during training.
# ============================================================

import os
from pyexpat import model
import random
import json
from pathlib import Path
from xml.parsers.expat import model

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from transformers import AutoTokenizer, AutoModel

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report
)


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TRAIN_FILE = PROJECT_ROOT / "dataset" / "multimodal_train.csv"
VAL_FILE = PROJECT_ROOT / "dataset" / "multimodal_val.csv"

BASE_MODEL_DIR = (
    PROJECT_ROOT
    / "models"
    / "english_verification"
    / "deberta-v3-base"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "models"
    / "english_verification"
    / "classifier"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "english_verification"
)

MAX_LENGTH = 128

BATCH_SIZE = 4
GRADIENT_ACCUMULATION = 4

EPOCHS = 5
LEARNING_RATE = 1e-5
WEIGHT_DECAY = 0.01

PATIENCE = 2
NUM_WORKERS = 0

NUM_CLASSES = 2

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

USE_AMP = DEVICE.type == "cuda"


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# DATASET
# ============================================================

class NewsDataset(Dataset):

    def __init__(self, dataframe):

        self.texts = dataframe["title"].astype(str).tolist()

        self.labels = dataframe["label"].astype(int).tolist()

    def __len__(self):

        return len(self.texts)

    def __getitem__(self, index):

        return self.texts[index], self.labels[index]


# ============================================================
# BATCH TOKENIZATION
# ============================================================

def create_collate_function(tokenizer):

    def collate(batch):

        texts = [item[0] for item in batch]

        labels = [item[1] for item in batch]

        encoded = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

        return (
            encoded["input_ids"],
            encoded["attention_mask"],
            torch.tensor(labels, dtype=torch.long)
        )

    return collate


# ============================================================
# MODEL ARCHITECTURE
# ============================================================

class DebertaNewsClassifier(nn.Module):

    def __init__(self, model_directory):

        super().__init__()

        print("\nLoading pretrained DeBERTa encoder...")

        self.encoder = AutoModel.from_pretrained(
            str(model_directory),
            local_files_only=True
        )

        hidden_size = self.encoder.config.hidden_size

        # Freeze the entire pretrained encoder first.

        for parameter in self.encoder.parameters():

            parameter.requires_grad = False

        # Unfreeze the final four Transformer layers.

        transformer_layers = self.encoder.encoder.layer

        for layer in transformer_layers[-4:]:

            for parameter in layer.parameters():

                parameter.requires_grad = True

        # Classification head.

        self.classifier = nn.Sequential(

            nn.Dropout(0.3),

            nn.Linear(hidden_size, 256),

            nn.GELU(),

            nn.Dropout(0.3),

            nn.Linear(256, NUM_CLASSES)

        )

        print("DeBERTa encoder initialized.")

        print("Trainable Transformer layers: 4 / 12")

    def forward(self, input_ids, attention_mask):

        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        # CLS representation.

        pooled_output = outputs.last_hidden_state[:, 0, :]

        logits = self.classifier(pooled_output)

        return logits


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(labels, predictions):

    accuracy = accuracy_score(labels, predictions)

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            labels,
            predictions,
            average="macro",
            zero_division=0
        )
    )

    return {
        "accuracy": accuracy,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1
    }


# ============================================================
# TRAINING EPOCH
# ============================================================

def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    scaler,
    epoch
):

    model.train()

    optimizer.zero_grad(set_to_none=True)

    total_loss = 0.0

    all_labels = []
    all_predictions = []

    total_batches = len(loader)

    for batch_index, batch in enumerate(loader):

        input_ids, attention_mask, labels = batch

        input_ids = input_ids.to(DEVICE)

        attention_mask = attention_mask.to(DEVICE)

        labels = labels.to(DEVICE)

        with torch.amp.autocast(
            device_type=DEVICE.type,
            dtype=torch.float16,
            enabled=USE_AMP
        ):

            logits = model(
                input_ids,
                attention_mask
            )

            loss = criterion(logits, labels)

            scaled_loss = loss / GRADIENT_ACCUMULATION

        scaler.scale(scaled_loss).backward()

        should_update = (
            (batch_index + 1) % GRADIENT_ACCUMULATION == 0
            or batch_index + 1 == total_batches
        )

        if should_update:

            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            scaler.step(optimizer)

            scaler.update()

            optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item()

        predictions = torch.argmax(logits, dim=1)

        all_labels.extend(labels.cpu().tolist())

        all_predictions.extend(predictions.cpu().tolist())

        if (batch_index + 1) % 200 == 0:

            print(
                f"Epoch {epoch} | "
                f"Batch {batch_index + 1}/{total_batches} | "
                f"Loss: {loss.item():.4f}"
            )

    metrics = calculate_metrics(
        all_labels,
        all_predictions
    )

    metrics["loss"] = total_loss / total_batches

    return metrics


# ============================================================
# VALIDATION
# ============================================================

def validate_model(model, loader, criterion):

    model.eval()

    total_loss = 0.0

    all_labels = []
    all_predictions = []

    with torch.inference_mode():

        for batch in loader:

            input_ids, attention_mask, labels = batch

            input_ids = input_ids.to(DEVICE)

            attention_mask = attention_mask.to(DEVICE)

            labels = labels.to(DEVICE)

            with torch.amp.autocast(
                device_type=DEVICE.type,
                dtype=torch.float16,
                enabled=USE_AMP
            ):

                logits = model(
                    input_ids,
                    attention_mask
                )

                loss = criterion(logits, labels)

            total_loss += loss.item()

            predictions = torch.argmax(logits, dim=1)

            all_labels.extend(labels.cpu().tolist())

            all_predictions.extend(
                predictions.cpu().tolist()
            )

    metrics = calculate_metrics(
        all_labels,
        all_predictions
    )

    metrics["loss"] = total_loss / len(loader)

    return metrics, all_labels, all_predictions


# ============================================================
# SAVE TRAINABLE PARAMETERS
# ============================================================

def save_checkpoint(model, epoch, validation_metrics):

    trainable_state = {

        name: parameter.detach().cpu().clone()

        for name, parameter in model.named_parameters()

        if parameter.requires_grad

    }

    checkpoint = {

        "epoch": epoch,

        "model_name": "microsoft/deberta-v3-base",

        "max_length": MAX_LENGTH,

        "hidden_size": model.encoder.config.hidden_size,

        "num_classes": NUM_CLASSES,

        "class_mapping": {
            0: "Fake News",
            1: "Real News"
        },

        "trainable_state": trainable_state,

        "validation_metrics": validation_metrics

    }

    checkpoint_path = OUTPUT_DIR / "best_model.pth"

    torch.save(checkpoint, checkpoint_path)

    print("\nBest model checkpoint saved.")

    print("Path:", checkpoint_path)


# ============================================================
# MAIN
# ============================================================

def main():

    set_seed(SEED)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("\n============================================")

    print("      DEBERTA ENGLISH NEWS TRAINING")

    print("============================================")

    print("Device:", DEVICE)

    print("Mixed precision:", USE_AMP)

    print("Batch size:", BATCH_SIZE)

    print("Gradient accumulation:", GRADIENT_ACCUMULATION)

    print("Maximum sequence length:", MAX_LENGTH)

    print("Epochs:", EPOCHS)

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    print("\nLoading training and validation datasets...")

    train_df = pd.read_csv(TRAIN_FILE)

    val_df = pd.read_csv(VAL_FILE)

    required_columns = {"title", "label"}

    if not required_columns.issubset(train_df.columns):

        raise ValueError("Training dataset columns are invalid.")

    if not required_columns.issubset(val_df.columns):

        raise ValueError("Validation dataset columns are invalid.")

    for dataframe in (train_df, val_df):

        dataframe.dropna(
            subset=["title", "label"],
            inplace=True
        )

        dataframe["title"] = (
            dataframe["title"].astype(str).str.strip()
        )

        dataframe.drop(
            dataframe[
                dataframe["title"].str.len() == 0
            ].index,
            inplace=True
        )

    if not set(train_df["label"].unique()).issubset({0, 1}):

        raise ValueError("Unexpected training labels.")

    if not set(val_df["label"].unique()).issubset({0, 1}):

        raise ValueError("Unexpected validation labels.")

    print("Training samples:", len(train_df))

    print("Validation samples:", len(val_df))

    print("\nTraining label distribution:")

    print(train_df["label"].value_counts().sort_index())

    # --------------------------------------------------------
    # TOKENIZER
    # --------------------------------------------------------

    print("\nLoading local tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        str(BASE_MODEL_DIR),
        local_files_only=True
    )

    # --------------------------------------------------------
    # DATA LOADERS
    # --------------------------------------------------------

    train_dataset = NewsDataset(train_df)

    val_dataset = NewsDataset(val_df)

    collate_fn = create_collate_function(tokenizer)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=USE_AMP,
        collate_fn=collate_fn
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=USE_AMP,
        collate_fn=collate_fn
    )

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model = DebertaNewsClassifier(
    BASE_MODEL_DIR
    )

    # Keep trainable model parameters in FP32.
    # FP16 is applied dynamically through autocast.
    model = model.to(
        device=DEVICE,
    dtype=torch.float32
    )

    print(
        "Trainable parameter dtype:",
        next(
            p.dtype
            for p in model.parameters()
            if p.requires_grad
        )
    )


    assert all(
        p.dtype == torch.float32
        for p in model.parameters()
        if p.requires_grad
    ), "Trainable parameters must be FP32."

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("\nTotal parameters:", f"{total_parameters:,}")

    print(
        "Trainable parameters:",
        f"{trainable_parameters:,}"
    )

    # --------------------------------------------------------
    # CLASS WEIGHTS
    # --------------------------------------------------------

    label_counts = train_df["label"].value_counts()

    class_weights = torch.tensor(
        [
            len(train_df) / (2 * label_counts[0]),
            len(train_df) / (2 * label_counts[1])
        ],
        dtype=torch.float32,
        device=DEVICE
    )

    print("\nClass weights:", class_weights.tolist())

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    # --------------------------------------------------------
    # OPTIMIZER
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        filter(
            lambda parameter: parameter.requires_grad,
            model.parameters()
        ),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=USE_AMP
    )

    # --------------------------------------------------------
    # TRAINING LOOP
    # --------------------------------------------------------

    history = []

    best_validation_loss = float("inf")

    patience_counter = 0

    for epoch in range(1, EPOCHS + 1):

        print("\n============================================")

        print(f"                  EPOCH {epoch}")

        print("============================================")

        train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            scaler,
            epoch
        )

        val_metrics, val_labels, val_predictions = (
            validate_model(
                model,
                val_loader,
                criterion
            )
        )

        print("\nTRAINING RESULTS")

        for key, value in train_metrics.items():

            print(f"{key}: {value:.4f}")

        print("\nVALIDATION RESULTS")

        for key, value in val_metrics.items():

            print(f"{key}: {value:.4f}")

        history.append({

            "epoch": epoch,

            **{
                f"train_{key}": value
                for key, value in train_metrics.items()
            },

            **{
                f"val_{key}": value
                for key, value in val_metrics.items()
            }

        })

        pd.DataFrame(history).to_csv(
            RESULTS_DIR / "training_history.csv",
            index=False
        )

        # ----------------------------------------------------
        # CHECKPOINT SELECTION
        # ----------------------------------------------------

        if val_metrics["loss"] < best_validation_loss:

            best_validation_loss = val_metrics["loss"]

            patience_counter = 0

            save_checkpoint(
                model,
                epoch,
                val_metrics
            )

        else:

            patience_counter += 1

            print(
                f"\nEarly stopping patience: "
                f"{patience_counter}/{PATIENCE}"
            )

        if patience_counter >= PATIENCE:

            print("\nEarly stopping activated.")

            break

        if torch.cuda.is_available():

            torch.cuda.empty_cache()

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    history_df = pd.DataFrame(history)

    history_df.to_csv(
        RESULTS_DIR / "training_history.csv",
        index=False
    )

    summary = {

        "model": "DeBERTa-v3-base",

        "training_samples": len(train_df),

        "validation_samples": len(val_df),

        "best_validation_loss": best_validation_loss,

        "epochs_completed": len(history),

        "maximum_sequence_length": MAX_LENGTH,

        "trainable_transformer_layers": 4,

        "test_dataset_used": False

    }

    with open(
        RESULTS_DIR / "training_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\n============================================")

    print("       TRAINING COMPLETED")

    print("============================================")

    print("Best validation loss:", best_validation_loss)

    print("Checkpoint:", OUTPUT_DIR / "best_model.pth")

    print("History:", RESULTS_DIR / "training_history.csv")

    print("Test dataset was not used.")

    print("\nExisting project checkpoints remain untouched.")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()