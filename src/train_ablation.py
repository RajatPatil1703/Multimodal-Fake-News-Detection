import torch
import torch.nn as nn
import pandas as pd

from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from tqdm import tqdm

from device import DEVICE, USE_AMP
from tokenizer import TextTokenizer
from ablation_models import TextOnlyModel


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results" / "ablation"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
EPOCHS = 15

LEARNING_RATE = 0.0005
WEIGHT_DECAY = 0.0001

MAX_LENGTH = 40
PATIENCE = 4

TOKENIZER_PATH = MODEL_DIR / "expanded_tokenizer.pkl"
MODEL_PATH = MODEL_DIR / "text_only_model.pth"
HISTORY_PATH = RESULTS_DIR / "text_only_history.csv"


# ============================================================
# TEXT-ONLY DATASET
# ============================================================

class TextOnlyDataset(Dataset):

    def __init__(self, csv_file):

        self.data = pd.read_csv(csv_file)

        self.data["title"] = (
            self.data["title"]
            .fillna("")
            .astype(str)
        )

    def __len__(self):

        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        text = row["title"]

        label = torch.tensor(
            int(row["label"]),
            dtype=torch.long
        )

        return {
            "text": text,
            "label": label
        }


# ============================================================
# TEXT COLLATION
# ============================================================

def collate_fn(batch, tokenizer):

    texts = []

    for item in batch:

        text = tokenizer.encode(item["text"])

        padding = torch.zeros(
            max(0, MAX_LENGTH - len(text)),
            dtype=torch.long
        )

        text = torch.cat(
            [text, padding]
        )[:MAX_LENGTH]

        texts.append(text)

    texts = torch.stack(texts)

    labels = torch.stack([
        item["label"] for item in batch
    ])

    return texts, labels


# ============================================================
# MODEL EVALUATION
# ============================================================

def evaluate(model, loader, criterion):

    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():

        for texts, labels in loader:

            texts = texts.to(
                DEVICE,
                non_blocking=True
            )

            labels = labels.to(
                DEVICE,
                non_blocking=True
            )

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=USE_AMP
            ):

                outputs = model(texts)

                loss = criterion(
                    outputs,
                    labels
                )

            total_loss += loss.item()

            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

    accuracy = 100 * correct / total

    average_loss = total_loss / len(loader)

    return average_loss, accuracy


# ============================================================
# MAIN TRAINING
# ============================================================

def main():

    print("\n===================================")
    print("       TEXT-ONLY BiLSTM TRAINING")
    print("===================================")

    print("Device:", DEVICE)
    print("Mixed Precision:", USE_AMP)

    # --------------------------------------------------------
    # LOAD DATASETS
    # --------------------------------------------------------

    print("\nLoading text-only training dataset...")

    train_dataset = TextOnlyDataset(
        DATASET_DIR / "multimodal_train.csv"
    )

    val_dataset = TextOnlyDataset(
        DATASET_DIR / "multimodal_val.csv"
    )

    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))

    # --------------------------------------------------------
    # LOAD TOKENIZER
    # --------------------------------------------------------

    print("\nLoading existing tokenizer...")

    tokenizer = TextTokenizer.load(
        TOKENIZER_PATH
    )

    print(
        "Tokenizer vocabulary:",
        len(tokenizer.word_to_index)
    )

    # --------------------------------------------------------
    # DATA LOADERS
    # --------------------------------------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        collate_fn=lambda batch: collate_fn(
            batch,
            tokenizer
        )
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        collate_fn=lambda batch: collate_fn(
            batch,
            tokenizer
        )
    )

    print("\nTraining batches:", len(train_loader))
    print("Validation batches:", len(val_loader))

    # --------------------------------------------------------
    # CREATE MODEL
    # --------------------------------------------------------

    print("\nCreating Text-only BiLSTM model...")

    model = TextOnlyModel(
        vocab_size=len(tokenizer.word_to_index)
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=USE_AMP
    )

    # --------------------------------------------------------
    # TRAINING VARIABLES
    # --------------------------------------------------------

    best_accuracy = 0
    best_loss = float("inf")

    patience_counter = 0

    history = []

    # --------------------------------------------------------
    # TRAINING LOOP
    # --------------------------------------------------------

    for epoch in range(EPOCHS):

        model.train()

        running_loss = 0

        progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{EPOCHS}"
        )

        for texts, labels in progress:

            texts = texts.to(
                DEVICE,
                non_blocking=True
            )

            labels = labels.to(
                DEVICE,
                non_blocking=True
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=USE_AMP
            ):

                outputs = model(texts)

                loss = criterion(
                    outputs,
                    labels
                )

            scaler.scale(loss).backward()

            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            scaler.step(optimizer)

            scaler.update()

            running_loss += loss.item()

            progress.set_postfix(
                loss=f"{loss.item():.4f}"
            )

        train_loss = (
            running_loss / len(train_loader)
        )

        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------

        val_loss, val_accuracy = evaluate(
            model,
            val_loader,
            criterion
        )

        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        print(f"\nEpoch {epoch + 1}/{EPOCHS}")

        print(f"Training Loss: {train_loss:.4f}")

        print(f"Validation Loss: {val_loss:.4f}")

        print(f"Validation Accuracy: {val_accuracy:.2f}%")

        print(f"Learning Rate: {current_lr:.7f}")

        # ----------------------------------------------------
        # SAVE HISTORY
        # ----------------------------------------------------

        history.append({

            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "learning_rate": current_lr

        })

        pd.DataFrame(history).to_csv(
            HISTORY_PATH,
            index=False
        )

        # ----------------------------------------------------
        # SAVE BEST MODEL
        # ----------------------------------------------------

        improved = (
            val_accuracy > best_accuracy
            or (
                val_accuracy == best_accuracy
                and val_loss < best_loss
            )
        )

        if improved:

            best_accuracy = val_accuracy
            best_loss = val_loss

            patience_counter = 0

            torch.save(
                model.state_dict(),
                MODEL_PATH
            )

            print("\nBest Text-only model checkpoint saved!")

        else:

            patience_counter += 1

            print(
                f"\nNo improvement: "
                f"{patience_counter}/{PATIENCE}"
            )

        # ----------------------------------------------------
        # EARLY STOPPING
        # ----------------------------------------------------

        if patience_counter >= PATIENCE:

            print("\nEarly stopping triggered.")

            break

        print("-----------------------------------")

    # ========================================================
    # TRAINING COMPLETED
    # ========================================================

    print("\n===================================")
    print("       TRAINING COMPLETED")
    print("===================================")

    print(
        f"Best Validation Accuracy: {best_accuracy:.2f}%"
    )

    print(f"Best Validation Loss: {best_loss:.4f}")

    print("Model:", MODEL_PATH)

    print("Tokenizer:", TOKENIZER_PATH)

    print("Training History:", HISTORY_PATH)


if __name__ == "__main__":

    main()