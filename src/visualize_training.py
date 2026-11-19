import matplotlib

# Use a non-GUI backend to avoid Tkinter/Tcl errors
matplotlib.use("Agg")

import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

HISTORY_PATH = BASE_DIR / "results" / "expanded_training_history.csv"

OUTPUT_DIR = BASE_DIR / "results" / "plots"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# LOAD TRAINING HISTORY
# ==========================================

df = pd.read_csv(HISTORY_PATH)

epochs = df["epoch"]


# ==========================================
# GRAPH 1: TRAINING LOSS VS VALIDATION LOSS
# ==========================================

plt.figure(figsize=(10, 6))

plt.plot(
    epochs,
    df["train_loss"],
    marker="o",
    linewidth=2,
    label="Training Loss"
)

plt.plot(
    epochs,
    df["val_loss"],
    marker="s",
    linewidth=2,
    label="Validation Loss"
)

plt.title("Training Loss vs Validation Loss", fontsize=15)

plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.xticks(epochs)

plt.grid(True, linestyle="--", alpha=0.5)

plt.legend()

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "training_validation_loss.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# GRAPH 2: VALIDATION ACCURACY
# ==========================================

best_epoch = df.loc[df["val_accuracy"].idxmax()]

plt.figure(figsize=(10, 6))

plt.plot(
    epochs,
    df["val_accuracy"],
    marker="o",
    linewidth=2,
    label="Validation Accuracy"
)

plt.scatter(
    best_epoch["epoch"],
    best_epoch["val_accuracy"],
    s=120,
    marker="*",
    label="Best Validation Accuracy"
)

plt.annotate(
    f'{best_epoch["val_accuracy"]:.2f}%',
    (
        best_epoch["epoch"],
        best_epoch["val_accuracy"]
    ),
    xytext=(10, 10),
    textcoords="offset points"
)

plt.title("Validation Accuracy Across Epochs", fontsize=15)

plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")

plt.xticks(epochs)

plt.grid(True, linestyle="--", alpha=0.5)

plt.legend()

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "validation_accuracy.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# COMPLETION
# ==========================================

print("\n===================================")
print("       VISUALIZATION COMPLETE")
print("===================================")

print(f"Best Epoch: {int(best_epoch['epoch'])}")

print(
    f"Best Validation Accuracy: "
    f"{best_epoch['val_accuracy']:.2f}%"
)

print("\nGenerated Files:")

print(OUTPUT_DIR / "training_validation_loss.png")

print(OUTPUT_DIR / "validation_accuracy.png")

print("\nGraphs saved successfully!")