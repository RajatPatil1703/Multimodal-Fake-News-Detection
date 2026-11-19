import matplotlib

# Avoid Tkinter/Tcl errors
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from pathlib import Path


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = BASE_DIR / "results" / "plots"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# CONFUSION MATRIX
# ==========================================

# Rows = Actual Classes
# Columns = Predicted Classes

confusion_matrix = np.array([
    [1327, 129],
    [287, 728]
])


# ==========================================
# CLASS LABELS
# ==========================================

class_labels = [
    "Fake News",
    "Real News"
]


# ==========================================
# CALCULATE TOTALS
# ==========================================

total_samples = np.sum(confusion_matrix)

correct_predictions = np.trace(confusion_matrix)

incorrect_predictions = total_samples - correct_predictions

accuracy = (correct_predictions / total_samples) * 100


# ==========================================
# CREATE CONFUSION MATRIX
# ==========================================

fig, ax = plt.subplots(figsize=(9, 7))

image = ax.imshow(
    confusion_matrix,
    interpolation="nearest",
    cmap="Blues"
)

# Add color bar

plt.colorbar(image, ax=ax)


# ==========================================
# ADD CLASS LABELS
# ==========================================

ax.set(
    xticks=np.arange(len(class_labels)),
    yticks=np.arange(len(class_labels)),
    xticklabels=class_labels,
    yticklabels=class_labels,
    xlabel="Predicted Label",
    ylabel="Actual Label",
    title="Confusion Matrix - Fake News Detection"
)


# Rotate x-axis labels

plt.setp(
    ax.get_xticklabels(),
    rotation=0,
    ha="center"
)


# ==========================================
# DISPLAY VALUES INSIDE CELLS
# ==========================================

threshold = confusion_matrix.max() / 2

for i in range(confusion_matrix.shape[0]):

    for j in range(confusion_matrix.shape[1]):

        ax.text(
            j,
            i,
            format(confusion_matrix[i, j], "d"),
            ha="center",
            va="center",
            fontsize=16,
            fontweight="bold",
            color="white" if confusion_matrix[i, j] > threshold else "black"
        )


# ==========================================
# GRAPH FORMATTING
# ==========================================

plt.tight_layout()


# Save graph

plt.savefig(
    OUTPUT_DIR / "confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# DISPLAY EVALUATION SUMMARY
# ==========================================

print("\n===================================")
print("       CONFUSION MATRIX ANALYSIS")
print("===================================")

print("\nConfusion Matrix:")

print(confusion_matrix)

print(f"\nTotal Test Samples: {total_samples}")

print(f"Correct Predictions: {correct_predictions}")

print(f"Incorrect Predictions: {incorrect_predictions}")

print(f"Test Accuracy: {accuracy:.2f}%")

print("\nGenerated File:")

print(OUTPUT_DIR / "confusion_matrix.png")

print("\nConfusion matrix saved successfully!")