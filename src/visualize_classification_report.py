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
# CLASSIFICATION REPORT DATA
# ==========================================

classes = [
    "Fake News",
    "Real News"
]

precision = [0.82, 0.85]

recall = [0.91, 0.72]

f1_score = [0.86, 0.78]


# ==========================================
# CREATE GROUPED BAR CHART
# ==========================================

x = np.arange(len(classes))

width = 0.25

fig, ax = plt.subplots(figsize=(10, 6))


# Precision

bars1 = ax.bar(
    x - width,
    precision,
    width,
    label="Precision"
)


# Recall

bars2 = ax.bar(
    x,
    recall,
    width,
    label="Recall"
)


# F1-score

bars3 = ax.bar(
    x + width,
    f1_score,
    width,
    label="F1-score"
)


# ==========================================
# ADD VALUES ABOVE BARS
# ==========================================

for bars in [bars1, bars2, bars3]:

    for bar in bars:

        height = bar.get_height()

        ax.annotate(
            f"{height:.2f}",
            xy=(
                bar.get_x() + bar.get_width() / 2,
                height
            ),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10
        )


# ==========================================
# GRAPH FORMATTING
# ==========================================

ax.set_title(
    "Classification Performance by Class",
    fontsize=15
)

ax.set_xlabel("News Category")

ax.set_ylabel("Score")

ax.set_xticks(x)

ax.set_xticklabels(classes)

ax.set_ylim(0, 1.1)

ax.legend()

ax.grid(
    axis="y",
    linestyle="--",
    alpha=0.5
)


# ==========================================
# SAVE GRAPH
# ==========================================

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "classification_performance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# PRINT PERFORMANCE SUMMARY
# ==========================================

print("\n===================================")
print("   CLASSIFICATION PERFORMANCE")
print("===================================")

for i, class_name in enumerate(classes):

    print(f"\n{class_name}")

    print(f"Precision: {precision[i]:.2f}")

    print(f"Recall:    {recall[i]:.2f}")

    print(f"F1-score:  {f1_score[i]:.2f}")


print("\nGenerated File:")

print(OUTPUT_DIR / "classification_performance.png")

print("\nClassification visualization saved successfully!")