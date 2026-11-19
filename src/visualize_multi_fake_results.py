import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import (
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

RESULTS = ROOT / "results/recent_datasets"
OUTPUT = RESULTS / "visualizations"

OUTPUT.mkdir(parents=True, exist_ok=True)

SEED = 42

CLASS_NAMES = [
    "Certainly Fake",
    "Probably Fake",
    "Probably Real",
    "Certainly Real"
]


# ============================================================
# HELPER FUNCTION
# ============================================================

def save_plot(filename):

    plt.tight_layout()

    plt.savefig(
        OUTPUT / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", filename)


# ============================================================
# LOAD EXPERIMENTAL RESULTS
# ============================================================

def load_results():

    binary = pd.read_csv(
        RESULTS / "multi_fake_binary_oof_predictions.csv"
    )

    four_class = pd.read_csv(
        RESULTS / "multi_fake_four_class_oof_predictions.csv"
    )

    binary_folds = pd.read_csv(
        RESULTS / "multi_fake_binary_fold_metrics.csv"
    )

    four_class_folds = pd.read_csv(
        RESULTS / "multi_fake_four_class_fold_metrics.csv"
    )

    binary_metrics = pd.read_csv(
        RESULTS / "multi_fake_binary_class_metrics.csv"
    )

    four_class_metrics = pd.read_csv(
        RESULTS / "multi_fake_four_class_class_metrics.csv"
    )

    text_features = np.load(
        RESULTS / "multi_fake_text_features.npz"
    )["features"]

    image_features = np.load(
        RESULTS / "multi_fake_image_features.npz"
    )["features"]

    metadata = pd.read_csv(
        RESULTS / "multi_fake_feature_metadata.csv"
    )

    if len(binary) != len(four_class):
        raise ValueError("Prediction files have different lengths.")

    if not np.array_equal(
        binary["ID"].to_numpy(),
        four_class["ID"].to_numpy()
    ):
        raise ValueError("Prediction IDs do not match.")

    if not np.array_equal(
        metadata["ID"].to_numpy(),
        binary["ID"].to_numpy()
    ):
        raise ValueError("Feature metadata IDs do not match.")

    features = np.concatenate(
        [text_features, image_features],
        axis=1
    )

    return (
        binary,
        four_class,
        binary_folds,
        four_class_folds,
        binary_metrics,
        four_class_metrics,
        features,
        metadata
    )


# ============================================================
# 1. ORIGINAL VS RECENT DATASET COMPARISON
# ============================================================

def plot_dataset_comparison():

    datasets = [
        "Fakeddit\nHeld-out Test",
        "Recent Dataset\n5-fold CV"
    ]

    metrics = {
        "Accuracy": [83.16, 80.00],
        "Macro Precision": [83.58, 61.26],
        "Macro Recall": [81.43, 59.59],
        "Macro F1": [82.11, 60.26]
    }

    x = np.arange(len(datasets))

    width = 0.18

    plt.figure(figsize=(11, 6))

    for index, (metric, values) in enumerate(metrics.items()):

        plt.bar(
            x + (index - 1.5) * width,
            values,
            width,
            label=metric
        )

    plt.xticks(x, datasets)

    plt.ylabel("Score (%)")

    plt.ylim(0, 100)

    plt.title(
        "Multimodal Model Performance Across Datasets"
    )

    plt.legend()

    plt.grid(axis="y", alpha=0.3)

    save_plot("01_dataset_performance_comparison.png")


# ============================================================
# 2. FOUR-CLASS CONFUSION MATRIX
# ============================================================

def plot_four_class_confusion(four_class):

    actual = four_class["Evaluation_Label"]

    predicted = four_class["Predicted_Label"]

    cm = np.zeros((4, 4), dtype=int)

    for true, pred in zip(actual, predicted):

        cm[int(true), int(pred)] += 1

    plt.figure(figsize=(9, 7))

    plt.imshow(cm, interpolation="nearest")

    plt.colorbar(label="Number of Samples")

    plt.xticks(range(4), CLASS_NAMES, rotation=30, ha="right")

    plt.yticks(range(4), CLASS_NAMES)

    plt.xlabel("Predicted Label")

    plt.ylabel("Actual Label")

    plt.title("Four-Class Confusion Matrix")

    for i in range(4):

        for j in range(4):

            plt.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center"
            )

    save_plot("02_four_class_confusion_matrix.png")


# ============================================================
# 3. BINARY CONFUSION MATRIX
# ============================================================

def plot_binary_confusion(binary):

    actual = binary["Evaluation_Label"].to_numpy()

    predicted = binary["Predicted_Label"].to_numpy()

    cm = np.zeros((2, 2), dtype=int)

    for true, pred in zip(actual, predicted):

        cm[int(true), int(pred)] += 1

    plt.figure(figsize=(7, 6))

    plt.imshow(cm, interpolation="nearest")

    plt.colorbar(label="Number of Samples")

    plt.xticks([0, 1], ["Fake", "Real"])

    plt.yticks([0, 1], ["Fake", "Real"])

    plt.xlabel("Predicted Label")

    plt.ylabel("Actual Label")

    plt.title("Binary Classification Confusion Matrix")

    for i in range(2):

        for j in range(2):

            plt.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center"
            )

    save_plot("03_binary_confusion_matrix.png")


# ============================================================
# 4. ROC CURVE
# ============================================================

def plot_roc(binary):

    actual = binary["Evaluation_Label"].to_numpy()

    probabilities = binary[
        "Probability_Class_1"
    ].to_numpy()

    fpr, tpr, thresholds = roc_curve(
        actual,
        probabilities
    )

    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))

    plt.plot(
        fpr,
        tpr,
        label=f"ROC AUC = {roc_auc:.3f}"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    plt.xlabel("False Positive Rate")

    plt.ylabel("True Positive Rate")

    plt.title("Binary Classification ROC Curve")

    plt.legend()

    plt.grid(alpha=0.3)

    save_plot("04_binary_roc_curve.png")


# ============================================================
# 5. PRECISION-RECALL CURVE — FAKE NEWS AS POSITIVE CLASS
# ============================================================

def plot_precision_recall(binary):

    # Original binary labels:
    # 0 = Fake
    # 1 = Real

    actual = binary["Evaluation_Label"].to_numpy()

    # Convert Fake (0) into the positive class (1)
    fake_actual = (actual == 0).astype(int)

    # Probability that the model predicts Fake
    fake_probabilities = binary[
        "Probability_Class_0"
    ].to_numpy()

    precision, recall, thresholds = precision_recall_curve(
        fake_actual,
        fake_probabilities
    )

    ap = average_precision_score(
        fake_actual,
        fake_probabilities
    )

    fake_prevalence = fake_actual.mean()

    plt.figure(figsize=(8, 6))

    plt.plot(
        recall,
        precision,
        label=f"Fake News Average Precision = {ap:.3f}"
    )

    plt.axhline(
        y=fake_prevalence,
        linestyle="--",
        label=f"Fake Class Prevalence = {fake_prevalence:.3f}"
    )

    plt.xlabel("Fake News Recall")

    plt.ylabel("Fake News Precision")

    plt.title(
        "Precision-Recall Curve "
        "(Fake News as Positive Class)"
    )

    plt.legend()

    plt.grid(alpha=0.3)

    save_plot("05_fake_news_precision_recall_curve.png")

# ============================================================
# 6. PER-CLASS METRICS
# ============================================================

def plot_class_metrics(
    binary_metrics,
    four_class_metrics
):

    metrics = ["Precision", "Recall", "F1_Score"]

    x = np.arange(4)

    width = 0.23

    plt.figure(figsize=(12, 6))

    for index, metric in enumerate(metrics):

        plt.bar(
            x + (index - 1) * width,
            four_class_metrics[metric],
            width,
            label=metric
        )

    plt.xticks(x, CLASS_NAMES, rotation=20, ha="right")

    plt.ylim(0, 1)

    plt.ylabel("Score")

    plt.title("Four-Class Performance by Category")

    plt.legend()

    plt.grid(axis="y", alpha=0.3)

    save_plot("06_four_class_metrics.png")

    plt.figure(figsize=(8, 6))

    x = np.arange(2)

    for index, metric in enumerate(metrics):

        plt.bar(
            x + (index - 1) * width,
            binary_metrics[metric],
            width,
            label=metric
        )

    plt.xticks(x, ["Fake", "Real"])

    plt.ylim(0, 1)

    plt.ylabel("Score")

    plt.title("Binary Performance by Category")

    plt.legend()

    plt.grid(axis="y", alpha=0.3)

    save_plot("07_binary_class_metrics.png")


# ============================================================
# 7. CROSS-VALIDATION FOLD COMPARISON
# ============================================================

def plot_fold_metrics(
    binary_folds,
    four_class_folds
):

    plt.figure(figsize=(9, 6))

    plt.plot(
        binary_folds["Fold"],
        binary_folds["Accuracy"],
        marker="o",
        label="Accuracy"
    )

    plt.plot(
        binary_folds["Fold"],
        binary_folds["Balanced_Accuracy"],
        marker="s",
        label="Balanced Accuracy"
    )

    plt.xticks(binary_folds["Fold"])

    plt.xlabel("Cross-Validation Fold")

    plt.ylabel("Score")

    plt.ylim(0, 1)

    plt.title("Binary Classification: Fold-wise Performance")

    plt.legend()

    plt.grid(alpha=0.3)

    save_plot("08_binary_fold_performance.png")

    plt.figure(figsize=(9, 6))

    plt.plot(
        four_class_folds["Fold"],
        four_class_folds["Accuracy"],
        marker="o",
        label="Accuracy"
    )

    plt.plot(
        four_class_folds["Fold"],
        four_class_folds["Balanced_Accuracy"],
        marker="s",
        label="Balanced Accuracy"
    )

    plt.xticks(four_class_folds["Fold"])

    plt.xlabel("Cross-Validation Fold")

    plt.ylabel("Score")

    plt.ylim(0, 1)

    plt.title("Four-Class Classification: Fold-wise Performance")

    plt.legend()

    plt.grid(alpha=0.3)

    save_plot("09_four_class_fold_performance.png")


# ============================================================
# 8. ACTUAL VS PREDICTED CLASS DISTRIBUTION
# ============================================================

def plot_class_distribution(
    binary,
    four_class
):

    actual_binary = np.bincount(
        binary["Evaluation_Label"],
        minlength=2
    )

    predicted_binary = np.bincount(
        binary["Predicted_Label"],
        minlength=2
    )

    x = np.arange(2)

    width = 0.35

    plt.figure(figsize=(8, 6))

    plt.bar(
        x - width / 2,
        actual_binary,
        width,
        label="Actual"
    )

    plt.bar(
        x + width / 2,
        predicted_binary,
        width,
        label="Predicted"
    )

    plt.xticks(x, ["Fake", "Real"])

    plt.ylabel("Number of Samples")

    plt.title("Binary Actual vs Predicted Distribution")

    plt.legend()

    save_plot("10_binary_class_distribution.png")

    actual_four = np.bincount(
        four_class["Evaluation_Label"],
        minlength=4
    )

    predicted_four = np.bincount(
        four_class["Predicted_Label"],
        minlength=4
    )

    x = np.arange(4)

    plt.figure(figsize=(10, 6))

    plt.bar(
        x - width / 2,
        actual_four,
        width,
        label="Actual"
    )

    plt.bar(
        x + width / 2,
        predicted_four,
        width,
        label="Predicted"
    )

    plt.xticks(x, CLASS_NAMES, rotation=20, ha="right")

    plt.ylabel("Number of Samples")

    plt.title("Four-Class Actual vs Predicted Distribution")

    plt.legend()

    save_plot("11_four_class_distribution.png")


# ============================================================
# 9. CONFIDENCE VS CORRECTNESS
# ============================================================

def plot_confidence(binary):

    probabilities = binary[
        "Probability_Class_1"
    ].to_numpy()

    confidence = np.maximum(
        probabilities,
        1 - probabilities
    )

    correct = binary["Correct"].to_numpy().astype(bool)

    plt.figure(figsize=(9, 6))

    plt.scatter(
        np.arange(len(confidence))[correct],
        confidence[correct],
        label="Correct Predictions"
    )

    plt.scatter(
        np.arange(len(confidence))[~correct],
        confidence[~correct],
        marker="x",
        label="Incorrect Predictions"
    )

    plt.xlabel("Sample Index")

    plt.ylabel("Prediction Confidence")

    plt.ylim(0, 1.05)

    plt.title("Prediction Confidence vs Correctness")

    plt.legend()

    plt.grid(alpha=0.3)

    save_plot("12_confidence_vs_correctness.png")


# ============================================================
# 10. PCA FEATURE VISUALIZATION
# ============================================================

def plot_pca(features, metadata):

    scaled = StandardScaler().fit_transform(features)

    pca = PCA(
        n_components=2,
        random_state=SEED
    )

    reduced = pca.fit_transform(scaled)

    labels = metadata["Label"].to_numpy()

    plt.figure(figsize=(10, 7))

    for label in range(4):

        mask = labels == label

        plt.scatter(
            reduced[mask, 0],
            reduced[mask, 1],
            label=CLASS_NAMES[label],
            alpha=0.75
        )

    plt.xlabel("Principal Component 1")

    plt.ylabel("Principal Component 2")

    variance = pca.explained_variance_ratio_.sum() * 100

    plt.title(
        f"PCA Feature Visualization "
        f"(Explained Variance: {variance:.2f}%)"
    )

    plt.legend()

    plt.grid(alpha=0.2)

    save_plot("13_pca_feature_visualization.png")


# ============================================================
# 11. t-SNE FEATURE VISUALIZATION
# ============================================================

def plot_tsne(features, metadata):

    scaled = StandardScaler().fit_transform(features)

    perplexity = min(30, len(features) - 1)

    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        random_state=SEED,
        init="pca",
        learning_rate="auto"
    )

    reduced = tsne.fit_transform(scaled)

    labels = metadata["Label"].to_numpy()

    plt.figure(figsize=(10, 7))

    for label in range(4):

        mask = labels == label

        plt.scatter(
            reduced[mask, 0],
            reduced[mask, 1],
            label=CLASS_NAMES[label],
            alpha=0.75
        )

    plt.xlabel("t-SNE Dimension 1")

    plt.ylabel("t-SNE Dimension 2")

    plt.title("t-SNE Multimodal Feature Visualization")

    plt.legend()

    save_plot("14_tsne_feature_visualization.png")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)

    print("MULTIMODAL FAKE NEWS VISUALIZATION")

    print("=" * 65)

    (
        binary,
        four_class,
        binary_folds,
        four_class_folds,
        binary_metrics,
        four_class_metrics,
        features,
        metadata
    ) = load_results()

    print("\nGenerating visualizations...\n")

    plot_dataset_comparison()

    plot_four_class_confusion(four_class)

    plot_binary_confusion(binary)

    plot_roc(binary)

    plot_precision_recall(binary)

    plot_class_metrics(
        binary_metrics,
        four_class_metrics
    )

    plot_fold_metrics(
        binary_folds,
        four_class_folds
    )

    plot_class_distribution(
        binary,
        four_class
    )

    plot_confidence(binary)

    plot_pca(
        features,
        metadata
    )

    plot_tsne(
        features,
        metadata
    )

    print("\n" + "=" * 65)

    print("VISUALIZATION COMPLETED")

    print("=" * 65)

    print("Total visualization files: 14")

    print("Output directory:", OUTPUT)


if __name__ == "__main__":
    main()