# ============================================================
# FINAL DEEP LEARNING EXPERIMENTAL VISUALIZATIONS
# MULTI-FAKE-DETECTIVE
#
# Generates 12 IEEE-paper-ready visualizations.
#
# Models:
# 1. Text-only
# 2. Image-only
# 3. Multimodal concatenation
# 4. Multimodal attention
#
# ============================================================

import gc
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.metrics import (
    roc_curve,
    precision_recall_curve,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

from sklearn.preprocessing import StandardScaler

from sklearn.decomposition import PCA

from sklearn.manifold import TSNE


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

RESULTS = ROOT / "results/recent_datasets"

INPUT = RESULTS / "dl_model_comparison"

FEATURE_DIR = RESULTS

OUTPUT = RESULTS / "final_dl_visualizations"

OUTPUT.mkdir(
    parents=True,
    exist_ok=True
)

MODEL_NAMES = [
    "text_only",
    "image_only",
    "multimodal_concat",
    "multimodal_attention"
]

MODEL_LABELS = {
    "text_only": "Text Only",
    "image_only": "Image Only",
    "multimodal_concat": "Multimodal Concatenation",
    "multimodal_attention": "Multimodal Attention"
}

METRIC_NAMES = {
    "Accuracy": "Accuracy",
    "Balanced_Accuracy": "Balanced Accuracy",
    "Macro_F1": "Macro F1",
    "Fake_Precision": "Fake Precision",
    "Fake_Recall": "Fake Recall",
    "Fake_F1": "Fake F1"
}

DPI = 300

SEED = 42


# ============================================================
# MATPLOTLIB SETTINGS
# ============================================================

plt.rcParams.update({

    "figure.figsize": (9, 6),

    "figure.dpi": DPI,

    "savefig.dpi": DPI,

    "font.family": "serif",

    "font.size": 11,

    "axes.titlesize": 14,

    "axes.labelsize": 12,

    "xtick.labelsize": 10,

    "ytick.labelsize": 10,

    "legend.fontsize": 9,

    "axes.grid": True,

    "grid.alpha": 0.3,

    "axes.spines.top": False,

    "axes.spines.right": False

})


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def save_figure(filename):

    plt.tight_layout()

    plt.savefig(
        OUTPUT / filename,
        dpi=DPI,
        bbox_inches="tight"
    )

    plt.close()

    print(
        "[SAVED]",
        filename
    )


def load_model_predictions():

    predictions = {}

    for model in MODEL_NAMES:

        path = INPUT / f"{model}_predictions.csv"

        if not path.exists():

            raise FileNotFoundError(path)

        df = pd.read_csv(path)

        required = [
            "ID",
            "Actual_Binary_Label",
            "Predicted_Label",
            "Probability_Fake",
            "Probability_Real"
        ]

        for column in required:

            if column not in df.columns:

                raise ValueError(
                    f"{column} missing in {path}"
                )

        predictions[model] = df

    return predictions


def validate_prediction_alignment(predictions):

    reference = predictions[
        MODEL_NAMES[0]
    ]

    for model in MODEL_NAMES[1:]:

        current = predictions[model]

        if not np.array_equal(
            reference["ID"].to_numpy(),
            current["ID"].to_numpy()
        ):

            raise ValueError(
                f"Sample ID mismatch for {model}"
            )

        if not np.array_equal(
            reference["Actual_Binary_Label"].to_numpy(),
            current["Actual_Binary_Label"].to_numpy()
        ):

            raise ValueError(
                f"Label mismatch for {model}"
            )

    print(
        "\nPrediction alignment validated."
    )


def load_comparison():

    path = INPUT / "dl_model_comparison.csv"

    if not path.exists():

        raise FileNotFoundError(path)

    return pd.read_csv(path)


def load_fold_metrics():

    path = INPUT / "dl_model_fold_comparison.csv"

    if not path.exists():

        raise FileNotFoundError(path)

    return pd.read_csv(path)


# ============================================================
# 1. ACCURACY COMPARISON
# ============================================================

def plot_accuracy(comparison):

    plt.figure()

    values = comparison[
        "Accuracy"
    ].to_numpy() * 100

    labels = [
        MODEL_LABELS[name]
        for name in comparison["Model"]
    ]

    bars = plt.bar(
        labels,
        values
    )

    for bar, value in zip(
        bars,
        values
    ):

        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{value:.2f}%",
            ha="center"
        )

    plt.ylabel("Accuracy (%)")

    plt.title(
        "Accuracy Comparison of Deep Learning Architectures"
    )

    plt.ylim(
        0,
        max(values) + 15
    )

    plt.xticks(
        rotation=15,
        ha="right"
    )

    save_figure(
        "01_accuracy_comparison.png"
    )


# ============================================================
# 2. BALANCED ACCURACY
# ============================================================

def plot_balanced_accuracy(comparison):

    plt.figure()

    values = comparison[
        "Balanced_Accuracy"
    ].to_numpy() * 100

    labels = [
        MODEL_LABELS[name]
        for name in comparison["Model"]
    ]

    bars = plt.bar(
        labels,
        values
    )

    for bar, value in zip(
        bars,
        values
    ):

        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{value:.2f}%",
            ha="center"
        )

    plt.ylabel("Balanced Accuracy (%)")

    plt.title(
        "Balanced Accuracy Comparison"
    )

    plt.ylim(
        0,
        max(values) + 15
    )

    plt.xticks(
        rotation=15,
        ha="right"
    )

    save_figure(
        "02_balanced_accuracy.png"
    )


# ============================================================
# 3. MACRO F1
# ============================================================

def plot_macro_f1(comparison):

    plt.figure()

    values = comparison[
        "Macro_F1"
    ].to_numpy() * 100

    labels = [
        MODEL_LABELS[name]
        for name in comparison["Model"]
    ]

    bars = plt.bar(
        labels,
        values
    )

    for bar, value in zip(
        bars,
        values
    ):

        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{value:.2f}%",
            ha="center"
        )

    plt.ylabel("Macro F1 (%)")

    plt.title(
        "Macro F1 Comparison"
    )

    plt.ylim(
        0,
        max(values) + 15
    )

    plt.xticks(
        rotation=15,
        ha="right"
    )

    save_figure(
        "03_macro_f1_comparison.png"
    )


# ============================================================
# 4. FAKE CLASS PRECISION AND RECALL
# ============================================================

def plot_fake_metrics(comparison):

    x = np.arange(
        len(comparison)
    )

    width = 0.35

    precision = (
        comparison["Fake_Precision"].to_numpy()
        * 100
    )

    recall = (
        comparison["Fake_Recall"].to_numpy()
        * 100
    )

    labels = [
        MODEL_LABELS[name]
        for name in comparison["Model"]
    ]

    plt.figure()

    plt.bar(
        x - width / 2,
        precision,
        width,
        label="Fake Precision"
    )

    plt.bar(
        x + width / 2,
        recall,
        width,
        label="Fake Recall"
    )

    plt.ylabel("Score (%)")

    plt.title(
        "Fake News Classification: Precision and Recall"
    )

    plt.xticks(
        x,
        labels,
        rotation=15,
        ha="right"
    )

    plt.ylim(
        0,
        100
    )

    plt.legend()

    save_figure(
        "04_fake_precision_recall.png"
    )


# ============================================================
# 5. ROC CURVES
# FAKE IS THE POSITIVE CLASS
# ============================================================

def plot_roc_curves(predictions):

    plt.figure()

    for model in MODEL_NAMES:

        df = predictions[model]

        actual = (
            df["Actual_Binary_Label"].to_numpy() == 0
        ).astype(int)

        fake_probability = df[
            "Probability_Fake"
        ].to_numpy()

        fpr, tpr, _ = roc_curve(
            actual,
            fake_probability
        )

        auc = roc_auc_score(
            actual,
            fake_probability
        )

        plt.plot(
            fpr,
            tpr,
            label=f"{MODEL_LABELS[model]} (AUC={auc:.3f})"
        )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    plt.xlabel(
        "False Positive Rate"
    )

    plt.ylabel(
        "True Positive Rate"
    )

    plt.title(
        "ROC Curves (Fake News as Positive Class)"
    )

    plt.legend(
        loc="lower right"
    )

    save_figure(
        "05_roc_curves.png"
    )


# ============================================================
# 6. PRECISION-RECALL CURVES
# FAKE IS THE POSITIVE CLASS
# ============================================================

def plot_precision_recall(predictions):

    plt.figure()

    for model in MODEL_NAMES:

        df = predictions[model]

        actual = (
            df["Actual_Binary_Label"].to_numpy() == 0
        ).astype(int)

        fake_probability = df[
            "Probability_Fake"
        ].to_numpy()

        precision, recall, _ = precision_recall_curve(
            actual,
            fake_probability
        )

        ap = average_precision_score(
            actual,
            fake_probability
        )

        plt.plot(
            recall,
            precision,
            label=f"{MODEL_LABELS[model]} (AP={ap:.3f})"
        )

    fake_prevalence = np.mean(
        predictions[MODEL_NAMES[0]][
            "Actual_Binary_Label"
        ].to_numpy() == 0
    )

    plt.axhline(
        fake_prevalence,
        linestyle="--",
        label=f"Fake prevalence ({fake_prevalence:.3f})"
    )

    plt.xlabel(
        "Recall"
    )

    plt.ylabel(
        "Precision"
    )

    plt.title(
        "Precision-Recall Curves (Fake News as Positive Class)"
    )

    plt.legend(
        loc="best"
    )

    plt.xlim(
        0,
        1
    )

    plt.ylim(
        0,
        1
    )

    save_figure(
        "06_fake_precision_recall_curves.png"
    )


# ============================================================
# 7. CONFUSION MATRICES
# ============================================================

def plot_confusion_matrices(predictions):

    for model in MODEL_NAMES:

        df = predictions[model]

        actual = df[
            "Actual_Binary_Label"
        ].to_numpy()

        predicted = df[
            "Predicted_Label"
        ].to_numpy()

        cm = confusion_matrix(
            actual,
            predicted,
            labels=[0, 1]
        )

        plt.figure(
            figsize=(6, 5)
        )

        plt.imshow(
            cm,
            interpolation="nearest"
        )

        plt.title(
            f"Confusion Matrix - {MODEL_LABELS[model]}"
        )

        plt.colorbar()

        plt.xticks(
            [0, 1],
            ["Fake", "Real"]
        )

        plt.yticks(
            [0, 1],
            ["Fake", "Real"]
        )

        threshold = cm.max() / 2

        for i in range(2):

            for j in range(2):

                plt.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    color=(
                        "white"
                        if cm[i, j] > threshold
                        else "black"
                    ),
                    fontsize=13
                )

        plt.xlabel(
            "Predicted Label"
        )

        plt.ylabel(
            "Actual Label"
        )

        save_figure(
            f"07_confusion_matrix_{model}.png"
        )


# ============================================================
# 8. FOLD-WISE ACCURACY
# ============================================================

def plot_fold_accuracy(fold_metrics):

    plt.figure()

    for model in MODEL_NAMES:

        subset = fold_metrics[
            fold_metrics["Model"] == model
        ].sort_values("Fold")

        plt.plot(
            subset["Fold"],
            subset["Accuracy"] * 100,
            marker="o",
            label=MODEL_LABELS[model]
        )

    plt.xlabel(
        "Cross-Validation Fold"
    )

    plt.ylabel(
        "Accuracy (%)"
    )

    plt.title(
        "Fold-wise Accuracy Comparison"
    )

    plt.xticks(
        [1, 2, 3, 4, 5]
    )

    plt.ylim(
        0,
        100
    )

    plt.legend()

    save_figure(
        "08_fold_wise_accuracy.png"
    )


# ============================================================
# 9. FOLD-WISE BALANCED ACCURACY
# ============================================================

def plot_fold_balanced_accuracy(fold_metrics):

    plt.figure()

    for model in MODEL_NAMES:

        subset = fold_metrics[
            fold_metrics["Model"] == model
        ].sort_values("Fold")

        plt.plot(
            subset["Fold"],
            subset["Balanced_Accuracy"] * 100,
            marker="o",
            label=MODEL_LABELS[model]
        )

    plt.xlabel(
        "Cross-Validation Fold"
    )

    plt.ylabel(
        "Balanced Accuracy (%)"
    )

    plt.title(
        "Fold-wise Balanced Accuracy Comparison"
    )

    plt.xticks(
        [1, 2, 3, 4, 5]
    )

    plt.ylim(
        0,
        100
    )

    plt.legend()

    save_figure(
        "09_fold_wise_balanced_accuracy.png"
    )


# ============================================================
# 10. TRAINING AND VALIDATION LOSS
# ============================================================

def plot_training_histories():

    for model in MODEL_NAMES:

        histories = []

        for fold in range(1, 6):

            path = INPUT / (
                f"{model}_fold_{fold}_history.csv"
            )

            if not path.exists():

                raise FileNotFoundError(path)

            history = pd.read_csv(path)

            histories.append(history)

        max_epochs = max(
            len(history)
            for history in histories
        )

        training_matrix = np.full(
            (len(histories), max_epochs),
            np.nan
        )

        validation_matrix = np.full(
            (len(histories), max_epochs),
            np.nan
        )

        for index, history in enumerate(histories):

            length = len(history)

            training_matrix[
                index,
                :length
            ] = history[
                "Training_Loss"
            ].to_numpy()

            validation_matrix[
                index,
                :length
            ] = history[
                "Validation_Loss"
            ].to_numpy()

        mean_training = np.nanmean(
            training_matrix,
            axis=0
        )

        mean_validation = np.nanmean(
            validation_matrix,
            axis=0
        )

        epochs = np.arange(
            1,
            max_epochs + 1
        )

        plt.figure()

        plt.plot(
            epochs,
            mean_training,
            label="Mean Training Loss"
        )

        plt.plot(
            epochs,
            mean_validation,
            label="Mean Validation Loss"
        )

        plt.xlabel(
            "Epoch"
        )

        plt.ylabel(
            "Loss"
        )

        plt.title(
            f"Training and Validation Loss - {MODEL_LABELS[model]}"
        )

        plt.legend()

        save_figure(
            f"10_training_history_{model}.png"
        )


# ============================================================
# 11. PCA FEATURE VISUALIZATION
# ============================================================

def plot_pca():

    text_data = np.load(
        FEATURE_DIR / "multi_fake_text_features.npz"
    )

    image_data = np.load(
        FEATURE_DIR / "multi_fake_image_features.npz"
    )

    text_features = text_data[
        "features"
    ]

    image_features = image_data[
        "features"
    ]

    labels = pd.read_csv(
        FEATURE_DIR / "multi_fake_feature_metadata.csv"
    )["Label"].to_numpy()

    binary_labels = np.where(
        labels <= 1,
        0,
        1
    )

    combined = np.concatenate(
        [
            text_features,
            image_features
        ],
        axis=1
    )

    # Exploratory visualization only.
    # Scaling uses all samples and is NOT part of evaluation.

    scaled = StandardScaler().fit_transform(
        combined
    )

    pca = PCA(
        n_components=2,
        random_state=SEED
    )

    reduced = pca.fit_transform(
        scaled
    )

    plt.figure()

    for label, name in [
        (0, "Fake"),
        (1, "Real")
    ]:

        mask = binary_labels == label

        plt.scatter(
            reduced[mask, 0],
            reduced[mask, 1],
            label=name,
            alpha=0.75
        )

    explained = (
        pca.explained_variance_ratio_.sum()
        * 100
    )

    plt.xlabel(
        "Principal Component 1"
    )

    plt.ylabel(
        "Principal Component 2"
    )

    plt.title(
        f"PCA Feature Visualization (Explained Variance: {explained:.2f}%)"
    )

    plt.legend()

    save_figure(
        "11_pca_feature_visualization.png"
    )


# ============================================================
# 12. t-SNE FEATURE VISUALIZATION
# ============================================================

def plot_tsne():

    text_data = np.load(
        FEATURE_DIR / "multi_fake_text_features.npz"
    )

    image_data = np.load(
        FEATURE_DIR / "multi_fake_image_features.npz"
    )

    text_features = text_data[
        "features"
    ]

    image_features = image_data[
        "features"
    ]

    labels = pd.read_csv(
        FEATURE_DIR / "multi_fake_feature_metadata.csv"
    )["Label"].to_numpy()

    binary_labels = np.where(
        labels <= 1,
        0,
        1
    )

    combined = np.concatenate(
        [
            text_features,
            image_features
        ],
        axis=1
    )

    # Exploratory visualization only.
    # Scaling uses all samples and is NOT part of evaluation.

    scaled = StandardScaler().fit_transform(
        combined
    )

    tsne = TSNE(
        n_components=2,
        perplexity=20,
        learning_rate="auto",
        init="pca",
        random_state=SEED,
        max_iter=1000
    )

    reduced = tsne.fit_transform(
        scaled
    )

    plt.figure()

    for label, name in [
        (0, "Fake"),
        (1, "Real")
    ]:

        mask = binary_labels == label

        plt.scatter(
            reduced[mask, 0],
            reduced[mask, 1],
            label=name,
            alpha=0.75
        )

    plt.xlabel(
        "t-SNE Dimension 1"
    )

    plt.ylabel(
        "t-SNE Dimension 2"
    )

    plt.title(
        "t-SNE Visualization of Multimodal Features"
    )

    plt.legend()

    save_figure(
        "12_tsne_feature_visualization.png"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)

    print(
        "FINAL DEEP LEARNING VISUALIZATION GENERATOR"
    )

    print("=" * 65)

    predictions = load_model_predictions()

    validate_prediction_alignment(
        predictions
    )

    comparison = load_comparison()

    fold_metrics = load_fold_metrics()

    print("\nGenerating comparison plots...")

    plot_accuracy(comparison)

    plot_balanced_accuracy(comparison)

    plot_macro_f1(comparison)

    plot_fake_metrics(comparison)

    print("\nGenerating ROC curves...")

    plot_roc_curves(
        predictions
    )

    print("\nGenerating Precision-Recall curves...")

    plot_precision_recall(
        predictions
    )

    print("\nGenerating confusion matrices...")

    plot_confusion_matrices(
        predictions
    )

    print("\nGenerating fold-wise comparisons...")

    plot_fold_accuracy(
        fold_metrics
    )

    plot_fold_balanced_accuracy(
        fold_metrics
    )

    print("\nGenerating training histories...")

    plot_training_histories()

    print("\nGenerating PCA visualization...")

    plot_pca()

    print("\nGenerating t-SNE visualization...")

    plot_tsne()

    print("\n" + "=" * 65)

    print(
        "ALL VISUALIZATIONS GENERATED SUCCESSFULLY"
    )

    print("=" * 65)

    print("\nOutput directory:")

    print(OUTPUT)

    print("\nAll figures saved at", DPI, "DPI.")


if __name__ == "__main__":

    main()