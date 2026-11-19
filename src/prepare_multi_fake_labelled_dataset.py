import pandas as pd

from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = (
    ROOT / "dataset" / "recent" / "multi_fake_detective"
)

RESULTS_DIR = (
    ROOT / "results" / "recent_datasets"
)

TRAIN_FILE = (
    DATASET_DIR / "train"
    / "MULTI-Fake-Detective_Task1_IDs - MULTI-Fake-Detective_Task1_IDs.tsv"
)

EXTRACTED_FILE = (
    RESULTS_DIR / "multi_fake_articles_extracted.csv"
)

QUALITY_FILE = (
    RESULTS_DIR / "multi_fake_article_quality_report.csv"
)

LABELLED_OUTPUT = (
    DATASET_DIR / "multi_fake_articles_labelled.csv"
)

MAPPING_OUTPUT = (
    RESULTS_DIR / "multi_fake_article_original_mapping.csv"
)

SUMMARY_OUTPUT = (
    RESULTS_DIR / "multi_fake_labelled_dataset_summary.txt"
)


# ============================================================
# LABEL MAPPING
# ============================================================

LABEL_NAMES = {
    0: "Certainly Fake",
    1: "Probably Fake",
    2: "Probably Real",
    3: "Certainly Real"
}


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def normalize_id(value):

    if pd.isna(value):
        return ""

    return str(value).strip().replace(".0", "")


def load_tsv():

    print("\nLoading original training TSV...")

    df = pd.read_csv(
        TRAIN_FILE,
        sep="\t"
    )

    required = {"ID", "URL", "Type", "Label"}

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing TSV columns: {missing}"
        )

    df["ID"] = df["ID"].apply(normalize_id)

    df["Label"] = pd.to_numeric(
        df["Label"],
        errors="coerce"
    )

    df["Type"] = (
        df["Type"].astype(str).str.strip().str.lower()
    )

    articles = df[
        df["Type"] == "article"
    ].copy()

    print("Original records:", len(df))
    print("Original article records:", len(articles))
    print(
        "Unique article IDs:",
        articles["ID"].nunique()
    )

    return articles


# ============================================================
# LOAD SOURCE FILES
# ============================================================

def main():

    print("\n============================================")
    print("MULTI-FAKE-DETECTIVE LABELLED DATASET")
    print("============================================")

    for file in [
        TRAIN_FILE,
        EXTRACTED_FILE,
        QUALITY_FILE
    ]:

        if not file.exists():
            raise FileNotFoundError(
                f"Required file not found: {file}"
            )

    original_articles = load_tsv()

    extracted = pd.read_csv(
        EXTRACTED_FILE
    )

    quality = pd.read_csv(
        QUALITY_FILE
    )

    extracted["ID"] = extracted["ID"].apply(
        normalize_id
    )

    quality["ID"] = quality["ID"].apply(
        normalize_id
    )


    # ========================================================
    # VERIFY ORIGINAL LABEL CONSISTENCY
    # ========================================================

    print("\nChecking original labels...")

    label_counts = (
        original_articles.groupby("ID")["Label"]
        .nunique(dropna=True)
    )

    conflicts = label_counts[
        label_counts > 1
    ]

    if len(conflicts) > 0:

        raise ValueError(
            "Conflicting labels detected for article IDs: "
            + ", ".join(conflicts.index.tolist())
        )

    invalid_labels = original_articles[
        ~original_articles["Label"].isin(
            LABEL_NAMES.keys()
        )
    ]

    if not invalid_labels.empty:

        raise ValueError(
            "Missing or invalid original labels detected."
        )

    print("No conflicting labels found.")


    # ========================================================
    # CREATE UNIQUE ORIGINAL ARTICLE TABLE
    # ========================================================

    original_unique = (
        original_articles[
            ["ID", "URL", "Label"]
        ]
        .drop_duplicates()
        .copy()
    )

    original_unique["Label"] = (
        original_unique["Label"].astype(int)
    )

    original_unique["Label_Name"] = (
        original_unique["Label"].map(LABEL_NAMES)
    )

    original_unique["Binary_Label"] = (
        original_unique["Label"].map({
            0: 0,
            1: 0,
            2: 1,
            3: 1
        })
    )

    original_unique["Binary_Label_Name"] = (
        original_unique["Binary_Label"].map({
            0: "Fake",
            1: "Real"
        })
    )


    # ========================================================
    # VERIFY EXTRACTION ID UNIQUENESS
    # ========================================================

    if extracted["ID"].duplicated().any():

        raise ValueError(
            "Duplicate article IDs found in extraction file."
        )

    if quality["ID"].duplicated().any():

        raise ValueError(
            "Duplicate article IDs found in quality report."
        )


    # ========================================================
    # MERGE LABELS WITH EXTRACTED ARTICLES
    # ========================================================

    print("\nMatching extracted articles with labels...")

    labelled = extracted.merge(
        original_unique,
        on="ID",
        how="left",
        validate="one_to_one",
        suffixes=("_Extracted", "_Original")
    )

    unmatched = labelled["Label"].isna().sum()

    if unmatched > 0:

        raise ValueError(
            f"{unmatched} extracted records have no original label."
        )

    print(
        "Matched extracted articles:",
        len(labelled)
    )


    # ========================================================
    # MERGE QUALITY REPORT
    # ========================================================

    quality_columns = [
        "ID",
        "Quality_Status",
        "Quality_Issues"
    ]

    available_quality_columns = [
        col for col in quality_columns
        if col in quality.columns
    ]

    labelled = labelled.merge(
        quality[available_quality_columns],
        on="ID",
        how="left",
        validate="one_to_one"
    )


    # ========================================================
    # CLASSIFY ARTICLE DATA QUALITY
    # ========================================================

    def classify_article(row):

        status = str(
            row.get("Extraction_Status", "")
        ).upper()

        word_count = pd.to_numeric(
            row.get("Word_Count", 0),
            errors="coerce"
        )

        if pd.isna(word_count):
            word_count = 0

        issues = str(
            row.get("Quality_Issues", "")
        ).lower()

        if status != "SUCCESS" or word_count == 0:

            return "D - Rejected"

        if (
            "suspicious title" in issues
            or "short article text" in issues
        ):

            return "C - Review"

        if (
            "missing image url" in issues
            or "invalid image url" in issues
        ):

            return "B - Text-only"

        return "A - Approved"


    labelled["Data_Category"] = labelled.apply(
        classify_article,
        axis=1
    )

    labelled["Suitable_For_Text_Experiment"] = (
        labelled["Data_Category"].isin([
            "A - Approved",
            "B - Text-only"
        ])
    )

    labelled["Suitable_For_Multimodal_Experiment"] = (
        labelled["Data_Category"] == "A - Approved"
    )


    # ========================================================
    # PREPARE FINAL LABELLED DATASET
    # ========================================================

    labelled["Dataset"] = "MULTI-Fake-DetectiVE"

    labelled["Task"] = "Task 1 - Russia-Ukraine War"

    labelled.to_csv(
        LABELLED_OUTPUT,
        index=False,
        encoding="utf-8-sig"
    )


    # ========================================================
    # CREATE ORIGINAL 325-ROW MAPPING
    # ========================================================

    print("\nCreating original article mapping...")

    mapping = original_articles.merge(
        labelled,
        on="ID",
        how="left",
        validate="many_to_one",
        suffixes=("_Original", "_Extracted")
    )

    mapping["Extraction_Matched"] = (
        mapping["Extraction_Status"].notna()
    )

    mapping.to_csv(
        MAPPING_OUTPUT,
        index=False,
        encoding="utf-8-sig"
    )


    # ========================================================
    # GENERATE SUMMARY
    # ========================================================

    summary = []

    summary.append(
        "MULTI-FAKE-DETECTIVE LABELLED DATASET SUMMARY"
    )

    summary.append("=" * 55)

    summary.append(
        f"Original article records: {len(original_articles)}"
    )

    summary.append(
        f"Unique original article IDs: "
        f"{original_articles['ID'].nunique()}"
    )

    summary.append(
        f"Extracted articles: {len(extracted)}"
    )

    summary.append(
        f"Successfully matched articles: {len(labelled)}"
    )

    summary.append(
        f"Unmatched articles: {unmatched}"
    )

    summary.append("")
    summary.append("FOUR-CLASS LABEL DISTRIBUTION")
    summary.append("-" * 55)

    for label, name in LABEL_NAMES.items():

        count = (
            labelled["Label"] == label
        ).sum()

        summary.append(
            f"{label} - {name}: {count}"
        )

    summary.append("")
    summary.append("DATA QUALITY CATEGORIES")
    summary.append("-" * 55)

    for category, count in (
        labelled["Data_Category"]
        .value_counts()
        .items()
    ):

        summary.append(
            f"{category}: {count}"
        )

    summary.append("")
    summary.append("EXPERIMENT ELIGIBILITY")
    summary.append("-" * 55)

    summary.append(
        "Text experiment eligible: "
        + str(
            labelled[
                "Suitable_For_Text_Experiment"
            ].sum()
        )
    )

    summary.append(
        "Multimodal experiment eligible: "
        + str(
            labelled[
                "Suitable_For_Multimodal_Experiment"
            ].sum()
        )
    )

    summary.append("")
    summary.append("OUTPUT FILES")
    summary.append("-" * 55)

    summary.append(str(LABELLED_OUTPUT))
    summary.append(str(MAPPING_OUTPUT))

    summary_text = "\n".join(summary)

    with open(
        SUMMARY_OUTPUT,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(summary_text)

    print("\n" + summary_text)

    print("\n============================================")
    print("DATASET PREPARATION COMPLETED")
    print("============================================")


if __name__ == "__main__":
    main()