import pandas as pd
from pathlib import Path


# ============================================================
# PATH CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    ROOT
    / "dataset/recent/multi_fake_detective/"
    / "multi_fake_articles_validated.csv"
)

OUTPUT_FILE = (
    ROOT
    / "dataset/recent/multi_fake_detective/"
    / "multi_fake_experimental.csv"
)

SUMMARY_FILE = (
    ROOT
    / "results/recent_datasets/"
    / "multi_fake_experimental_summary.txt"
)


# ============================================================
# DATASET CONFIGURATION
# ============================================================

MIN_WORD_COUNT = 50

REQUIRED_COLUMNS = [
    "ID",
    "Text",
    "Text_Word_Count",
    "Image_Valid",
    "Label"
]


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():

    print("=" * 65)
    print("MULTI-FAKE-DETECTIVE EXPERIMENTAL DATASET CREATION")
    print("=" * 65)

    # --------------------------------------------------------
    # 1. Check input file
    # --------------------------------------------------------

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_FILE}"
        )

    df = pd.read_csv(
        INPUT_FILE,
        encoding="utf-8-sig"
    )

    print("\nOriginal dataset records:", len(df))

    # --------------------------------------------------------
    # 2. Verify required columns
    # --------------------------------------------------------

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # --------------------------------------------------------
    # 3. Identify usable records
    # --------------------------------------------------------

    df["Text_Word_Count"] = pd.to_numeric(
        df["Text_Word_Count"],
        errors="coerce"
    )

    image_valid = (
        df["Image_Valid"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes"])
    )

    text_valid = (
        df["Text"].notna()
        & (df["Text"].astype(str).str.strip() != "")
    )

    word_count_valid = (
        df["Text_Word_Count"] >= MIN_WORD_COUNT
    )

    label_valid = df["Label"].isin([0, 1, 2, 3])

    usable_mask = (
        image_valid
        & text_valid
        & word_count_valid
        & label_valid
    )

    experimental_df = df.loc[
        usable_mask
    ].copy()

    # --------------------------------------------------------
    # 4. Encoding quality analysis
    # --------------------------------------------------------

    experimental_df["Text"] = (
        experimental_df["Text"].astype(str)
    )

    experimental_df[
        "Contains_Replacement_Character"
    ] = experimental_df["Text"].str.contains(
        "�",
        regex=False
    )

    experimental_df[
        "Replacement_Character_Count"
    ] = experimental_df["Text"].str.count(
        "�"
    )

    experimental_df[
        "Replacement_Character_Percentage"
    ] = (
        experimental_df["Replacement_Character_Count"]
        / experimental_df["Text"].str.len().clip(lower=1)
        * 100
    ).round(4)

    experimental_df["Encoding_Quality"] = (
        experimental_df[
            "Contains_Replacement_Character"
        ].map({
            True: "MINOR_ENCODING_ISSUES",
            False: "NO_REPLACEMENT_CHARACTERS"
        })
    )

    # --------------------------------------------------------
    # 5. Dataset provenance
    # --------------------------------------------------------

    experimental_df["Dataset_Source"] = (
        "MULTI-Fake-DetectiVE"
    )

    experimental_df["Experimental_Status"] = (
        "USABLE_CANDIDATE"
    )

    # --------------------------------------------------------
    # 6. Sort records
    # --------------------------------------------------------

    experimental_df = experimental_df.sort_values(
        by="ID"
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # 7. Label distribution
    # --------------------------------------------------------

    label_names = {
        0: "Certainly Fake",
        1: "Probably Fake",
        2: "Probably Real",
        3: "Certainly Real"
    }

    label_counts = (
        experimental_df["Label"]
        .value_counts()
        .sort_index()
    )

    encoding_counts = (
        experimental_df["Encoding_Quality"]
        .value_counts()
    )

    # --------------------------------------------------------
    # 8. Save experimental dataset
    # --------------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    experimental_df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # 9. Generate summary report
    # --------------------------------------------------------

    report = []

    report.append("=" * 60)
    report.append("MULTI-FAKE-DETECTIVE EXPERIMENTAL DATASET")
    report.append("=" * 60)

    report.append(
        f"\nOriginal records: {len(df)}"
    )

    report.append(
        f"Usable experimental records: {len(experimental_df)}"
    )

    report.append(
        f"Excluded records: {len(df) - len(experimental_df)}"
    )

    report.append(
        f"\nMinimum text length: {MIN_WORD_COUNT} words"
    )

    report.append(
        "\nLABEL DISTRIBUTION"
    )

    for label, count in label_counts.items():

        report.append(
            f"Label {label} - "
            f"{label_names[label]}: {count}"
        )

    report.append(
        "\nENCODING QUALITY"
    )

    for category, count in encoding_counts.items():

        report.append(
            f"{category}: {count}"
        )

    report.append(
        "\nTOTAL RECORDS WITH REPLACEMENT CHARACTERS: "
        f"{experimental_df['Contains_Replacement_Character'].sum()}"
    )

    report.append(
        "\nDATASET NOTES"
    )

    report.append(
        "- Original four-class labels preserved."
    )

    report.append(
        "- Original article text preserved without modification."
    )

    report.append(
        "- Encoding defects are flagged, not silently repaired."
    )

    report.append(
        "- Only records with valid images and at least "
        f"{MIN_WORD_COUNT} words are included."
    )

    report.append(
        "- This is a candidate subset of the training index, "
        "not an official test set."
    )

    report.append(
        "\nOUTPUT FILES"
    )

    report.append(str(OUTPUT_FILE))

    report_text = "\n".join(report)

    SUMMARY_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    SUMMARY_FILE.write_text(
        report_text,
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # 10. Terminal output
    # --------------------------------------------------------

    print("\n" + report_text)

    print("\n" + "=" * 65)
    print("EXPERIMENTAL DATASET CREATED SUCCESSFULLY")
    print("=" * 65)


if __name__ == "__main__":
    main()