import pandas as pd
from pathlib import Path


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    ROOT / "dataset/recent/multi_fake_detective/"
    / "multi_fake_experimental.csv"
)

OUTPUT_DIR = ROOT / "results/recent_datasets"

LABEL_REPORT = OUTPUT_DIR / "multi_fake_label_analysis.csv"
VISUAL_REPORT = OUTPUT_DIR / "multi_fake_visual_analysis.csv"
SUMMARY_FILE = OUTPUT_DIR / "multi_fake_label_summary.txt"


# ============================================================
# LABEL DEFINITIONS
# ============================================================

LABEL_NAMES = {
    0: "Certainly Fake",
    1: "Probably Fake",
    2: "Probably Real",
    3: "Certainly Real"
}


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("MULTI-FAKE-DETECTIVE LABEL-WISE ANALYSIS")
    print("=" * 65)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE, encoding="utf-8-sig")

    required = ["ID", "Label", "Text", "Image_Valid"]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # 1. Prepare analysis columns
    # --------------------------------------------------------

    df["Label"] = pd.to_numeric(df["Label"], errors="coerce")
    df["Text"] = df["Text"].fillna("").astype(str)

    df["Actual_Word_Count"] = (
        df["Text"].str.findall(r"\b\w+\b").str.len()
    )

    df["Replacement_Character_Count"] = (
        df["Text"].str.count("�")
    )

    df["Has_Encoding_Issue"] = (
        df["Replacement_Character_Count"] > 0
    )

    df["Label_Name"] = df["Label"].map(LABEL_NAMES)

    # Binary grouping for descriptive analysis only.
    df["Binary_Category"] = df["Label"].map({
        0: "Fake",
        1: "Fake",
        2: "Real",
        3: "Real"
    })

    # --------------------------------------------------------
    # 2. Label-wise statistics
    # --------------------------------------------------------

    label_summary = (
        df.groupby(["Label", "Label_Name"], dropna=False)
        .agg(
            Sample_Count=("ID", "count"),
            Average_Word_Count=("Actual_Word_Count", "mean"),
            Median_Word_Count=("Actual_Word_Count", "median"),
            Minimum_Word_Count=("Actual_Word_Count", "min"),
            Maximum_Word_Count=("Actual_Word_Count", "max"),
            Encoding_Issue_Count=("Has_Encoding_Issue", "sum"),
            Average_Replacement_Characters=(
                "Replacement_Character_Count", "mean"
            )
        )
        .reset_index()
    )

    label_summary["Percentage"] = (
        label_summary["Sample_Count"] / len(df) * 100
    ).round(2)

    numeric_columns = [
        "Average_Word_Count",
        "Median_Word_Count",
        "Average_Replacement_Characters"
    ]

    label_summary[numeric_columns] = (
        label_summary[numeric_columns].round(2)
    )

    label_summary.to_csv(
        LABEL_REPORT,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # 3. Binary grouping statistics
    # --------------------------------------------------------

    binary_summary = (
        df.groupby("Binary_Category")
        .agg(
            Sample_Count=("ID", "count"),
            Average_Word_Count=("Actual_Word_Count", "mean"),
            Encoding_Issue_Count=("Has_Encoding_Issue", "sum")
        )
        .reset_index()
    )

    binary_summary["Percentage"] = (
        binary_summary["Sample_Count"] / len(df) * 100
    ).round(2)

    # --------------------------------------------------------
    # 4. Visual category analysis
    # --------------------------------------------------------

    visual_columns = [
        "Visual_Category",
        "Relevance_Status",
        "Label_Name"
    ]

    available_visual_columns = [
        c for c in visual_columns if c in df.columns
    ]

    if "Visual_Category" in df.columns:

        visual_summary = (
            df.groupby(
                ["Visual_Category", "Label_Name"],
                dropna=False
            )
            .size()
            .reset_index(name="Sample_Count")
        )

        visual_summary.to_csv(
            VISUAL_REPORT,
            index=False,
            encoding="utf-8-sig"
        )

    else:
        visual_summary = pd.DataFrame()
        print("\nVisual_Category column not available.")

    # --------------------------------------------------------
    # 5. Image availability by label
    # --------------------------------------------------------

    image_valid = (
        df["Image_Valid"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes"])
    )

    image_summary = (
        df.assign(Image_Valid_Flag=image_valid)
        .groupby(["Label", "Label_Name"])
        .agg(
            Total=("ID", "count"),
            Valid_Images=("Image_Valid_Flag", "sum")
        )
        .reset_index()
    )

    image_summary["Image_Availability_Percentage"] = (
        image_summary["Valid_Images"]
        / image_summary["Total"] * 100
    ).round(2)

    # --------------------------------------------------------
    # 6. Generate text report
    # --------------------------------------------------------

    lines = []

    lines.append("=" * 60)
    lines.append("MULTI-FAKE-DETECTIVE LABEL ANALYSIS")
    lines.append("=" * 60)

    lines.append(f"\nTotal records: {len(df)}")

    lines.append("\nFOUR-CLASS DISTRIBUTION")

    lines.append(label_summary.to_string(index=False))

    lines.append("\nBINARY GROUPING (DESCRIPTIVE ONLY)")

    lines.append(binary_summary.to_string(index=False))

    lines.append("\nIMAGE AVAILABILITY BY LABEL")

    lines.append(image_summary.to_string(index=False))

    if not visual_summary.empty:

        lines.append("\nVISUAL CATEGORY BY LABEL")

        lines.append(visual_summary.to_string(index=False))

    lines.append("\nRESEARCH NOTES")

    lines.append(
        "- Original four-class labels are preserved."
    )

    lines.append(
        "- Binary Fake/Real grouping combines labels 0-1 "
        "and 2-3 only for descriptive analysis."
    )

    lines.append(
        "- The four labels represent different confidence "
        "levels and should not automatically be treated "
        "as equally spaced numerical values."
    )

    lines.append(
        "- Small class counts limit reliable model evaluation."
    )

    lines.append(
        "- This dataset is a candidate subset of the training "
        "index, not an independent official test set."
    )

    lines.append("\nOUTPUT FILES")

    lines.append(str(LABEL_REPORT))
    lines.append(str(VISUAL_REPORT))

    report = "\n".join(lines)

    SUMMARY_FILE.write_text(
        report,
        encoding="utf-8"
    )

    print("\n" + report)

    print("\n" + "=" * 65)
    print("LABEL-WISE ANALYSIS COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()