from pathlib import Path
import pandas as pd

# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    ROOT / "results/recent_datasets/"
    "multi_fake_image_manual_review.csv"
)

OUTPUT_DIR = ROOT / "results/recent_datasets"

FINAL_REVIEW_FILE = (
    OUTPUT_DIR / "multi_fake_image_manual_review_finalized.csv"
)

CLEAN_DATASET_FILE = (
    ROOT / "dataset/recent/multi_fake_detective/"
    "multi_fake_articles_reviewed.csv"
)

REJECTED_FILE = (
    OUTPUT_DIR / "multi_fake_rejected_images.csv"
)

SUMMARY_FILE = (
    OUTPUT_DIR / "multi_fake_final_dataset_summary.txt"
)


# ============================================================
# FINAL DECISIONS FOR THE SEVEN PREVIOUSLY UNRESOLVED ENTRIES
# ============================================================

FINAL_DECISIONS = {
    3036983: {
        "Visual_Category": "NEWS_PHOTO",
        "Relevance_Status": "RELEVANT",
        "Review_Decision": "KEEP",
        "Review_Notes": (
            "Photograph depicts Orthodox religious leaders "
            "alongside Russian and Ukrainian flags, corresponding "
            "to the article's discussion of religion and the war."
        )
    },

    3037612: {
        "Visual_Category": "ILLUSTRATION",
        "Relevance_Status": "RELEVANT",
        "Review_Decision": "KEEP",
        "Review_Notes": (
            "Stylized monochrome depiction of a bomb, consistent "
            "with the article's discussion of nuclear weapons "
            "and the threat of a Third World War."
        )
    },

    3061017: {
        "Visual_Category": "NEWS_PHOTO",
        "Relevance_Status": "RELEVANT",
        "Review_Decision": "KEEP",
        "Review_Notes": (
            "Photograph showing civilians in a heavily damaged "
            "urban area, consistent with the article's coverage "
            "of the Russia-Ukraine war."
        )
    },

    3070196: {
        "Visual_Category": "ILLUSTRATION",
        "Relevance_Status": "PARTIALLY_RELEVANT",
        "Review_Decision": "KEEP",
        "Review_Notes": (
            "Generic biotechnology illustration depicting DNA "
            "and laboratory equipment. It relates to the article's "
            "discussion of mRNA technology and pharmaceutical "
            "research but does not depict a specific event."
        )
    },

    3092538: {
        "Visual_Category": "NEWS_PHOTO",
        "Relevance_Status": "RELEVANT",
        "Review_Decision": "KEEP",
        "Review_Notes": (
            "Photograph showing a community gathering, consistent "
            "with the article's coverage of humanitarian activities "
            "and assistance for Ukrainian refugees."
        )
    },

    3093690: {
        "Visual_Category": "ILLUSTRATION",
        "Relevance_Status": "RELEVANT",
        "Review_Decision": "KEEP",
        "Review_Notes": (
            "Symbolic illustration connecting agricultural produce "
            "with human bondage, representing exploitation of "
            "migrant workers discussed in the article."
        )
    },

    3106859: {
        "Visual_Category": "LOGO",
        "Relevance_Status": "IRRELEVANT",
        "Review_Decision": "REJECT",
        "Review_Notes": (
            "CM.com company logo unrelated to the article's "
            "coverage of the Russia-Ukraine war. Appears to be "
            "website branding rather than relevant editorial imagery."
        )
    }
}


# ============================================================
# LOAD AND VALIDATE
# ============================================================

def main():

    print("=" * 65)
    print("MULTI-FAKE-DETECTIVE DATASET FINALIZATION")
    print("=" * 65)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Review CSV not found:\n{INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        "ID",
        "Label",
        "Title",
        "Text",
        "Image_Path",
        "Visual_Category",
        "Relevance_Status",
        "Review_Decision"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df["ID"].duplicated().any():
        raise ValueError(
            "Duplicate article IDs found. "
            "Resolve duplicates before finalization."
        )

    if len(df) != 110:
        raise ValueError(
            f"Expected 110 review entries, found {len(df)}."
        )

    print(f"\nLoaded entries: {len(df)}")


    # ========================================================
    # APPLY FINAL DECISIONS
    # ========================================================

    for article_id, decision in FINAL_DECISIONS.items():

        mask = df["ID"] == article_id

        if mask.sum() != 1:
            raise ValueError(
                f"Article ID {article_id} must occur exactly once."
            )

        for column, value in decision.items():
            df.loc[mask, column] = value

        print(f"Finalized article: {article_id}")


    # ========================================================
    # CHECK ALL DECISIONS
    # ========================================================

    allowed_decisions = {"KEEP", "REJECT", "REVIEW"}

    actual_decisions = set(
        df["Review_Decision"].dropna().str.upper()
    )

    invalid = actual_decisions - allowed_decisions

    if invalid:
        raise ValueError(
            f"Invalid review decisions found: {invalid}"
        )

    if df["Review_Decision"].isna().any():
        raise ValueError("Some review decisions are missing.")

    if df["Review_Decision"].str.upper().eq("REVIEW").any():
        unresolved = df.loc[
            df["Review_Decision"].str.upper() == "REVIEW",
            "ID"
        ].tolist()

        raise ValueError(
            f"Unresolved entries remain: {unresolved}"
        )


    # ========================================================
    # CREATE SEPARATE DATASETS
    # ========================================================

    keep_df = df[
        df["Review_Decision"].str.upper() == "KEEP"
    ].copy()

    rejected_df = df[
        df["Review_Decision"].str.upper() == "REJECT"
    ].copy()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CLEAN_DATASET_FILE.parent.mkdir(
        parents=True, exist_ok=True
    )

    # Save finalized review register.
    df.to_csv(FINAL_REVIEW_FILE, index=False)

    # Save approved article-image associations.
    keep_df.to_csv(CLEAN_DATASET_FILE, index=False)

    # Save rejected associations separately.
    rejected_df.to_csv(REJECTED_FILE, index=False)


    # ========================================================
    # DATASET SUMMARY
    # ========================================================

    decision_counts = (
        df["Review_Decision"]
        .str.upper()
        .value_counts()
    )

    category_counts = (
        keep_df["Visual_Category"]
        .value_counts(dropna=False)
    )

    relevance_counts = (
        keep_df["Relevance_Status"]
        .value_counts(dropna=False)
    )

    label_counts = (
        keep_df["Label"]
        .value_counts(dropna=False)
        .sort_index()
    )

    summary = []

    summary.append(
        "MULTI-FAKE-DETECTIVE FINAL DATASET SUMMARY"
    )
    summary.append("=" * 55)

    summary.append(f"Total reviewed associations: {len(df)}")
    summary.append(f"Approved associations: {len(keep_df)}")
    summary.append(f"Rejected associations: {len(rejected_df)}")
    summary.append(
        f"Unresolved associations: "
        f"{decision_counts.get('REVIEW', 0)}"
    )

    summary.append("\nReview decision distribution:")

    for name in ["KEEP", "REJECT", "REVIEW"]:
        summary.append(
            f"{name}: {decision_counts.get(name, 0)}"
        )

    summary.append("\nApproved visual categories:")

    for category, count in category_counts.items():
        summary.append(f"{category}: {count}")

    summary.append("\nApproved relevance distribution:")

    for status, count in relevance_counts.items():
        summary.append(f"{status}: {count}")

    summary.append("\nOriginal label distribution:")

    for label, count in label_counts.items():
        summary.append(f"Label {label}: {count}")

    summary.append(
        "\nNote: Original dataset labels are preserved. "
        "Manual image review assesses image-article relevance, "
        "not factual authenticity."
    )

    summary_text = "\n".join(summary)

    SUMMARY_FILE.write_text(
        summary_text,
        encoding="utf-8"
    )

    # ========================================================
    # FINAL OUTPUT
    # ========================================================

    print("\n" + "=" * 65)
    print("FINALIZATION COMPLETED")
    print("=" * 65)

    print(f"Total entries: {len(df)}")
    print(f"KEEP: {len(keep_df)}")
    print(f"REJECT: {len(rejected_df)}")
    print(
        f"REVIEW: {decision_counts.get('REVIEW', 0)}"
    )

    print("\nGenerated files:")

    print(FINAL_REVIEW_FILE)
    print(CLEAN_DATASET_FILE)
    print(REJECTED_FILE)
    print(SUMMARY_FILE)

    print("\n" + summary_text)


if __name__ == "__main__":
    main()