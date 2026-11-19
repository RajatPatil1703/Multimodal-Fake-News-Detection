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

LABELLED_FILE = (
    DATASET_DIR / "multi_fake_articles_labelled.csv"
)

IMAGE_MAPPING_FILE = (
    RESULTS_DIR / "multi_fake_image_download_mapping.csv"
)

OUTPUT_FILE = (
    RESULTS_DIR / "multi_fake_image_manual_review.csv"
)

LABEL_NAMES = {
    0: "Certainly Fake",
    1: "Probably Fake",
    2: "Probably Real",
    3: "Certainly Real"
}


# ============================================================
# HELPER
# ============================================================

def normalize_id(value):

    if pd.isna(value):
        return ""

    return str(value).strip().replace(".0", "")


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n==========================================")
    print("MULTI-FAKE IMAGE MANUAL REVIEW REGISTER")
    print("==========================================")

    if not LABELLED_FILE.exists():
        raise FileNotFoundError(LABELLED_FILE)

    if not IMAGE_MAPPING_FILE.exists():
        raise FileNotFoundError(IMAGE_MAPPING_FILE)

    articles = pd.read_csv(LABELLED_FILE)

    images = pd.read_csv(IMAGE_MAPPING_FILE)

    articles["ID"] = articles["ID"].apply(normalize_id)

    images["ID"] = images["ID"].apply(normalize_id)

    # --------------------------------------------------------
    # SELECT IMAGE INFORMATION
    # --------------------------------------------------------

    required_image_columns = {
        "ID",
        "Image_File",
        "Download_Status"
    }

    missing = required_image_columns - set(images.columns)

    if missing:
        raise ValueError(
            f"Missing image mapping columns: {missing}"
        )

    image_columns = [
        "ID",
        "Image_File",
        "Image_Hash",
        "Download_Status",
        "Width",
        "Height"
    ]

    image_columns = [
        col for col in image_columns
        if col in images.columns
    ]

    image_info = images[image_columns].copy()

    # Avoid accidental duplicate article records.
    if image_info["ID"].duplicated().any():
        raise ValueError(
            "Duplicate IDs found in image mapping."
        )

    # --------------------------------------------------------
    # MERGE ARTICLE AND IMAGE INFORMATION
    # --------------------------------------------------------

    review = articles.merge(
        image_info,
        on="ID",
        how="left",
        validate="one_to_one"
    )

    # Only successfully downloaded images need visual review.
    review = review[
        review["Download_Status"] == "SUCCESS"
    ].copy()

    # --------------------------------------------------------
    # PREPARE REVIEW FIELDS
    # --------------------------------------------------------

    review["Label_Name"] = (
        review["Label"].map(LABEL_NAMES)
    )

    review["Image_Path"] = (
        review["Image_File"].apply(
            lambda x: str(ROOT / x) if pd.notna(x) else ""
        )
    )

    review["Visual_Category"] = ""

    review["Relevance_Status"] = ""

    review["Review_Decision"] = ""

    review["Review_Notes"] = ""

    # --------------------------------------------------------
    # ORGANIZE COLUMNS
    # --------------------------------------------------------

    preferred_columns = [
        "ID",
        "Label",
        "Label_Name",
        "Title",
        "Text",
        "Image_File",
        "Image_Path",
        "Image_Hash",
        "Width",
        "Height",
        "Visual_Category",
        "Relevance_Status",
        "Review_Decision",
        "Review_Notes"
    ]

    columns = [
        col for col in preferred_columns
        if col in review.columns
    ]

    review = review[columns]

    review = review.sort_values(
        by="ID"
    )

    # --------------------------------------------------------
    # SAVE REGISTER
    # --------------------------------------------------------

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    review.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    print("\nReview register generated successfully.")

    print("Articles with downloaded images:", len(review))

    print("\nOriginal label distribution:")

    print(
        review["Label_Name"].value_counts().to_string()
    )

    print("\nReview decisions are currently blank.")

    print("\nOutput file:")
    print(OUTPUT_FILE)

    print("\n==========================================")


if __name__ == "__main__":
    main()