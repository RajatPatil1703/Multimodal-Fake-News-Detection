import hashlib
from pathlib import Path

import pandas as pd
from PIL import Image, UnidentifiedImageError


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    ROOT
    / "dataset/recent/multi_fake_detective/"
    / "multi_fake_articles_reviewed.csv"
)

OUTPUT_DIR = ROOT / "results/recent_datasets"

REPORT_FILE = (
    OUTPUT_DIR / "multi_fake_final_validation_report.csv"
)

VALID_DATASET_FILE = (
    ROOT
    / "dataset/recent/multi_fake_detective/"
    / "multi_fake_articles_validated.csv"
)

SUMMARY_FILE = (
    OUTPUT_DIR / "multi_fake_final_validation_summary.txt"
)


# ============================================================
# DATASET CONFIGURATION
# ============================================================

VALID_LABELS = {0, 1, 2, 3}

LABEL_NAMES = {
    0: "Certainly Fake",
    1: "Probably Fake",
    2: "Probably Real",
    3: "Certainly Real"
}

MIN_TEXT_WORDS = 50


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def calculate_sha256(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def resolve_image_path(image_path):

    if pd.isna(image_path) or not str(image_path).strip():
        return None

    path = Path(str(image_path))

    if not path.is_absolute():
        path = ROOT / path

    return path


def validate_image(image_path):

    result = {
        "Image_Exists": False,
        "Image_Valid": False,
        "Image_Format": None,
        "Image_Width": None,
        "Image_Height": None,
        "Image_SHA256": None,
        "Image_Error": None
    }

    path = resolve_image_path(image_path)

    if path is None:
        result["Image_Error"] = "Missing image path"
        return result

    if not path.exists():
        result["Image_Error"] = "Image file not found"
        return result

    result["Image_Exists"] = True

    try:

        with Image.open(path) as image:

            image.verify()

        with Image.open(path) as image:

            image.load()

            result["Image_Format"] = image.format
            result["Image_Width"] = image.width
            result["Image_Height"] = image.height

            if image.width < 32 or image.height < 32:
                result["Image_Error"] = "Image dimensions too small"
                return result

        result["Image_SHA256"] = calculate_sha256(path)
        result["Image_Valid"] = True

    except (UnidentifiedImageError, OSError, ValueError) as error:

        result["Image_Error"] = str(error)

    except Exception as error:

        result["Image_Error"] = (
            f"Unexpected validation error: {error}"
        )

    return result


# ============================================================
# MAIN VALIDATION
# ============================================================

def main():

    print("=" * 65)
    print("MULTI-FAKE-DETECTIVE FINAL DATASET VALIDATION")
    print("=" * 65)

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Dataset not found:\n{INPUT_FILE}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_FILE)

    print(f"\nLoaded records: {len(df)}")

    required_columns = [
        "ID",
        "Label",
        "Title",
        "Text",
        "Image_Path"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if df["ID"].duplicated().any():

        duplicate_ids = df.loc[
            df["ID"].duplicated(keep=False), "ID"
        ].tolist()

        raise ValueError(
            f"Duplicate article IDs found: {duplicate_ids}"
        )

    # --------------------------------------------------------
    # TEXT VALIDATION
    # --------------------------------------------------------

    df["Text"] = df["Text"].fillna("").astype(str)

    df["Text_Word_Count"] = (
        df["Text"].str.split().str.len()
    )

    df["Text_Available"] = (
        df["Text"].str.strip().ne("")
    )

    df["Text_Usable"] = (
        df["Text_Word_Count"] >= MIN_TEXT_WORDS
    )

    # --------------------------------------------------------
    # LABEL VALIDATION
    # --------------------------------------------------------

    df["Label_Numeric"] = pd.to_numeric(
        df["Label"], errors="coerce"
    )

    df["Label_Valid"] = (
        df["Label_Numeric"].notna()
        & df["Label_Numeric"].isin(VALID_LABELS)
    )

    df["Label_Name"] = (
        df["Label_Numeric"]
        .map(LABEL_NAMES)
    )

    # --------------------------------------------------------
    # IMAGE VALIDATION
    # --------------------------------------------------------

    print("\nValidating images...")

    image_results = []

    for index, row in df.iterrows():

        result = validate_image(row["Image_Path"])

        image_results.append(result)

        print(
            f"[{index + 1}/{len(df)}] "
            f"Article ID: {row['ID']} | "
            f"{'VALID' if result['Image_Valid'] else 'INVALID'}"
        )

    image_df = pd.DataFrame(image_results)

    df = pd.concat(
        [df.reset_index(drop=True),
         image_df.reset_index(drop=True)],
        axis=1
    )

    # --------------------------------------------------------
    # DUPLICATE IMAGE DETECTION
    # --------------------------------------------------------

    df["Duplicate_Image"] = False

    valid_hashes = df.loc[
        df["Image_Valid"], "Image_SHA256"
    ]

    duplicate_hash_mask = valid_hashes.duplicated(
        keep="first"
    )

    duplicate_indices = valid_hashes[
        duplicate_hash_mask
    ].index

    df.loc[duplicate_indices, "Duplicate_Image"] = True

    # --------------------------------------------------------
    # OVERALL RECORD STATUS
    # --------------------------------------------------------

    df["Record_Usable"] = (
        df["Image_Valid"]
        & df["Text_Usable"]
        & df["Label_Valid"]
    )

    df["Validation_Status"] = df[
        "Record_Usable"
    ].map({
        True: "PASS",
        False: "REVIEW"
    })

    # --------------------------------------------------------
    # SAVE VALIDATION REPORT
    # --------------------------------------------------------

    df.to_csv(REPORT_FILE, index=False)

    # Candidate dataset:
    # Only records with valid images, usable text and labels.

    valid_df = df[
        df["Record_Usable"]
    ].copy()

    valid_df.to_csv(
        VALID_DATASET_FILE,
        index=False
    )

    # --------------------------------------------------------
    # SUMMARY STATISTICS
    # --------------------------------------------------------

    total = len(df)

    image_exists = int(df["Image_Exists"].sum())
    image_valid = int(df["Image_Valid"].sum())

    text_available = int(df["Text_Available"].sum())
    text_usable = int(df["Text_Usable"].sum())

    valid_labels = int(df["Label_Valid"].sum())

    duplicate_images = int(
        df["Duplicate_Image"].sum()
    )

    usable_records = int(
        df["Record_Usable"].sum()
    )

    failed_records = total - usable_records

    summary = []

    summary.append(
        "MULTI-FAKE-DETECTIVE FINAL VALIDATION SUMMARY"
    )

    summary.append("=" * 60)

    summary.append(f"Total records: {total}")

    summary.append("\nIMAGE VALIDATION")
    summary.append(f"Image files existing: {image_exists}")
    summary.append(f"Valid images: {image_valid}")
    summary.append(
        f"Invalid or missing images: {total - image_valid}"
    )

    summary.append("\nTEXT VALIDATION")
    summary.append(f"Non-empty text records: {text_available}")
    summary.append(
        f"Text records with at least {MIN_TEXT_WORDS} words: "
        f"{text_usable}"
    )
    summary.append(
        f"Missing or short text records: {total - text_usable}"
    )

    summary.append("\nLABEL VALIDATION")
    summary.append(f"Valid labels: {valid_labels}")
    summary.append(f"Invalid labels: {total - valid_labels}")

    summary.append("\nDUPLICATE IMAGE VALIDATION")
    summary.append(
        f"Repeated image associations: {duplicate_images}"
    )

    summary.append("\nFINAL RECORD VALIDATION")
    summary.append(f"Usable records: {usable_records}")
    summary.append(f"Records requiring review: {failed_records}")

    summary.append("\nLABEL DISTRIBUTION")

    for label, count in (
        valid_df["Label_Numeric"].value_counts().sort_index().items()
    ):

        summary.append(
            f"{int(label)} - {LABEL_NAMES[int(label)]}: {count}"
        )

    summary.append(
        "\nNote: Duplicate image hashes identify repeated image "
        "content. They do not automatically make an article-image "
        "association invalid."
    )

    summary.append(
        "The usable dataset is a validation candidate, not an "
        "official train/test split."
    )

    summary_text = "\n".join(summary)

    SUMMARY_FILE.write_text(
        summary_text,
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # FINAL OUTPUT
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("VALIDATION COMPLETED")
    print("=" * 65)

    print(f"Total records: {total}")
    print(f"Valid images: {image_valid}")
    print(f"Usable text: {text_usable}")
    print(f"Valid labels: {valid_labels}")
    print(f"Usable records: {usable_records}")
    print(f"Records requiring review: {failed_records}")

    print("\nGenerated files:")

    print(REPORT_FILE)
    print(VALID_DATASET_FILE)
    print(SUMMARY_FILE)

    print("\n" + summary_text)


if __name__ == "__main__":
    main()