import pandas as pd
import requests
import hashlib
import time

from pathlib import Path
from io import BytesIO
from PIL import Image
from concurrent.futures import ThreadPoolExecutor, as_completed


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    ROOT / "dataset" / "recent" / "multi_fake_detective"
    / "multi_fake_articles_labelled.csv"
)

OUTPUT_DIR = ROOT / "results" / "recent_datasets"

OUTPUT_FILE = (
    OUTPUT_DIR / "multi_fake_image_validation.csv"
)

SUMMARY_FILE = (
    OUTPUT_DIR / "multi_fake_image_validation_summary.txt"
)

TIMEOUT = 25
MAX_WORKERS = 5

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 Chrome/120.0 Safari/537.36"
    )
}


# ============================================================
# IMAGE VALIDATION FUNCTION
# ============================================================

def validate_image(url):

    result = {
        "Image_URL": url,
        "Image_Status": "FAILED",
        "HTTP_Status": None,
        "Image_Format": "",
        "Image_Width": 0,
        "Image_Height": 0,
        "Image_Size_KB": 0,
        "Image_Hash": "",
        "Image_Error": ""
    }

    if pd.isna(url) or not str(url).strip():

        result["Image_Status"] = "MISSING"
        result["Image_Error"] = "Image URL missing"

        return result

    try:

        response = requests.get(
            str(url),
            headers=HEADERS,
            timeout=TIMEOUT,
            allow_redirects=True
        )

        result["HTTP_Status"] = response.status_code

        response.raise_for_status()

        image_bytes = response.content

        result["Image_Size_KB"] = round(
            len(image_bytes) / 1024, 2
        )

        # Calculate image hash for duplicate detection.
        result["Image_Hash"] = hashlib.sha256(
            image_bytes
        ).hexdigest()

        # Verify that downloaded content is a genuine image.
        with Image.open(
            BytesIO(image_bytes)
        ) as image:

            result["Image_Format"] = image.format or ""

            result["Image_Width"] = image.width

            result["Image_Height"] = image.height

            image.verify()

        # Reopen to check image dimensions.
        with Image.open(
            BytesIO(image_bytes)
        ) as image:

            image.load()

        result["Image_Status"] = "VALID"

    except Exception as error:

        result["Image_Error"] = str(error)

        if result["HTTP_Status"] is not None:

            result["Image_Status"] = (
                "HTTP_FAILED"
                if result["HTTP_Status"] >= 400
                else "INVALID_IMAGE"
            )

        else:

            result["Image_Status"] = "DOWNLOAD_FAILED"

    return result


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n==========================================")
    print("MULTI-FAKE-DETECTIVE IMAGE VALIDATION")
    print("==========================================")

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = {
        "ID",
        "Label",
        "Image_URL"
    }

    missing = required_columns - set(df.columns)

    if missing:

        raise ValueError(
            f"Missing required columns: {missing}"
        )

    print("\nTotal article records:", len(df))

    # Select records with image URLs.
    image_records = df[
        df["Image_URL"].notna()
        & df["Image_URL"].astype(str).str.strip().ne("")
    ].copy()

    print(
        "Articles with image metadata:",
        len(image_records)
    )

    # Validate each unique image URL only once.
    unique_urls = image_records[
        "Image_URL"
    ].drop_duplicates().tolist()

    print("Unique image URLs:", len(unique_urls))

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # ========================================================
    # DOWNLOAD AND VALIDATE
    # ========================================================

    validation_results = []

    print("\nStarting image validation...")

    with ThreadPoolExecutor(
        max_workers=MAX_WORKERS
    ) as executor:

        futures = {
            executor.submit(validate_image, url): url
            for url in unique_urls
        }

        for index, future in enumerate(
            as_completed(futures),
            start=1
        ):

            result = future.result()

            validation_results.append(result)

            print(
                f"[{index}/{len(unique_urls)}] "
                f"{result['Image_Status']} | "
                f"{result['Image_URL'][:85]}"
            )

    validation_df = pd.DataFrame(
        validation_results
    )

    # ========================================================
    # MAP VALIDATION RESULTS TO ARTICLES
    # ========================================================

    output_df = df.merge(
        validation_df,
        on="Image_URL",
        how="left",
        validate="many_to_one"
    )

    output_df["Image_Usable"] = (
        output_df["Image_Status"] == "VALID"
    )

    # ========================================================
    # DETECT DUPLICATE IMAGES
    # ========================================================

    valid_hashes = output_df[
        output_df["Image_Status"] == "VALID"
    ]["Image_Hash"]

    duplicate_hashes = valid_hashes[
        valid_hashes.duplicated(keep=False)
    ]

    duplicate_hash_set = set(
        duplicate_hashes.tolist()
    )

    output_df["Duplicate_Image"] = (
        output_df["Image_Hash"].isin(
            duplicate_hash_set
        )
        & output_df["Image_Hash"].ne("")
    )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    output_df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    # ========================================================
    # SUMMARY
    # ========================================================

    valid_count = (
        validation_df["Image_Status"] == "VALID"
    ).sum()

    failed_count = len(validation_df) - valid_count

    missing_count = (
        output_df["Image_Status"] == "MISSING"
    ).sum()

    duplicate_count = len(duplicate_hash_set)

    summary = []

    summary.append(
        "MULTI-FAKE-DETECTIVE IMAGE VALIDATION SUMMARY"
    )

    summary.append("=" * 55)

    summary.append(
        f"Total article records: {len(df)}"
    )

    summary.append(
        f"Articles with image metadata: {len(image_records)}"
    )

    summary.append(
        f"Unique image URLs tested: {len(unique_urls)}"
    )

    summary.append(
        f"Valid images: {valid_count}"
    )

    summary.append(
        f"Failed image validations: {failed_count}"
    )

    summary.append(
        f"Articles with missing image metadata: {missing_count}"
    )

    summary.append(
        f"Unique duplicate image hashes: {duplicate_count}"
    )

    summary.append("")
    summary.append("IMAGE STATUS DISTRIBUTION")
    summary.append("-" * 55)

    for status, count in (
        validation_df["Image_Status"].value_counts().items()
    ):

        summary.append(
            f"{status}: {count}"
        )

    summary.append("")
    summary.append("LABEL-WISE IMAGE AVAILABILITY")
    summary.append("-" * 55)

    for label, group in output_df.groupby("Label"):

        usable = group["Image_Usable"].sum()

        summary.append(
            f"Label {label}: "
            f"{usable}/{len(group)} usable images"
        )

    summary.append("")
    summary.append("OUTPUT FILES")
    summary.append("-" * 55)

    summary.append(str(OUTPUT_FILE))

    summary_text = "\n".join(summary)

    with open(
        SUMMARY_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(summary_text)

    print("\n==========================================")
    print(summary_text)
    print("==========================================")

    print("\nImage validation completed.")


if __name__ == "__main__":
    main()