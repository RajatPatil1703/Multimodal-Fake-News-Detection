import pandas as pd
import requests
import hashlib
import time
import math

from pathlib import Path
from io import BytesIO
from PIL import Image, ImageOps, ImageDraw
from concurrent.futures import ThreadPoolExecutor, as_completed


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    ROOT / "results" / "recent_datasets"
    / "multi_fake_image_validation.csv"
)

IMAGE_DIR = (
    ROOT / "dataset" / "recent" / "multi_fake_detective"
    / "images"
)

CONTACT_DIR = IMAGE_DIR / "contact_sheets"

MAPPING_FILE = (
    ROOT / "results" / "recent_datasets"
    / "multi_fake_image_download_mapping.csv"
)

SUMMARY_FILE = (
    ROOT / "results" / "recent_datasets"
    / "multi_fake_image_download_summary.txt"
)

TIMEOUT = 30
MAX_WORKERS = 5
THUMBNAIL_SIZE = (180, 140)
IMAGES_PER_SHEET = 40

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 Chrome/120.0 Safari/537.36"
    )
}

LABEL_NAMES = {
    0: "Certainly Fake",
    1: "Probably Fake",
    2: "Probably Real",
    3: "Certainly Real"
}


# ============================================================
# IMAGE DOWNLOAD FUNCTION
# ============================================================

def download_image(row):

    article_id = str(row["ID"])

    url = str(row["Image_URL"])

    result = {
        "ID": article_id,
        "Image_URL": url,
        "Download_Status": "FAILED",
        "Image_File": "",
        "Image_Hash": "",
        "Image_Format": "",
        "Width": 0,
        "Height": 0,
        "File_Size_KB": 0,
        "Error": ""
    }

    try:

        response = requests.get(
            url,
            headers=HEADERS,
            timeout=TIMEOUT
        )

        response.raise_for_status()

        image_bytes = response.content

        image_hash = hashlib.sha256(
            image_bytes
        ).hexdigest()

        # Verify the image before processing.
        with Image.open(
            BytesIO(image_bytes)
        ) as image:

            image.verify()

        # Reopen and convert to RGB.
        with Image.open(
            BytesIO(image_bytes)
        ) as image:

            original_format = image.format or ""

            image = ImageOps.exif_transpose(image)

            image = image.convert("RGB")

            width, height = image.size

            if width < 32 or height < 32:

                raise ValueError(
                    "Image dimensions are too small"
                )

            IMAGE_DIR.mkdir(
                parents=True,
                exist_ok=True
            )

            filename = f"{image_hash}.jpg"

            output_path = IMAGE_DIR / filename

            # Save only once if duplicate image content exists.
            if not output_path.exists():

                image.save(
                    output_path,
                    format="JPEG",
                    quality=95,
                    optimize=True
                )

            result.update({
                "Download_Status": "SUCCESS",
                "Image_File": str(output_path.relative_to(ROOT)),
                "Image_Hash": image_hash,
                "Image_Format": original_format,
                "Width": width,
                "Height": height,
                "File_Size_KB": round(
                    output_path.stat().st_size / 1024,
                    2
                )
            })

    except Exception as error:

        result["Error"] = str(error)

    return result


# ============================================================
# CONTACT SHEET GENERATION
# ============================================================

def generate_contact_sheets(df):

    CONTACT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    successful = df[
        df["Download_Status"] == "SUCCESS"
    ].copy()

    successful = successful.drop_duplicates(
        subset=["Image_Hash"]
    )

    records = successful.to_dict("records")

    columns = 5

    rows_per_sheet = math.ceil(
        IMAGES_PER_SHEET / columns
    )

    sheet_width = columns * 220

    sheet_height = rows_per_sheet * 195

    total_sheets = math.ceil(
        len(records) / IMAGES_PER_SHEET
    )

    print("\nGenerating contact sheets...")

    for sheet_index in range(total_sheets):

        start = sheet_index * IMAGES_PER_SHEET

        end = start + IMAGES_PER_SHEET

        batch = records[start:end]

        sheet = Image.new(
            "RGB",
            (sheet_width, sheet_height),
            "white"
        )

        draw = ImageDraw.Draw(sheet)

        for index, record in enumerate(batch):

            image_path = ROOT / record["Image_File"]

            with Image.open(image_path) as image:

                image = image.convert("RGB")

                image.thumbnail(
                    THUMBNAIL_SIZE
                )

                column = index % columns

                row = index // columns

                x = column * 220 + 20

                y = row * 195 + 10

                sheet.paste(
                    image,
                    (x, y)
                )

                article_id = record["ID"]

                draw.text(
                    (x, y + 145),
                    f"ID: {article_id}",
                    fill="black"
                )

                draw.text(
                    (x, y + 160),
                    f"{record['Width']}x{record['Height']}",
                    fill="black"
                )

        output_path = (
            CONTACT_DIR
            / f"contact_sheet_{sheet_index + 1}.jpg"
        )

        sheet.save(
            output_path,
            quality=90
        )

        print("Created:", output_path)


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n==========================================")
    print("MULTI-FAKE-DETECTIVE IMAGE DOWNLOADER")
    print("==========================================")

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    # Select records with validated image URLs.
    candidates = df[
        (df["Image_Status"] == "VALID")
        & df["Image_URL"].notna()
        & df["Image_URL"].astype(str).str.strip().ne("")
    ].copy()

    print("\nTotal article records:", len(df))

    print(
        "Articles with validated image URLs:",
        len(candidates)
    )

    unique_urls = candidates[
        "Image_URL"
    ].drop_duplicates().tolist()

    print(
        "Unique URLs to download:",
        len(unique_urls)
    )

    # One representative row per unique URL.
    unique_records = (
        candidates.drop_duplicates(
            subset=["Image_URL"]
        )
    )

    results = []

    # Download unique URLs.
    print("\nDownloading images...")

    with ThreadPoolExecutor(
        max_workers=MAX_WORKERS
    ) as executor:

        futures = [
            executor.submit(download_image, row)
            for _, row in unique_records.iterrows()
        ]

        for index, future in enumerate(
            as_completed(futures),
            start=1
        ):

            result = future.result()

            results.append(result)

            print(
                f"[{index}/{len(futures)}] "
                f"{result['Download_Status']} | "
                f"ID: {result['ID']}"
            )

            # Small delay between progress updates.
            time.sleep(0.05)

    download_df = pd.DataFrame(results)

    # Map each URL's result back to every corresponding article.
    output_df = df.merge(
        download_df,
        on="Image_URL",
        how="left",
        suffixes=("", "_Downloaded"),
        validate="many_to_one"
    )

    output_df["Download_Status"] = (
        output_df["Download_Status"].fillna("NOT_ATTEMPTED")
    )

    output_df["Image_File"] = (
        output_df["Image_File"].fillna("")
    )

    output_df["Image_Hash"] = (
        output_df["Image_Hash"].fillna("")
    )

    # Preserve original article IDs and labels in the mapping.
    output_df.to_csv(
        MAPPING_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    # Generate visual contact sheets.
    generate_contact_sheets(
        download_df
    )

    # ========================================================
    # SUMMARY
    # ========================================================

    successful = (
        download_df["Download_Status"] == "SUCCESS"
    ).sum()

    failed = len(download_df) - successful

    unique_images = download_df[
        download_df["Download_Status"] == "SUCCESS"
    ]["Image_Hash"].nunique()

    summary = []

    summary.append(
        "MULTI-FAKE-DETECTIVE IMAGE DOWNLOAD SUMMARY"
    )

    summary.append("=" * 55)

    summary.append(
        f"Article records: {len(df)}"
    )

    summary.append(
        f"Unique URLs attempted: {len(download_df)}"
    )

    summary.append(
        f"Successful downloads: {successful}"
    )

    summary.append(
        f"Failed downloads: {failed}"
    )

    summary.append(
        f"Unique image contents: {unique_images}"
    )

    summary.append(
        f"Article-image mappings: "
        f"{(output_df['Download_Status'] == 'SUCCESS').sum()}"
    )

    summary.append("")
    summary.append("OUTPUT LOCATIONS")
    summary.append("-" * 55)

    summary.append(str(IMAGE_DIR))

    summary.append(str(CONTACT_DIR))

    summary.append(str(MAPPING_FILE))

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

    print("\nImage downloading completed.")


if __name__ == "__main__":
    main()