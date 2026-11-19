import pandas as pd
import requests
from pathlib import Path
from PIL import Image
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import threading
import time


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "dataset"
IMAGE_DIR = DATASET_DIR / "images"
LOG_DIR = DATASET_DIR / "download_logs"

IMAGE_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

WORKERS = 12
TIMEOUT = 20
MAX_RETRIES = 2
BATCH_SIZE = 500

TARGETS = {
    "train.csv": 16000,
    "validate.csv": 2000,
    "test.csv": 2000
}

RANDOM_SEED = 42

thread_local = threading.local()


# ==========================================
# HTTP SESSION
# ==========================================

def get_session():

    if not hasattr(thread_local, "session"):

        thread_local.session = requests.Session()

        thread_local.session.headers.update({
            "User-Agent": "Mozilla/5.0"
        })

    return thread_local.session


# ==========================================
# IMAGE DOWNLOAD
# ==========================================

def download_one(row):

    image_id = str(row["id"])
    image_url = row["image_url"]

    image_path = IMAGE_DIR / f"{image_id}.jpg"
    temp_path = IMAGE_DIR / f"{image_id}.part"

    if image_path.exists():

        return "existing", image_id, ""

    last_error = ""

    for attempt in range(MAX_RETRIES + 1):

        try:

            response = get_session().get(
                image_url,
                timeout=TIMEOUT
            )

            if response.status_code in (404, 410):

                return (
                    "failed",
                    image_id,
                    f"HTTP {response.status_code}"
                )

            response.raise_for_status()

            # Decode the original image.
            with Image.open(BytesIO(response.content)) as image:

                image.load()

                if image.format not in ("JPEG", "PNG", "WEBP"):

                    raise ValueError(
                        f"Unsupported image format: {image.format}"
                    )

                # Convert everything into genuine JPEG.
                image = image.convert("RGB")

                image.save(
                    temp_path,
                    format="JPEG",
                    quality=95
                )

            # Verify the saved JPEG.
            with Image.open(temp_path) as check:

                check.verify()

            # Atomically move to final location.
            temp_path.replace(image_path)

            return "success", image_id, ""

        except Exception as error:

            last_error = str(error)[:200]

            if temp_path.exists():

                try:
                    temp_path.unlink()
                except OSError:
                    pass

            if attempt < MAX_RETRIES:

                time.sleep(0.5 * (attempt + 1))

    return "failed", image_id, last_error


# ==========================================
# EXISTING IMAGE VALIDATION
# ==========================================

def get_existing_images(df):

    existing_ids = set()

    for image_id in tqdm(
        df["id"],
        desc="Checking existing images"
    ):

        image_path = IMAGE_DIR / f"{image_id}.jpg"

        if not image_path.exists():
            continue

        try:

            with Image.open(image_path) as image:

                image.verify()

            # Verify that the image can actually be decoded.
            with Image.open(image_path) as image:

                image.load()

            existing_ids.add(image_id)

        except Exception:

            try:
                image_path.unlink()
            except OSError:
                pass

    return existing_ids


# ==========================================
# MANIFEST SAVING
# ==========================================

def save_manifest(filename, records):

    manifest_path = LOG_DIR / (
        Path(filename).stem + "_manifest.csv"
    )

    new_data = pd.DataFrame(records)

    if manifest_path.exists():

        old_data = pd.read_csv(manifest_path)

        combined = pd.concat(
            [old_data, new_data],
            ignore_index=True
        )

        combined = combined.drop_duplicates(
            subset=["id"],
            keep="last"
        )

    else:

        combined = new_data

    combined.to_csv(
        manifest_path,
        index=False
    )


# ==========================================
# PROCESS DATASET SPLIT
# ==========================================

def process_split(filename, target, all_split_ids):

    csv_path = DATASET_DIR / filename

    df = pd.read_csv(csv_path)

    df = df.dropna(
        subset=["image_url"]
    ).copy()

    df["id"] = df["id"].astype(str)

    df = df.drop_duplicates(
        subset=["id"]
    )

    # Prevent cross-split contamination.
    other_ids = set()

    for other_filename, other_set in all_split_ids.items():

        if other_filename != filename:

            other_ids.update(other_set)

    overlap = set(df["id"]) & other_ids

    if overlap:

        raise RuntimeError(
            f"Found {len(overlap)} overlapping IDs in {filename}. "
            "Stopping to prevent data leakage."
        )

    print("\n==========================================")
    print("Processing:", filename)
    print("==========================================")

    existing_ids = get_existing_images(df)

    already_available = len(existing_ids)

    remaining = max(
        0,
        target - already_available
    )

    print("Target:", target)
    print("Existing valid images:", already_available)
    print("Additional images required:", remaining)

    if remaining == 0:

        print("Target already achieved.")

        return

    # Only select records without existing images.
    pending = df[
        ~df["id"].isin(existing_ids)
    ].copy()

    pending = pending.sample(
        frac=1,
        random_state=RANDOM_SEED
    ).reset_index(drop=True)

    successful = 0
    failed = 0

    manifest_records = []

    print("\nStarting randomized batch downloads...")

    for start in range(
        0,
        len(pending),
        BATCH_SIZE
    ):

        if successful >= remaining:
            break

        batch = pending.iloc[
            start:start + BATCH_SIZE
        ]

        print(
            f"\nBatch {start // BATCH_SIZE + 1}"
            f" | Batch size: {len(batch)}"
            f" | Success: {successful}/{remaining}"
        )

        batch_success = 0

        with ThreadPoolExecutor(
            max_workers=WORKERS
        ) as executor:

            futures = {
                executor.submit(download_one, row): row
                for row in batch.to_dict("records")
            }

            for future in tqdm(
                as_completed(futures),
                total=len(futures),
                desc="Downloading"
            ):

                try:

                    status, image_id, error = future.result()

                    row = futures[future]

                    if status == "success":

                        successful += 1
                        batch_success += 1

                    elif status == "failed":

                        failed += 1

                    else:

                        # Another process may have created the file.
                        status = "existing"

                    manifest_records.append({
                        "id": image_id,
                        "split": filename,
                        "image_url": row["image_url"],
                        "status": status,
                        "error": error
                    })

                except Exception as error:

                    row = futures[future]

                    failed += 1

                    manifest_records.append({
                        "id": str(row["id"]),
                        "split": filename,
                        "image_url": row["image_url"],
                        "status": "failed",
                        "error": str(error)[:200]
                    })

        # Save progress after every batch.
        save_manifest(
            filename,
            manifest_records
        )

        manifest_records = []

        print(
            f"Batch completed. "
            f"New successful images: {batch_success}"
        )

        if successful >= remaining:
            break

    total_available = already_available + successful

    print("\n========== SPLIT SUMMARY ==========")

    print("Dataset:", filename)
    print("Existing images:", already_available)
    print("New successful images:", successful)
    print("Failed downloads:", failed)
    print("Total available:", total_available)
    print("Target:", target)

    if total_available < target:

        print(
            "\nTarget not reached. "
            "Run the downloader again to resume."
        )

    else:

        print("\nTarget successfully achieved!")


# ==========================================
# MAIN
# ==========================================

def main():

    print("\n==========================================")
    print("    MULTIMODAL IMAGE DOWNLOADER")
    print("==========================================")

    print("Workers:", WORKERS)
    print("Batch size:", BATCH_SIZE)
    print("Image directory:", IMAGE_DIR)

    # Load all split IDs before downloading.
    all_split_ids = {}

    for filename in TARGETS:

        df = pd.read_csv(
            DATASET_DIR / filename,
            usecols=["id"]
        )

        all_split_ids[filename] = set(
            df["id"].dropna().astype(str)
        )

    # Check for cross-split overlap.
    filenames = list(all_split_ids)

    for i in range(len(filenames)):

        for j in range(i + 1, len(filenames)):

            overlap = (
                all_split_ids[filenames[i]]
                & all_split_ids[filenames[j]]
            )

            if overlap:

                raise RuntimeError(
                    f"Split overlap detected: "
                    f"{filenames[i]} and {filenames[j]}"
                )

    print("\nSplit overlap check: PASSED")

    for filename, target in TARGETS.items():

        process_split(
            filename,
            target,
            all_split_ids
        )

    print("\n==========================================")
    print("          DOWNLOAD COMPLETE")
    print("==========================================")

    total_images = len(
        list(IMAGE_DIR.glob("*.jpg"))
    )

    print("Total image files:", total_images)

    print(
        "Manifest directory:",
        LOG_DIR
    )

    print("==========================================\n")


if __name__ == "__main__":

    main()
