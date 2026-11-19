import pandas as pd
from pathlib import Path
from PIL import Image
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "dataset"
IMAGE_DIR = DATASET_DIR / "images"

SPLITS = {
    "Training": "train.csv",
    "Validation": "validate.csv",
    "Testing": "test.csv"
}

print("\n======================================")
print("     DATASET VERIFICATION")
print("======================================")

for split_name, filename in SPLITS.items():

    df = pd.read_csv(DATASET_DIR / filename)

    df["id"] = df["id"].astype(str)

    valid = 0
    missing = 0
    corrupted = 0

    print(f"\nChecking {split_name} dataset...")

    for image_id in tqdm(df["id"]):

        image_path = IMAGE_DIR / f"{image_id}.jpg"

        if not image_path.exists():
            missing += 1
            continue

        try:
            with Image.open(image_path) as image:
                image.verify()

            with Image.open(image_path) as image:
                image.load()

            valid += 1

        except Exception:
            corrupted += 1

    print(f"\n{split_name} Results")
    print("Valid images:", valid)
    print("Missing images:", missing)
    print("Corrupted images:", corrupted)
    print("Total records:", len(df))

print("\n======================================")
print("       VERIFICATION COMPLETED")
print("======================================")