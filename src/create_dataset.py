import pandas as pd
from pathlib import Path


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "dataset"
IMAGE_DIR = DATASET_DIR / "images"

SPLITS = {
    "train.csv": "multimodal_train.csv",
    "validate.csv": "multimodal_val.csv",
    "test.csv": "multimodal_test.csv"
}


# ==========================================
# DATASET CREATION
# ==========================================

def create_split(source_file, output_file):

    print(f"\nProcessing {source_file}...")

    df = pd.read_csv(DATASET_DIR / source_file)

    df["id"] = df["id"].astype(str)

    # Remove records without titles or image URLs.
    df = df.dropna(
        subset=["title", "image_url", "label"]
    ).copy()

    # Construct image paths.
    df["image_path"] = df["id"].apply(
        lambda image_id: str(
            IMAGE_DIR / f"{image_id}.jpg"
        )
    )

    # Retain only records with downloaded images.
    df = df[
        df["image_path"].apply(
            lambda path: Path(path).is_file()
        )
    ].copy()

    # Keep required columns.
    df = df[
        ["id", "title", "image_path", "label"]
    ]

    df["label"] = df["label"].astype(int)

    # Save dataset.
    output_path = DATASET_DIR / output_file

    df.to_csv(
        output_path,
        index=False
    )

    print("Output:", output_file)
    print("Total samples:", len(df))

    print("\nClass distribution:")
    print(df["label"].value_counts().sort_index())

    return len(df)


# ==========================================
# MAIN
# ==========================================

def main():

    print("\n======================================")
    print("   MULTIMODAL DATASET PREPARATION")
    print("======================================")

    total = 0

    for source, output in SPLITS.items():

        count = create_split(source, output)

        total += count

    print("\n======================================")
    print("       DATASET PREPARATION DONE")
    print("======================================")

    print("Total multimodal samples:", total)


if __name__ == "__main__":

    main()