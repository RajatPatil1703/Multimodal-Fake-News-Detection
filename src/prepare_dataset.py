import pandas as pd
from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"

# Dataset files
TRAIN_FILE = DATASET_DIR / "multimodal_train.tsv"
VALID_FILE = DATASET_DIR / "multimodal_validate.tsv"
TEST_FILE = DATASET_DIR / "multimodal_test_public.tsv"


def prepare_data(file_path, output_name):
    print(f"\nProcessing {file_path.name}...")

    # Load dataset
    df = pd.read_csv(file_path, sep="\t")

    # Keep required columns
    df = df[["id", "title", "image_url", "2_way_label"]].copy()

    # Rename label column
    df.rename(columns={"2_way_label": "label"}, inplace=True)

    # Remove records without titles
    df.dropna(subset=["title"], inplace=True)

    # Convert labels to integers
    df["label"] = df["label"].astype(int)

    # Remove duplicate records
    df.drop_duplicates(subset=["id"], inplace=True)

    # Save prepared dataset
    output_path = DATASET_DIR / output_name
    df.to_csv(output_path, index=False)

    print(f"Saved: {output_path.name}")
    print(f"Total records: {len(df)}")
    print("Label distribution:")
    print(df["label"].value_counts().sort_index())


if __name__ == "__main__":
    prepare_data(TRAIN_FILE, "train.csv")
    prepare_data(VALID_FILE, "validate.csv")
    prepare_data(TEST_FILE, "test.csv")

    print("\nDataset preparation completed!")
