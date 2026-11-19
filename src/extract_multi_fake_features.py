import gc
import torch
import pandas as pd
import numpy as np

from pathlib import Path
from PIL import Image
from tqdm import tqdm

from transformers import AutoTokenizer, AutoModel
from torchvision.models import resnet18, ResNet18_Weights
from torchvision import transforms


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    ROOT / "dataset/recent/multi_fake_detective/"
    / "multi_fake_experimental.csv"
)

OUTPUT_DIR = ROOT / "results/recent_datasets/"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TEXT_OUTPUT = OUTPUT_DIR / "multi_fake_text_features.npz"
IMAGE_OUTPUT = OUTPUT_DIR / "multi_fake_image_features.npz"
METADATA_OUTPUT = OUTPUT_DIR / "multi_fake_feature_metadata.csv"

TEXT_MODEL = "FacebookAI/xlm-roberta-base"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

TEXT_BATCH_SIZE = 2
IMAGE_BATCH_SIZE = 8

MAX_LENGTH = 256

USE_FP16 = DEVICE.type == "cuda"


# ============================================================
# GPU INFORMATION
# ============================================================

def show_gpu_information():

    print("\nDEVICE:", DEVICE)

    if DEVICE.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

        free, total = torch.cuda.mem_get_info()

        print(
            f"Free VRAM: {free / 1024**3:.2f} GB"
        )

        print(
            f"Total VRAM: {total / 1024**3:.2f} GB"
        )


# ============================================================
# LOAD DATASET
# ============================================================

def load_dataset():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE, encoding="utf-8-sig")

    required = [
        "ID",
        "Text",
        "Image_Path",
        "Label"
    ]

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df["Image_Path"] = (
        df["Image_Path"]
        .astype(str)
        .str.replace("\\", "/", regex=False)
    )

    df["Text"] = df["Text"].fillna("").astype(str)

    df["Label"] = pd.to_numeric(
        df["Label"], errors="raise"
    ).astype(int)

    if not df["Label"].isin([0, 1, 2, 3]).all():
        raise ValueError("Invalid labels detected.")

    if df["ID"].duplicated().any():
        raise ValueError("Duplicate article IDs detected.")

    for path in df["Image_Path"]:
        if not Path(path).is_file():
            raise FileNotFoundError(
                f"Image not found: {path}"
            )

    print("\nDataset records:", len(df))

    return df


# ============================================================
# TEXT FEATURE EXTRACTION
# ============================================================

def extract_text_features(df):

    print("\n" + "=" * 60)
    print("XLM-RoBERTa TEXT FEATURE EXTRACTION")
    print("=" * 60)

    tokenizer = AutoTokenizer.from_pretrained(
        TEXT_MODEL
    )

    model = AutoModel.from_pretrained(
        TEXT_MODEL
    )

    model.eval()

    model.to(DEVICE)

    if USE_FP16:
        model.half()

    for parameter in model.parameters():
        parameter.requires_grad = False

    all_features = []

    texts = df["Text"].tolist()

    for start in tqdm(
        range(0, len(texts), TEXT_BATCH_SIZE),
        desc="Text batches"
    ):

        batch_texts = texts[
            start:start + TEXT_BATCH_SIZE
        ]

        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

        input_ids = encoded["input_ids"].to(DEVICE)

        attention_mask = encoded["attention_mask"].to(DEVICE)

        with torch.inference_mode():

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            # Attention-mask-aware mean pooling.
            hidden = outputs.last_hidden_state

            mask = attention_mask.unsqueeze(-1).to(
                hidden.dtype
            )

            summed = (hidden * mask).sum(dim=1)

            counts = mask.sum(dim=1).clamp(min=1)

            features = summed / counts

        all_features.append(
            features.float().cpu().numpy()
        )

        del encoded, input_ids, attention_mask
        del outputs, hidden, mask, summed, counts, features

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    del model, tokenizer
    gc.collect()

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    features_array = np.concatenate(
        all_features,
        axis=0
    )

    np.savez_compressed(
        TEXT_OUTPUT,
        features=features_array,
        ids=df["ID"].to_numpy()
    )

    print("\nText feature shape:", features_array.shape)

    print("Saved:", TEXT_OUTPUT)

    return features_array


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

def get_image_transform():

    return transforms.Compose([

        transforms.Resize(256),

        transforms.CenterCrop(224),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

    ])


# ============================================================
# IMAGE FEATURE EXTRACTION
# ============================================================

def extract_image_features(df):

    print("\n" + "=" * 60)
    print("RESNET-18 IMAGE FEATURE EXTRACTION")
    print("=" * 60)

    model = resnet18(
        weights=ResNet18_Weights.DEFAULT
    )

    model.fc = torch.nn.Identity()

    model.eval()

    model.to(DEVICE)

    if USE_FP16:
        model.half()

    for parameter in model.parameters():
        parameter.requires_grad = False

    transform = get_image_transform()

    paths = df["Image_Path"].tolist()

    all_features = []

    for start in tqdm(
        range(0, len(paths), IMAGE_BATCH_SIZE),
        desc="Image batches"
    ):

        batch_paths = paths[
            start:start + IMAGE_BATCH_SIZE
        ]

        batch_images = []

        for path in batch_paths:

            with Image.open(path) as image:

                image = image.convert("RGB")

                image_tensor = transform(image)

                batch_images.append(image_tensor)

        images = torch.stack(
            batch_images
        ).to(DEVICE)

        if USE_FP16:
            images = images.half()

        with torch.inference_mode():

            features = model(images)

        all_features.append(
            features.float().cpu().numpy()
        )

        del images, features, batch_images

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    del model
    gc.collect()

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    features_array = np.concatenate(
        all_features,
        axis=0
    )

    np.savez_compressed(
        IMAGE_OUTPUT,
        features=features_array,
        ids=df["ID"].to_numpy()
    )

    print("\nImage feature shape:", features_array.shape)

    print("Saved:", IMAGE_OUTPUT)

    return features_array


# ============================================================
# SAVE FEATURE METADATA
# ============================================================

def save_metadata(df, text_features, image_features):

    if len(df) != len(text_features):
        raise ValueError("Text feature count mismatch.")

    if len(df) != len(image_features):
        raise ValueError("Image feature count mismatch.")

    metadata_columns = [
        column for column in [
            "ID",
            "Label",
            "Label_Name",
            "Encoding_Quality",
            "Contains_Replacement_Character",
            "Replacement_Character_Count",
            "Visual_Category",
            "Relevance_Status"
        ]
        if column in df.columns
    ]

    metadata = df[metadata_columns].copy()

    metadata["Text_Features_Index"] = np.arange(len(df))

    metadata["Image_Features_Index"] = np.arange(len(df))

    metadata.to_csv(
        METADATA_OUTPUT,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nMetadata saved:", METADATA_OUTPUT)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("MULTI-FAKE-DETECTIVE GPU FEATURE EXTRACTION")
    print("=" * 65)

    show_gpu_information()

    df = load_dataset()

    text_features = extract_text_features(df)

    image_features = extract_image_features(df)

    save_metadata(
        df,
        text_features,
        image_features
    )

    print("\n" + "=" * 65)
    print("FEATURE EXTRACTION COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print("Records:", len(df))

    print("Text dimensions:", text_features.shape)

    print("Image dimensions:", image_features.shape)

    print("Fusion dimensions:", (
        text_features.shape[1]
        + image_features.shape[1]
    ))


if __name__ == "__main__":
    main()