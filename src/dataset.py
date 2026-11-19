import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
from pathlib import Path
from torchvision import transforms


class FakeNewsDataset(Dataset):

    def __init__(self, csv_file):

        self.data = pd.read_csv(csv_file)

        self.transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):

        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        # Load text
        text = str(row["title"])

        # Load image
        image_path = Path(row["image_path"])

        with Image.open(image_path) as img:
            image = img.convert("RGB")
            image = self.transform(image)

        # Load label
        label = torch.tensor(
            int(row["label"]),
            dtype=torch.long
        )

        return {
            "text": text,
            "image": image,
            "label": label
        }


if __name__ == "__main__":

    BASE_DIR = Path(__file__).resolve().parent.parent
    DATASET_DIR = BASE_DIR / "dataset"

    dataset = FakeNewsDataset(
        DATASET_DIR / "multimodal_train.csv"
    )

    sample = dataset[0]

    print("\nDataset Loader Test Successful!")
    print("Total samples:", len(dataset))
    print("Text:", sample["text"])
    print("Image shape:", sample["image"].shape)
    print("Label:", sample["label"].item())