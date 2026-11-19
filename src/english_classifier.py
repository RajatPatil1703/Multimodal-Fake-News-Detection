from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import AutoTokenizer, AutoModel


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = (
    PROJECT_ROOT
    / "models"
    / "english_verification"
    / "deberta-v3-base"
)

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "models"
    / "english_verification"
    / "classifier"
    / "best_model.pth"
)

MAX_LENGTH = 128


class DebertaNewsClassifier(nn.Module):

    def __init__(self, model_directory):

        super().__init__()

        self.encoder = AutoModel.from_pretrained(
            str(model_directory),
            local_files_only=True
        )

        hidden_size = self.encoder.config.hidden_size

        for parameter in self.encoder.parameters():
            parameter.requires_grad = False

        for layer in self.encoder.encoder.layer[-4:]:
            for parameter in layer.parameters():
                parameter.requires_grad = True

        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(hidden_size, 256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, 2)
        )

    def forward(self, input_ids, attention_mask):

        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        pooled_output = outputs.last_hidden_state[:, 0, :]

        return self.classifier(pooled_output)


class EnglishNewsClassifier:

    def __init__(self):

        if not MODEL_DIR.exists():
            raise FileNotFoundError(
                f"DeBERTa model not found: {MODEL_DIR}"
            )

        if not CHECKPOINT_PATH.exists():
            raise FileNotFoundError(
                f"Classifier checkpoint not found: {CHECKPOINT_PATH}"
            )

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        print(f"Loading English classifier on {self.device}...")

        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location="cpu",
            weights_only=True
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(MODEL_DIR),
            local_files_only=True
        )

        self.model = DebertaNewsClassifier(MODEL_DIR)

        self.model.load_state_dict(
            checkpoint["trainable_state"],
            strict=False
        )

        self.model = self.model.to(
            device=self.device,
            dtype=torch.float32
        )

        self.model.eval()

        self.max_length = checkpoint["max_length"]

        self.class_mapping = checkpoint["class_mapping"]

        print("English classifier loaded successfully.")

        print("Checkpoint epoch:", checkpoint["epoch"])

    def predict(self, text):

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Please provide valid English text.")

        encoded = self.tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )

        input_ids = encoded["input_ids"].to(self.device)

        attention_mask = encoded["attention_mask"].to(self.device)

        with torch.inference_mode():

            if self.device.type == "cuda":

                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16
                ):

                    logits = self.model(
                        input_ids,
                        attention_mask
                    )

            else:

                logits = self.model(
                    input_ids,
                    attention_mask
                )

            probabilities = F.softmax(logits.float(), dim=1)[0]

        predicted_class = int(torch.argmax(probabilities).item())

        return {
            "prediction": self.class_mapping[predicted_class],
            "class_id": predicted_class,
            "fake_probability": float(probabilities[0].item()),
            "real_probability": float(probabilities[1].item()),
            "model": "DeBERTa-v3-base",
            "checkpoint_epoch": 2
        }