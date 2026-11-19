import torch
import torch.nn as nn


# ============================================================
# TEXT-ONLY MODEL (BiLSTM)
# ============================================================

class TextOnlyModel(nn.Module):

    def __init__(
        self,
        vocab_size=10000,
        embedding_dim=128,
        hidden_size=128
    ):

        super(TextOnlyModel, self).__init__()

        # TEXT EMBEDDING
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=0
        )

        self.embedding_dropout = nn.Dropout(0.3)

        # BIDIRECTIONAL LSTM
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            batch_first=True,
            bidirectional=True
        )

        # FEATURE EXTRACTION
        self.text_fc = nn.Sequential(
            nn.Linear(hidden_size * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.5)
        )

        # CLASSIFICATION
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 2)
        )

    def forward(self, text):

        text = self.embedding(text)
        text = self.embedding_dropout(text)

        _, (hidden, _) = self.lstm(text)

        text_features = torch.cat(
            (hidden[-2], hidden[-1]),
            dim=1
        )

        text_features = self.text_fc(text_features)

        output = self.classifier(text_features)

        return output


# ============================================================
# IMAGE-ONLY MODEL (CNN)
# ============================================================

class ImageOnlyModel(nn.Module):

    def __init__(self):

        super(ImageOnlyModel, self).__init__()

        self.image_cnn = nn.Sequential(

            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),

            nn.Dropout(0.4)
        )

        self.classifier = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, 2)
        )

    def forward(self, image):

        image_features = self.image_cnn(image)

        output = self.classifier(image_features)

        return output