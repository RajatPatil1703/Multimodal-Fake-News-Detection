import torch
import torch.nn as nn


class FakeNewsModel(nn.Module):

    def __init__(self, vocab_size=10000, embedding_dim=128):

        super(FakeNewsModel, self).__init__()

        # TEXT BRANCH
        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=0
        )

        self.embedding_dropout = nn.Dropout(0.3)

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=128,
            batch_first=True,
            bidirectional=True
        )

        self.text_fc = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5)
        )

        # IMAGE BRANCH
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

        self.image_fc = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(0.4)
        )

        # MULTIMODAL FUSION
        self.classifier = nn.Sequential(

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(128, 2)
        )

    def forward(self, text, image):

        # Text features
        text = self.embedding(text)

        text = self.embedding_dropout(text)

        _, (hidden, _) = self.lstm(text)

        text_features = torch.cat(
            (hidden[-2], hidden[-1]),
            dim=1
        )

        text_features = self.text_fc(text_features)

        # Image features
        image_features = self.image_cnn(image)

        image_features = self.image_fc(image_features)

        # Feature fusion
        combined = torch.cat(
            (text_features, image_features),
            dim=1
        )

        # Classification
        output = self.classifier(combined)

        return output