import torch
import torch.nn as nn

from transformers import AutoModel
from torchvision.models import resnet18, ResNet18_Weights


# ============================================================
# CONFIGURATION
# ============================================================

TEXT_MODEL_NAME = "FacebookAI/xlm-roberta-base"

NUM_TEXT_FEATURES = 768
NUM_IMAGE_FEATURES = 512
FUSION_FEATURES = 1280

NUM_CLASSES_FOUR = 4
NUM_CLASSES_BINARY = 2


# ============================================================
# MULTIMODAL FEATURE EXTRACTOR
# ============================================================

class MultiFakeFeatureExtractor(nn.Module):

    def __init__(self):

        super().__init__()

        # ----------------------------------------------------
        # TEXT ENCODER: XLM-RoBERTa
        # ----------------------------------------------------

        self.text_encoder = AutoModel.from_pretrained(
            TEXT_MODEL_NAME
        )

        # Freeze pretrained text encoder
        for parameter in self.text_encoder.parameters():
            parameter.requires_grad = False

        # ----------------------------------------------------
        # IMAGE ENCODER: ResNet-18
        # ----------------------------------------------------

        self.image_encoder = resnet18(
            weights=ResNet18_Weights.DEFAULT
        )

        # Remove original ImageNet classification layer
        self.image_encoder.fc = nn.Identity()

        # Freeze pretrained image encoder
        for parameter in self.image_encoder.parameters():
            parameter.requires_grad = False

        # ----------------------------------------------------
        # FEATURE DIMENSIONS
        # ----------------------------------------------------

        self.text_features = NUM_TEXT_FEATURES
        self.image_features = NUM_IMAGE_FEATURES
        self.fusion_features = FUSION_FEATURES

    def extract_text_features(
        self,
        input_ids,
        attention_mask
    ):

        with torch.no_grad():

            outputs = self.text_encoder(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            # First token representation
            features = outputs.last_hidden_state[:, 0, :]

        return features

    def extract_image_features(self, images):

        with torch.no_grad():

            features = self.image_encoder(images)

        return features

    def forward(
        self,
        input_ids,
        attention_mask,
        images
    ):

        text_features = self.extract_text_features(
            input_ids,
            attention_mask
        )

        image_features = self.extract_image_features(
            images
        )

        combined_features = torch.cat(
            (text_features, image_features),
            dim=1
        )

        return combined_features


# ============================================================
# FOUR-CLASS CLASSIFIER
# ============================================================

class MultiFakeFourClassClassifier(nn.Module):

    def __init__(self):

        super().__init__()

        self.classifier = nn.Sequential(

            nn.Linear(FUSION_FEATURES, 256),

            nn.ReLU(),

            nn.Dropout(0.3),

            nn.Linear(256, 128),

            nn.ReLU(),

            nn.Dropout(0.2),

            nn.Linear(128, NUM_CLASSES_FOUR)
        )

    def forward(self, features):

        return self.classifier(features)


# ============================================================
# BINARY CLASSIFIER
# ============================================================

class MultiFakeBinaryClassifier(nn.Module):

    def __init__(self):

        super().__init__()

        self.classifier = nn.Sequential(

            nn.Linear(FUSION_FEATURES, 256),

            nn.ReLU(),

            nn.Dropout(0.3),

            nn.Linear(256, 128),

            nn.ReLU(),

            nn.Dropout(0.2),

            nn.Linear(128, NUM_CLASSES_BINARY)
        )

    def forward(self, features):

        return self.classifier(features)


# ============================================================
# COMPLETE MODEL
# ============================================================

class MultiFakeMultimodalModel(nn.Module):

    def __init__(self, classification_mode="four_class"):

        super().__init__()

        self.feature_extractor = MultiFakeFeatureExtractor()

        if classification_mode == "four_class":

            self.classifier = MultiFakeFourClassClassifier()

        elif classification_mode == "binary":

            self.classifier = MultiFakeBinaryClassifier()

        else:

            raise ValueError(
                "classification_mode must be "
                "'four_class' or 'binary'"
            )

        self.classification_mode = classification_mode

    def forward(
        self,
        input_ids,
        attention_mask,
        images
    ):

        features = self.feature_extractor(
            input_ids,
            attention_mask,
            images
        )

        output = self.classifier(features)

        return output