import re
import pickle
from collections import Counter
from pathlib import Path

import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence


class TextTokenizer:

    def __init__(self, vocab_size=10000, max_length=40):

        self.vocab_size = vocab_size
        self.max_length = max_length

        self.word_to_index = {
            "<PAD>": 0,
            "<UNK>": 1
        }

    def clean_text(self, text):

        text = str(text).lower()
        text = re.sub(r"[^a-z0-9\s]", " ", text)

        return text.split()

    def fit(self, texts):

        self.word_to_index = {
            "<PAD>": 0,
            "<UNK>": 1
        }

        counter = Counter()

        for text in texts:
            counter.update(self.clean_text(text))

        most_common = counter.most_common(
            self.vocab_size - 2
        )

        for word, _ in most_common:

            if word not in self.word_to_index:

                self.word_to_index[word] = len(
                    self.word_to_index
                )

        print("Vocabulary size:", len(self.word_to_index))

    def encode(self, text):

        words = self.clean_text(text)

        tokens = [
            self.word_to_index.get(word, 1)
            for word in words
        ]

        tokens = tokens[:self.max_length]

        return torch.tensor(tokens, dtype=torch.long)

    def save(self, path):

        with open(path, "wb") as file:
            pickle.dump(self, file)

    @staticmethod
    def load(path):

        with open(path, "rb") as file:
            return pickle.load(file)


if __name__ == "__main__":

    BASE_DIR = Path(__file__).resolve().parent.parent
    DATASET_DIR = BASE_DIR / "dataset"
    MODEL_DIR = BASE_DIR / "models"

    MODEL_DIR.mkdir(exist_ok=True)

    # Load training headlines
    df = pd.read_csv(
        DATASET_DIR / "multimodal_train.csv"
    )

    # Build vocabulary using training data only
    tokenizer = TextTokenizer(
        vocab_size=10000,
        max_length=40
    )

    tokenizer.fit(df["title"].fillna("").tolist())

    # Save tokenizer
    tokenizer.save(
        MODEL_DIR / "tokenizer.pkl"
    )

    # Test tokenization
    sample_text = df.iloc[0]["title"]

    encoded = tokenizer.encode(sample_text)

    print("\nTokenizer test successful!")
    print("Original text:", sample_text)
    print("Encoded tokens:", encoded.tolist())
    print("Token count:", len(encoded))
    print("Tokenizer saved successfully!")