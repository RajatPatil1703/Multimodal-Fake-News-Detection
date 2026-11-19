from pathlib import Path
import json

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


# ============================================================
# PATH CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "english_verification"
    / "sentence-bert"
)

INDEX_DIR = (
    PROJECT_ROOT
    / "data"
    / "evidence_index"
)

DOCUMENTS_PATH = INDEX_DIR / "evidence.json"
EMBEDDINGS_PATH = INDEX_DIR / "embeddings.npy"


# ============================================================
# DEVICE
# ============================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# SEMANTIC EVIDENCE RETRIEVER
# ============================================================

class EvidenceRetriever:

    def __init__(self):

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Sentence-BERT model not found: {MODEL_PATH}"
            )

        print("Loading Sentence-BERT...")
        print("Device:", DEVICE)

        self.model = SentenceTransformer(
            str(MODEL_PATH),
            device=DEVICE
        )

        self.documents = []
        self.embeddings = None

        print("Sentence-BERT loaded successfully.")

    # --------------------------------------------------------
    # GENERATE EMBEDDINGS
    # --------------------------------------------------------

    def generate_embeddings(self, texts):

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        return embeddings.astype(np.float32)

    # --------------------------------------------------------
    # ADD EVIDENCE DOCUMENTS
    # --------------------------------------------------------

    def add_documents(self, documents):

        if not documents:
            raise ValueError("No evidence documents provided.")

        required_fields = ["title", "text", "source"]

        for document in documents:

            for field in required_fields:

                if not document.get(field):
                    raise ValueError(
                        f"Evidence document is missing: {field}"
                    )

        self.documents.extend(documents)

        texts = [
            document["title"] + ". " + document["text"]
            for document in self.documents
        ]

        self.embeddings = self.generate_embeddings(texts)

        print(
            f"Evidence documents indexed: {len(self.documents)}"
        )

    # --------------------------------------------------------
    # SAVE EVIDENCE INDEX
    # --------------------------------------------------------

    def save_index(self):

        if self.embeddings is None:
            raise ValueError("No evidence has been indexed.")

        INDEX_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(
            DOCUMENTS_PATH,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                self.documents,
                file,
                indent=4,
                ensure_ascii=False
            )

        np.save(
            EMBEDDINGS_PATH,
            self.embeddings
        )

        print("Evidence index saved successfully.")
        print("Documents:", DOCUMENTS_PATH)
        print("Embeddings:", EMBEDDINGS_PATH)

    # --------------------------------------------------------
    # LOAD EXISTING EVIDENCE INDEX
    # --------------------------------------------------------

    def load_index(self):

        if not DOCUMENTS_PATH.exists():
            raise FileNotFoundError(
                "Evidence document index does not exist."
            )

        if not EMBEDDINGS_PATH.exists():
            raise FileNotFoundError(
                "Evidence embedding index does not exist."
            )

        with open(
            DOCUMENTS_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            self.documents = json.load(file)

        self.embeddings = np.load(
            EMBEDDINGS_PATH
        )

        if len(self.documents) != len(self.embeddings):
            raise ValueError(
                "Document and embedding counts do not match."
            )

        print(
            f"Loaded {len(self.documents)} evidence documents."
        )

    # --------------------------------------------------------
    # SEARCH RELEVANT EVIDENCE
    # --------------------------------------------------------

    def search(self, claim, top_k=5):

        if not claim or not claim.strip():
            raise ValueError("Claim cannot be empty.")

        if self.embeddings is None or not self.documents:
            raise ValueError(
                "No evidence index loaded. Add or load documents first."
            )

        query_embedding = self.generate_embeddings(
            [claim]
        )[0]

        # Embeddings are normalized, so dot product gives
        # cosine similarity.
        scores = np.dot(
            self.embeddings,
            query_embedding
        )

        ranked_indices = np.argsort(scores)[::-1]

        results = []

        for index in ranked_indices[:top_k]:

            document = self.documents[index]

            results.append({
                **document,
                "similarity": float(scores[index])
            })

        return results


# ============================================================
# BASIC MODULE VERIFICATION
# ============================================================

if __name__ == "__main__":

    print("\n" + "=" * 55)
    print("       SEMANTIC EVIDENCE RETRIEVAL TEST")
    print("=" * 55)

    retriever = EvidenceRetriever()

    # These are synthetic examples for software testing only.
    # They are NOT real news or verified evidence.

    sample_documents = [

        {
            "title": "Education Policy Announcement",
            "text": (
                "The government announced a new national "
                "education policy focusing on digital learning."
            ),
            "source": "Synthetic Test Document",
            "url": "",
            "date": ""
        },

        {
            "title": "Space Research Update",
            "text": (
                "Scientists launched a new satellite "
                "for climate observation."
            ),
            "source": "Synthetic Test Document",
            "url": "",
            "date": ""
        },

        {
            "title": "Economic Policy Update",
            "text": (
                "The central bank announced changes "
                "to monetary policy and interest rates."
            ),
            "source": "Synthetic Test Document",
            "url": "",
            "date": ""
        }
    ]

    retriever.add_documents(sample_documents)

    claim = (
        "A new education policy was introduced "
        "by the government."
    )

    print("\nInput claim:")
    print(claim)

    results = retriever.search(
        claim,
        top_k=3
    )

    print("\nRetrieved evidence:")

    for rank, result in enumerate(results, start=1):

        print(f"\nRank: {rank}")
        print("Title:", result["title"])
        print("Source:", result["source"])
        print("Similarity:", round(result["similarity"], 4))
        print("Text:", result["text"])

    print("\n" + "=" * 55)
    print("       RETRIEVAL TEST COMPLETED")
    print("=" * 55)