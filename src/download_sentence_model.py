from pathlib import Path
from sentence_transformers import SentenceTransformer

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

SAVE_PATH = (
    PROJECT_ROOT
    / "models"
    / "english_verification"
    / "sentence-bert"
)

def main():

    print("=" * 50)
    print("   SENTENCE-BERT MODEL DOWNLOAD")
    print("=" * 50)

    SAVE_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nDownloading Sentence-BERT...")
    print("Model:", MODEL_NAME)

    model = SentenceTransformer(
        MODEL_NAME
    )

    print("\nSaving model locally...")

    model.save(
        str(SAVE_PATH)
    )

    print("\nModel downloaded successfully!")
    print("Saved at:", SAVE_PATH)

    # Verify sentence embeddings
    sentences = [
        "The government announced a new education policy.",
        "A new education policy was introduced by the government."
    ]

    embeddings = model.encode(
        sentences,
        convert_to_tensor=True
    )

    similarity = model.similarity(
        embeddings,
        embeddings
    )

    print("\nEmbedding shape:", embeddings.shape)

    print(
        "Semantic similarity:",
        round(similarity[0][1].item(), 4)
    )

    print("\nSentence-BERT verification successful!")

if __name__ == "__main__":
    main()