from pathlib import Path

import torch
import torch.nn.functional as F

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


# ============================================================
# PATH CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "english_verification"
    / "nli-deberta-v3-small"
)


# ============================================================
# DEVICE CONFIGURATION
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# Verified model label mapping
LABELS = {
    0: "contradiction",
    1: "entailment",
    2: "neutral"
}


# ============================================================
# NLI VERIFICATION CLASS
# ============================================================

class NLIVerifier:

    def __init__(self):

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"NLI model not found: {MODEL_PATH}"
            )

        print("Loading NLI tokenizer...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(MODEL_PATH),
            local_files_only=True
        )

        print("Loading NLI model...")

        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(MODEL_PATH),
            local_files_only=True
        )

        self.model.to(DEVICE)
        self.model.eval()

        self.max_length = min(
            512,
            self.tokenizer.model_max_length
        )

        print("NLI model loaded successfully.")
        print("Device:", DEVICE)
        print("Label mapping:", LABELS)

    # --------------------------------------------------------
    # VERIFY ONE CLAIM AGAINST ONE EVIDENCE DOCUMENT
    # --------------------------------------------------------

    def verify(self, claim, evidence):

        if not isinstance(claim, str) or not claim.strip():
            raise ValueError("Claim cannot be empty.")

        if not isinstance(evidence, str) or not evidence.strip():
            raise ValueError("Evidence cannot be empty.")

        # Evidence is the premise.
        # Claim is the hypothesis.

        inputs = self.tokenizer(
            evidence,
            claim,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
            padding=True
        )

        inputs = {
            key: value.to(DEVICE)
            for key, value in inputs.items()
        }

        # Use mixed precision on CUDA to reduce inference memory.
        with torch.inference_mode():

            with torch.amp.autocast(
                device_type=DEVICE.type,
                dtype=torch.float16,
                enabled=(DEVICE.type == "cuda")
            ):

                outputs = self.model(**inputs)

                probabilities = F.softmax(
                    outputs.logits.float(),
                    dim=-1
                )

        probabilities = probabilities[0].cpu().tolist()

        predicted_id = int(
            torch.argmax(
                torch.tensor(probabilities)
            ).item()
        )

        result = {
            "prediction": LABELS[predicted_id],
            "confidence": float(probabilities[predicted_id]),
            "probabilities": {
                LABELS[index]: float(probabilities[index])
                for index in range(3)
            }
        }

        return result

    # --------------------------------------------------------
    # VERIFY CLAIM AGAINST MULTIPLE EVIDENCE DOCUMENTS
    # --------------------------------------------------------

    def verify_multiple(self, claim, evidence_documents):

        if not evidence_documents:
            raise ValueError("No evidence documents provided.")

        results = []

        for document in evidence_documents:

            evidence_text = document.get("text", "")

            if not evidence_text.strip():
                continue

            result = self.verify(
                claim,
                evidence_text
            )

            # Preserve all original article metadata.
            metadata = {
                key: value
                for key, value in document.items()
                if key not in result
            }

            result.update(metadata)

            # Keep the NLI prediction and confidence intact.
            result["title"] = document.get("title", "Untitled")
            result["source"] = document.get("source", "Unknown")
            result["url"] = document.get("url", "")
            result["similarity"] = document.get("similarity")
            result["date"] = document.get("date")
            result["category"] = document.get("category", "Unknown")

            results.append(result)

        return results


# ============================================================
# DISPLAY RESULTS
# ============================================================

def display_result(result):

    print("\nPrediction:", result["prediction"].upper())

    print(
        "Confidence:",
        f"{result['confidence']:.4f}"
    )

    print("\nClass probabilities:")

    for label, probability in result["probabilities"].items():

        print(
            f"{label.capitalize():15s}: {probability:.4f}"
        )


# ============================================================
# MODULE TESTING
# ============================================================

if __name__ == "__main__":

    print("\n" + "=" * 60)
    print("          NLI EVIDENCE VERIFICATION TEST")
    print("=" * 60)

    verifier = NLIVerifier()

    test_cases = [

        {
            "name": "ENTAILMENT TEST",

            "evidence": (
                "The city council approved the construction "
                "of a new public hospital on Monday."
            ),

            "claim": (
                "The city council approved a new public hospital."
            )
        },

        {
            "name": "CONTRADICTION TEST",

            "evidence": (
                "The city council rejected the proposal "
                "to construct a new public hospital."
            ),

            "claim": (
                "The city council approved the construction "
                "of a new public hospital."
            )
        },

        {
            "name": "NEUTRAL TEST",

            "evidence": (
                "The city council discussed the annual "
                "education budget during its meeting."
            ),

            "claim": (
                "The city council approved the construction "
                "of a new public hospital."
            )
        }
    ]

    for test in test_cases:

        print("\n" + "-" * 60)
        print(test["name"])
        print("-" * 60)

        print("\nEvidence:")
        print(test["evidence"])

        print("\nClaim:")
        print(test["claim"])

        result = verifier.verify(
            claim=test["claim"],
            evidence=test["evidence"]
        )

        display_result(result)

    print("\n" + "=" * 60)
    print("             NLI TEST COMPLETED")
    print("=" * 60)