from pathlib import Path
import sys
import gc

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(SRC_DIR))

from english_classifier import EnglishNewsClassifier
from evidence_verification import EvidenceVerificationEngine


class EnglishVerificationEngine:

    def __init__(self, relevance_threshold=0.50):

        print("\n" + "=" * 60)
        print("       ENGLISH NEWS VERIFICATION ENGINE")
        print("=" * 60)

        print("\nInitializing DeBERTa classifier...")

        self.classifier = EnglishNewsClassifier()

        print("\nInitializing evidence verification components...")

        self.evidence_engine = EvidenceVerificationEngine(
            relevance_threshold=relevance_threshold
        )

        print("\nAll components initialized successfully.")

    # --------------------------------------------------------
    # COMPLETE ENGLISH NEWS ANALYSIS
    # --------------------------------------------------------

    def analyse(self, text, evidence_documents=None, top_k=5):

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Please provide valid English text.")

        print("\nAnalysing submitted text...")

        # STEP 1: DeBERTa classification

        classification = self.classifier.predict(text)

        # STEP 2: Evidence verification

        if evidence_documents is None:
            evidence_documents = []

        verification = self.evidence_engine.analyse_claim(
            claim=text,
            evidence_documents=evidence_documents,
            top_k=top_k
        )

        # STEP 3: Combine results without treating
        # the classifier score as factual truth.

        result = {

            "input_text": text,

            "classification": {
                "prediction": classification["prediction"],
                "class_id": classification["class_id"],
                "fake_probability": classification["fake_probability"],
                "real_probability": classification["real_probability"],
                "model": classification["model"],
                "checkpoint_epoch": classification["checkpoint_epoch"]
            },

            "evidence_verification": verification,

            "overall_assessment": verification["status"],

            "interpretation": self._interpret_results(
                classification,
                verification
            )
        }

        return result

    # --------------------------------------------------------
    # INTERPRET COMBINED RESULTS
    # --------------------------------------------------------

    @staticmethod
    def _interpret_results(classification, verification):

        model_prediction = classification["prediction"]

        evidence_status = verification["status"]

        if evidence_status == "INSUFFICIENT EVIDENCE":

            return (
                f"The DeBERTa classifier predicts {model_prediction}, "
                "but sufficient supporting or contradicting evidence "
                "was not available. The factual status remains unverified."
            )

        if evidence_status == "CONFLICTING EVIDENCE":

            return (
                f"The DeBERTa classifier predicts {model_prediction}, "
                "but the retrieved evidence contains conflicting findings. "
                "Manual source and context review is required."
            )

        if evidence_status == "SUPPORTED BY AVAILABLE EVIDENCE":

            return (
                f"The DeBERTa classifier predicts {model_prediction}. "
                "Retrieved evidence was classified as supporting the claim. "
                "This does not independently establish factual truth."
            )

        if evidence_status == "CONTRADICTED BY AVAILABLE EVIDENCE":

            return (
                f"The DeBERTa classifier predicts {model_prediction}. "
                "Retrieved evidence was classified as contradicting the claim. "
                "Source quality and context should be reviewed."
            )

        return "The analysis could not produce a reliable assessment."


# ------------------------------------------------------------
# DISPLAY COMPLETE RESULTS
# ------------------------------------------------------------

def display_results(result):

    print("\n" + "=" * 65)
    print("             ENGLISH NEWS ANALYSIS REPORT")
    print("=" * 65)

    print("\nSUBMITTED TEXT:")
    print(result["input_text"])

    classification = result["classification"]

    print("\n" + "-" * 65)
    print("DEBERTA CLASSIFICATION")
    print("-" * 65)

    print("Prediction:", classification["prediction"])

    print(
        "Fake probability:",
        f"{classification['fake_probability']:.4f}"
    )

    print(
        "Real probability:",
        f"{classification['real_probability']:.4f}"
    )

    verification = result["evidence_verification"]

    print("\n" + "-" * 65)
    print("EVIDENCE VERIFICATION")
    print("-" * 65)

    print("Status:", verification["status"])
    print("Reason:", verification["reason"])

    print("Retrieved documents:", verification["retrieved_count"])
    print("Analysed documents:", verification["analysed_count"])

    print("Supporting:", verification["supporting_count"])
    print("Contradicting:", verification["contradicting_count"])
    print("Neutral:", verification["neutral_count"])

    print("\n" + "-" * 65)
    print("FINAL INTERPRETATION")
    print("-" * 65)

    print(result["interpretation"])

    print("\n" + "=" * 65)


# ------------------------------------------------------------
# ENTRY POINT
# ------------------------------------------------------------

if __name__ == "__main__":

    print("Unified engine module loaded.")
    print("Use EnglishVerificationEngine from the application.")