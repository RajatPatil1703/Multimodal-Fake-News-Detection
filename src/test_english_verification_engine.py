from english_verification_engine import (
    EnglishVerificationEngine,
    display_results
)


def main():

    engine = EnglishVerificationEngine(
        relevance_threshold=0.50
    )

    # Synthetic evidence for software integration testing only.
    # These documents are NOT real news or verified evidence.

    sample_documents = [

        {
            "title": "Hospital Construction Approval",
            "text": (
                "The city council approved the construction "
                "of a new public hospital on Monday."
            ),
            "source": "Synthetic Test Document",
            "url": "",
            "date": ""
        },

        {
            "title": "Hospital Proposal Rejected",
            "text": (
                "The city council rejected the proposal "
                "to construct a new public hospital."
            ),
            "source": "Synthetic Test Document",
            "url": "",
            "date": ""
        },

        {
            "title": "Education Budget Meeting",
            "text": (
                "The city council discussed the annual "
                "education budget during its meeting."
            ),
            "source": "Synthetic Test Document",
            "url": "",
            "date": ""
        }
    ]

    claim = (
        "The city council approved the construction "
        "of a new public hospital."
    )

    result = engine.analyse(
        text=claim,
        evidence_documents=sample_documents,
        top_k=3
    )

    display_results(result)


if __name__ == "__main__":
    main()