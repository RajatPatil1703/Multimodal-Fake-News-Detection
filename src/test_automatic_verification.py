from src.news_collector import EnglishNewsCollector
from src.english_verification_engine import EnglishVerificationEngine


def main():

    claim = "The government announced a new climate change policy"

    print("\n" + "=" * 65)
    print("AUTOMATIC NEWS COLLECTION + SEMANTIC EVIDENCE VERIFICATION")
    print("=" * 65)

    # --------------------------------------------------
    # STEP 1: AUTOMATIC ARTICLE COLLECTION
    # --------------------------------------------------

    print("\n[1] Collecting news and fact-check articles...")

    collector = EnglishNewsCollector(
        extract_article_text=True,
        max_article_extractions=8
    )

    collection = collector.collect(
        claim=claim,
        news_limit=3,
        fact_check_limit=1
    )

    print("\nCollection completed.")
    print("News articles:", len(collection["news"]))
    print("Fact-check articles:", len(collection["fact_checks"]))
    print("Total documents:", collection["total_documents"])
    print("Extracted texts:", collection["article_texts_extracted"])

    # --------------------------------------------------
    # STEP 2: SELECT ARTICLES WITH EXTRACTED TEXT
    # --------------------------------------------------

    extracted_documents = [
        document
        for document in collection["all_documents"]
        if document.get("content_status") == "extracted"
        and len(document.get("text", "").strip()) >= 150
    ]

    print("\n[2] Preparing extracted articles...")
    print("Documents available for semantic analysis:",
          len(extracted_documents))

    if not extracted_documents:
        print("\nNo article text was available for verification.")
        return

    # --------------------------------------------------
    # STEP 3: SEMANTIC RELEVANCE + NLI VERIFICATION
    # --------------------------------------------------

    print("\n[3] Loading the English verification engine...")

    engine = EnglishVerificationEngine(
        relevance_threshold=0.50
    )

    print("\n[4] Running semantic relevance and evidence analysis...")

    result = engine.analyse(
        text=claim,
        evidence_documents=extracted_documents,
        top_k=5
    )
        # --------------------------------------------------
    # DEBUG: INSPECT ALL ARTICLE RELEVANCE SCORES
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("ALL ARTICLE RELEVANCE SCORES")
    print("=" * 65)

    retriever = engine.evidence_engine.retriever

    # Reset the existing index before inspecting all documents.
    retriever.documents = []
    retriever.embeddings = None

    retriever.add_documents(extracted_documents)

    ranked_documents = retriever.search(
        claim,
        top_k=len(extracted_documents)
    )

    for index, document in enumerate(ranked_documents, start=1):

        print(f"\nRank: {index}")
        print("Title:", document.get("title"))
        print("Source:", document.get("source"))
        print("Category:", document.get("category", "Not preserved"))
        print("Similarity:", round(document.get("similarity", 0), 4))

    evidence_result = result["evidence_verification"]

    # --------------------------------------------------
    # STEP 4: DISPLAY RESULTS
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("VERIFICATION RESULTS")
    print("=" * 65)

    print("\nClaim:", claim)

    print("\nOverall assessment:")
    print(result["overall_assessment"])

    print("\nEvidence status:")
    print(evidence_result["status"])

    print("\nEvidence statistics:")
    print("Retrieved:", evidence_result["retrieved_count"])
    print("Analysed:", evidence_result["analysed_count"])
    print("Supporting:", evidence_result["supporting_count"])
    print("Contradicting:", evidence_result["contradicting_count"])
    print("Neutral:", evidence_result["neutral_count"])

    # --------------------------------------------------
    # STEP 5: DISPLAY SEMANTICALLY SELECTED EVIDENCE
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("SEMANTICALLY SELECTED EVIDENCE")
    print("=" * 65)

    for index, document in enumerate(
        evidence_result.get("evidence", []), start=1
    ):

        print(f"\nDocument {index}")
        print("-" * 45)

        print("Title:", document.get("title", "Unknown"))
        print("Source:", document.get("source", "Unknown"))
        print("Category:", document.get("category", "Unknown"))
        print("Similarity:", document.get("similarity", "N/A"))
        print("NLI result:", document.get("prediction", "N/A"))
        print("NLI confidence:", document.get("confidence", "N/A"))
        print("Publication date:", document.get("date", "Unknown"))
        print("URL:", document.get("url", "Unavailable"))

    # --------------------------------------------------
    # STEP 6: DISPLAY EXCLUDED EVIDENCE
    # --------------------------------------------------

    excluded = evidence_result.get("excluded_evidence", [])

    print("\n" + "=" * 65)
    print("EXCLUDED LOW-RELEVANCE ARTICLES")
    print("=" * 65)

    if excluded:
        for document in excluded:
            print(
                "\n",
                document.get("title", "Unknown"),
                "| Similarity:",
                document.get("similarity", "N/A")
            )
    else:
        print("No articles were excluded.")

    print("\n" + "=" * 65)
    print("TEST COMPLETED")
    print("=" * 65)

    print(
        "\nNote: Search results and model predictions are evidence "
        "leads, not definitive proof of whether a claim is true or false."
    )


if __name__ == "__main__":
    main()