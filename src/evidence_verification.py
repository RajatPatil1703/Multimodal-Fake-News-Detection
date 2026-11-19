from pathlib import Path

import sys



PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(Path(__file__).resolve().parent))



from evidence_retrieval import EvidenceRetriever

from nli_verification import NLIVerifier





class EvidenceVerificationEngine:



    def __init__(self, relevance_threshold=0.50):



        print("\nInitializing Evidence Verification Engine...")



        self.retriever = EvidenceRetriever()

        self.nli = NLIVerifier()



        # Preliminary filtering threshold.

        # This is a heuristic, not a truth-confidence threshold.

        self.relevance_threshold = relevance_threshold



        print("Relevance threshold:", self.relevance_threshold)

        print("Evidence Verification Engine initialized.")





    @staticmethod

    def split_into_passages(text, max_words=120, overlap=30):

        """

        Split article text into overlapping passages.

        """



        if not text or not text.strip():

            return []



        words = text.split()



        if not words:

            return []



        passages = []

        start = 0



        while start < len(words):



            end = start + max_words



            passage = " ".join(words[start:end])



            if len(passage.strip()) >= 30:

                passages.append(passage)



            if end >= len(words):

                break



            start = end - overlap



        return passages



    def rank_passages(self, claim, evidence_documents, top_k=5):

        """

        Rank article passages using the existing Sentence-BERT model.

        Preserve original article metadata.

        """



        passage_documents = []



        for document in evidence_documents:



            article_text = document.get("text", "")



            if not article_text.strip():

                continue



            passages = self.split_into_passages(article_text)



            for passage_index, passage in enumerate(passages):



                passage_documents.append({

                    **document,

                    "text": passage,

                    "passage_index": passage_index + 1,

                    "original_article_title": document.get("title", "")

                })



        if not passage_documents:

            return []



        # Generate embeddings using the existing model.

        texts = [

            claim

        ] + [

            document["text"]

            for document in passage_documents

        ]



        embeddings = self.retriever.generate_embeddings(texts)



        claim_embedding = embeddings[0]

        passage_embeddings = embeddings[1:]



        scores = passage_embeddings @ claim_embedding



        # Attach semantic relevance scores.

        for index, document in enumerate(passage_documents):



            document["passage_similarity"] = float(

                scores[index]

            )



        passage_documents.sort(

            key=lambda document: document["passage_similarity"],

            reverse=True

        )



        # Avoid allowing one article to dominate the evidence.

        selected = []

        article_counts = {}



        for document in passage_documents:



            article_key = document.get("url") or document.get("title")



            if article_counts.get(article_key, 0) >= 2:

                continue



            selected.append(document)



            article_counts[article_key] = (

                article_counts.get(article_key, 0) + 1

            )



            if len(selected) >= top_k:

                break



        return selected



    @staticmethod

    def classify_evidence_source(document):



        category = document.get("category", "").lower()



        source = document.get("source", "").lower()



        title = document.get("title", "").lower()



        fact_check_indicators = [

            "fact check",

            "fact-check",

            "factcheck",

            "debunk",

            "false claim",

            "misleading claim",

            "verified",

            "rumour",

            "rumor",

        ]



        is_fact_check_source = (

            category == "fact_check"

        )



        has_fact_check_title = any(

            indicator in title

            for indicator in fact_check_indicators

        )



        if is_fact_check_source and has_fact_check_title:



            return "DIRECT FACT-CHECK"



        if is_fact_check_source:



            return "FACT-CHECK SOURCE - RELEVANCE UNCONFIRMED"



        if category == "news":



            return "NEWS COVERAGE"



        return "UNCLASSIFIED SOURCE"



    # --------------------------------------------------------

    # ANALYSE A CLAIM

    # --------------------------------------------------------



    def analyse_claim(self, claim, evidence_documents, top_k=5):



        if not isinstance(claim, str) or not claim.strip():

            raise ValueError("Claim cannot be empty.")



        if not evidence_documents:

            return self.empty_report(

                claim,

                "No evidence documents were provided."

            )



        # Step 1: Retrieve and rank individual article passages.

        retrieved = self.rank_passages(

            claim,

            evidence_documents,

            top_k=top_k

        )



        # Step 2: Separate relevant and low-relevance passages.

        relevant_passages = []

        excluded_documents = []



        for passage in retrieved:



            similarity = passage["passage_similarity"]



            if similarity >= self.relevance_threshold:

                relevant_passages.append(passage)



            else:

                excluded_documents.append({

                    "title": passage.get("title", "Untitled"),

                    "source": passage.get("source", "Unknown"),

                    "url": passage.get("url", ""),

                    "passage_index": passage.get("passage_index"),

                    "similarity": similarity,

                    "reason": "Below preliminary passage relevance threshold."

                })



        # Step 3: Handle insufficient relevant evidence.

        if not relevant_passages:



            report = self.empty_report(

                claim,

                "No retrieved passage passed the preliminary "

                "semantic relevance threshold."

            )



            report["excluded_evidence"] = excluded_documents

            report["retrieved_count"] = len(retrieved)



            return report



        # Step 4: Classify evidence sources.

        for passage in relevant_passages:



            passage["similarity"] = passage["passage_similarity"]



            passage["evidence_type"] = (

                self.classify_evidence_source(passage)

            )



        # Step 5: Run the existing NLI model.

        nli_results = self.nli.verify_multiple(

            claim,

            relevant_passages

        )



        # Step 6: Preserve source classifications.

        for result in nli_results:



            if "evidence_type" not in result:



                result["evidence_type"] = (

                    self.classify_evidence_source(result)

                )



        # Step 7: Aggregate NLI predictions.

        article_results = self.aggregate_by_article(nli_results)
        assessment = self.aggregate_article_assessment(article_results)



        # Step 8: Separate evidence by category.

        fact_check_evidence = [

            document

            for document in nli_results

            if document.get("category") == "fact_check"

        ]



        news_evidence = [

            document

            for document in nli_results

            if document.get("category") == "news"

        ]



        other_evidence = [

            document

            for document in nli_results

            if document.get("category") not in ["fact_check", "news"]

        ]



        # Step 9: Return the compatible evidence report.

        return {



            "claim": claim,



            "status": assessment["status"],

            "reason": assessment["reason"],



            "supporting_count": assessment["supporting_count"],

            "contradicting_count": assessment["contradicting_count"],

            "neutral_count": assessment["neutral_count"],
            "conflicting_count": assessment["conflicting_count"],
            "article_count": len(article_results),
            "article_results": article_results,



            "retrieved_count": len(retrieved),

            "analysed_count": len(nli_results),



            "fact_check_count": len(fact_check_evidence),

            "news_count": len(news_evidence),



            "fact_check_evidence": fact_check_evidence,

            "news_evidence": news_evidence,

            "other_evidence": other_evidence,



            "excluded_evidence": excluded_documents,



            # Preserve compatibility with the existing application.

            "evidence": nli_results

        }



    # --------------------------------------------------------

    # EMPTY / INSUFFICIENT EVIDENCE REPORT

    # --------------------------------------------------------



    @staticmethod

    def empty_report(claim, reason):



        return {

            "claim": claim,

            "status": "INSUFFICIENT EVIDENCE",

            "reason": reason,

            "supporting_count": 0,

            "contradicting_count": 0,

            "neutral_count": 0,
            "conflicting_count": 0,
            "article_count": 0,
            "article_results": [],

            "retrieved_count": 0,

            "analysed_count": 0,
            "fact_check_count": 0,
            "news_count": 0,
            "fact_check_evidence": [],
            "news_evidence": [],
            "other_evidence": [],

            "excluded_evidence": [],

            "evidence": []

        }



    # --------------------------------------------------------

    # AGGREGATE NLI RESULTS

    # --------------------------------------------------------



    @staticmethod

    def aggregate_results(results):



        supporting = []

        contradicting = []

        neutral = []



        for result in results:



            prediction = result["prediction"]



            if prediction == "entailment":



                supporting.append(result)



            elif prediction == "contradiction":



                contradicting.append(result)



            else:



                neutral.append(result)



        support_count = len(supporting)

        contradiction_count = len(contradicting)

        neutral_count = len(neutral)



        if support_count > 0 and contradiction_count > 0:



            status = "CONFLICTING EVIDENCE"



            reason = (

                "Some relevant retrieved documents support the claim, "

                "while others contradict it."

            )



        elif support_count > 0:



            status = "SUPPORTED BY AVAILABLE EVIDENCE"



            reason = (

                "Retrieved evidence was classified as supporting "

                "the claim. This does not independently prove truth."

            )



        elif contradiction_count > 0:



            status = "CONTRADICTED BY AVAILABLE EVIDENCE"



            reason = (

                "Retrieved evidence was classified as contradicting "

                "the claim. Source quality and context require review."

            )



        else:



            status = "INSUFFICIENT EVIDENCE"



            reason = (

                "The retrieved evidence did not provide sufficient "

                "support for or against the claim."

            )



        return {

            "status": status,

            "reason": reason,

            "supporting_count": support_count,

            "contradicting_count": contradiction_count,

            "neutral_count": neutral_count

        }



    @staticmethod

    def aggregate_by_article(results):

        """

        Aggregate passage-level NLI predictions by original article.



        Multiple passages from one article count as one source.

        """



        articles = {}



        for result in results:



            article_key = (

                result.get("url")

                or result.get("original_article_title")

                or result.get("title")

            )



            if not article_key:

                continue



            if article_key not in articles:

                articles[article_key] = {

                    "title": result.get("title", "Untitled"),

                    "source": result.get("source", "Unknown"),

                    "url": result.get("url", ""),

                    "category": result.get("category", "Unknown"),

                    "date": result.get("date"),

                    "passages": [],

                    "support_score": 0.0,

                    "contradiction_score": 0.0,

                    "neutral_score": 0.0

                }



            articles[article_key]["passages"].append(result)



            probabilities = result.get("probabilities", {})



            articles[article_key]["support_score"] = max(

                articles[article_key]["support_score"],

                probabilities.get("entailment", 0.0)

            )



            articles[article_key]["contradiction_score"] = max(

                articles[article_key]["contradiction_score"],

                probabilities.get("contradiction", 0.0)

            )



            articles[article_key]["neutral_score"] = max(

                articles[article_key]["neutral_score"],

                probabilities.get("neutral", 0.0)

            )



        article_results = []



        for article in articles.values():



            support = article["support_score"]

            contradiction = article["contradiction_score"]



            # Heuristic thresholds, not calibrated truth probabilities.

            confidence_threshold = 0.50

            conflict_margin = 0.15



            if (

                support >= confidence_threshold

                and contradiction >= confidence_threshold

                and abs(support - contradiction) <= conflict_margin

            ):

                article["assessment"] = "CONFLICTING"



            elif (

                support >= confidence_threshold

                and support > contradiction

            ):

                article["assessment"] = "SUPPORTING"



            elif (

                contradiction >= confidence_threshold

                and contradiction > support

            ):

                article["assessment"] = "CONTRADICTING"



            else:
                article["assessment"] = "NEUTRAL"



            article["passage_count"] = len(article["passages"])



            article_results.append(article)



        return article_results





# ============================================================

# DISPLAY REPORT

# ============================================================




    @staticmethod
    def aggregate_article_assessment(article_results):
        """Create an overall assessment using unique article-level results."""

        supporting = sum(
            article.get("assessment") == "SUPPORTING"
            for article in article_results
        )
        contradicting = sum(
            article.get("assessment") == "CONTRADICTING"
            for article in article_results
        )
        neutral = sum(
            article.get("assessment") == "NEUTRAL"
            for article in article_results
        )
        conflicting = sum(
            article.get("assessment") == "CONFLICTING"
            for article in article_results
        )

        if supporting > 0 and contradicting > 0:
            status = "CONFLICTING EVIDENCE"
            reason = (
                "Some retrieved articles support the claim, while others "
                "contradict it. Source quality and context require review."
            )
        elif conflicting > 0:
            status = "CONFLICTING EVIDENCE"
            reason = (
                "At least one retrieved article contains mixed supporting "
                "and contradicting signals across its passages."
            )
        elif supporting > 0:
            status = "SUPPORTED BY AVAILABLE EVIDENCE"
            reason = (
                "Retrieved articles were classified as supporting the claim. "
                "This does not independently prove truth."
            )
        elif contradicting > 0:
            status = "CONTRADICTED BY AVAILABLE EVIDENCE"
            reason = (
                "Retrieved articles were classified as contradicting the claim. "
                "Source quality and context require review."
            )
        else:
            status = "INSUFFICIENT EVIDENCE"
            reason = (
                "The retrieved articles did not provide sufficient support "
                "for or against the claim."
            )

        return {
            "status": status,
            "reason": reason,
            "supporting_count": supporting,
            "contradicting_count": contradicting,
            "neutral_count": neutral,
            "conflicting_count": conflicting,
        }


def display_report(report):



    print("\n" + "=" * 65)

    print("             EVIDENCE VERIFICATION REPORT")

    print("=" * 65)



    print("\nCLAIM:")

    print(report["claim"])



    print("\nOVERALL ASSESSMENT:")

    print(report["status"])



    print("\nREASON:")

    print(report["reason"])



    print("\nEVIDENCE SUMMARY:")



    print("Documents retrieved:", report["retrieved_count"])

    print("Documents analysed:", report["analysed_count"])



    print("Supporting:", report["supporting_count"])

    print("Contradicting:", report["contradicting_count"])

    print("Neutral:", report["neutral_count"])



    # Display excluded evidence.

    print("\nEXCLUDED LOW-RELEVANCE DOCUMENTS:")



    if not report["excluded_evidence"]:



        print("None")



    else:



        for item in report["excluded_evidence"]:



            print("\nTitle:", item["title"])

            print("Source:", item["source"])

            print("Similarity:", round(item["similarity"], 4))

            print("Reason:", item["reason"])



    # Display analysed evidence.

    print("\nINDIVIDUAL EVIDENCE ANALYSIS:")



    if not report["evidence"]:



        print("No documents were analysed by NLI.")



    for index, item in enumerate(report["evidence"], start=1):



        print("\n" + "-" * 55)



        print("Document:", index)

        print("Title:", item["title"])

        print("Source:", item["source"])



        print(

            "Semantic similarity:",

            round(item["similarity"], 4)

            if item["similarity"] is not None

            else "Unavailable"

        )



        print("NLI prediction:", item["prediction"].upper())

        print("NLI confidence:", round(item["confidence"], 4))



        print("Probabilities:")



        for label, probability in item["probabilities"].items():



            print(

                f"  {label.capitalize():15s}: {probability:.4f}"

            )



    print("\n" + "=" * 65)





# ============================================================

# SOFTWARE INTEGRATION TEST

# ============================================================



if __name__ == "__main__":



    print("\n" + "=" * 65)

    print("       IMPROVED EVIDENCE VERIFICATION TEST")

    print("=" * 65)



    engine = EvidenceVerificationEngine(

        relevance_threshold=0.50

    )



    # Synthetic examples for software testing only.

    # These are not real news or verified evidence.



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



    report = engine.analyse_claim(

        claim=claim,

        evidence_documents=sample_documents,

        top_k=3

    )



    display_report(report)



    print("\nImproved integration test completed.")
