import re
import time
import requests
import xml.etree.ElementTree as ET

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import urlparse, urlunparse, parse_qsl, urlencode
from typing import Optional

try:
    from googlenewsdecoder import gnewsdecoder
except ImportError:
    gnewsdecoder = None

try:
    import trafilatura
except ImportError:
    trafilatura = None


# ============================================================
# CONFIGURATION
# ============================================================

GOOGLE_NEWS_RSS = "https://news.google.com/rss/search"

REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 Chrome/120.0 Safari/537.36"
    )
}

REQUEST_TIMEOUT = 30
ARTICLE_TIMEOUT = 20
DECODER_INTERVAL = 1
MAX_RESULTS_PER_QUERY = 20

# Limit the number of article pages downloaded per collection.
# This avoids making too many requests and keeps the app responsive.
MAX_ARTICLE_EXTRACTIONS = 12


# ============================================================
# SOURCE CONFIGURATION
# ============================================================

FACT_CHECK_SOURCES = {
    "BOOM Live": "boomlive.in",
    "Alt News": "altnews.in",
    "Factly": "factly.in",
    "Snopes": "snopes.com",
    "FactCheck.org": "factcheck.org",
}

ADDITIONAL_NEWS_SOURCES = {
    "Reuters": "reuters.com",
    "AP News": "apnews.com",
}

BLOCKED_URL_TERMS = {
    "/contact",
    "/about",
    "/author/",
    "/category/",
    "/tag/",
    "/search",
    "/privacy",
    "/terms",
}


# ============================================================
# NEWS COLLECTOR
# ============================================================

class EnglishNewsCollector:

    def __init__(
        self,
        extract_article_text: bool = True,
        max_article_extractions: int = MAX_ARTICLE_EXTRACTIONS,
    ):
        self.session = requests.Session()
        self.session.headers.update(REQUEST_HEADERS)
        self.timeout = REQUEST_TIMEOUT
        self.article_timeout = ARTICLE_TIMEOUT
        self.extract_article_text = extract_article_text
        self.max_article_extractions = max(0, int(max_article_extractions))
        self._extractions_used = 0

    # --------------------------------------------------------
    # DATE PARSING
    # --------------------------------------------------------

    @staticmethod
    def parse_date(date_string: Optional[str]):
        if not date_string:
            return None

        try:
            date_value = parsedate_to_datetime(date_string)

            if date_value.tzinfo is None:
                date_value = date_value.replace(tzinfo=timezone.utc)

            return date_value.isoformat()

        except (TypeError, ValueError, OverflowError):
            return None

    # --------------------------------------------------------
    # URL CLEANING AND VALIDATION
    # --------------------------------------------------------

    @staticmethod
    def clean_url(url: str):
        if not url:
            return ""

        parsed = urlparse(url)

        tracking_parameters = {
            "utm_source",
            "utm_medium",
            "utm_campaign",
            "utm_term",
            "utm_content",
            "oc",
        }

        query = [
            (key, value)
            for key, value in parse_qsl(parsed.query)
            if key.lower() not in tracking_parameters
        ]

        cleaned = parsed._replace(
            query=urlencode(query),
            fragment="",
        )

        return urlunparse(cleaned)

    @staticmethod
    def is_allowed_domain(url: str, allowed_domain: str):
        try:
            hostname = urlparse(url).hostname

            if not hostname:
                return False

            hostname = hostname.lower()
            allowed_domain = allowed_domain.lower().strip()

            return (
                hostname == allowed_domain
                or hostname.endswith("." + allowed_domain)
            )

        except Exception:
            return False

    @staticmethod
    def is_valid_article(title: str, url: str):
        if not title or not url:
            return False

        if len(title.strip()) < 15:
            return False

        lowered_url = url.lower()

        if any(term in lowered_url for term in BLOCKED_URL_TERMS):
            return False

        return True

    # --------------------------------------------------------
    # GOOGLE NEWS RSS REQUEST
    # --------------------------------------------------------

    def fetch_rss(self, query: str):
        parameters = {
            "q": query,
            "hl": "en-US",
            "gl": "US",
            "ceid": "US:en",
        }

        try:
            response = self.session.get(
                GOOGLE_NEWS_RSS,
                params=parameters,
                timeout=self.timeout,
            )
            response.raise_for_status()

            root = ET.fromstring(response.content)
            return root.findall("./channel/item")

        except requests.RequestException as error:
            print(f"RSS request failed for query '{query}': {error}")

        except ET.ParseError as error:
            print(f"RSS parsing failed for query '{query}': {error}")

        return []

    # --------------------------------------------------------
    # GOOGLE NEWS URL DECODING
    # --------------------------------------------------------

    def decode_google_news_url(self, google_url: str):
        """
        Resolve a Google News RSS article URL to the publisher URL.

        Returns (decoded_url, status). If decoding fails, the original
        Google News URL is retained separately by the caller.
        """
        if not google_url:
            return "", "missing_google_news_url"

        if "news.google.com" not in (urlparse(google_url).hostname or ""):
            return self.clean_url(google_url), "already_publisher_url"

        if gnewsdecoder is None:
            return "", "decoder_not_installed"

        try:
            result = gnewsdecoder(
                google_url,
                interval=DECODER_INTERVAL,
            )

            if isinstance(result, dict):
                decoded_url = result.get("decoded_url", "")
                success = result.get("success", False)

                if success and decoded_url:
                    decoded_url = self.clean_url(decoded_url)

                    if urlparse(decoded_url).scheme in {"http", "https"}:
                        return decoded_url, "decoded"

            return "", "decoder_returned_no_url"

        except Exception as error:
            return "", f"decoder_error: {type(error).__name__}"

    # --------------------------------------------------------
    # ARTICLE TEXT EXTRACTION
    # --------------------------------------------------------

    def extract_article(self, article_url: str):
        """
        Download and extract readable article text.

        This does not bypass paywalls or access restrictions. A failed
        extraction is recorded instead of being replaced with invented text.
        """
        if not article_url:
            return "", "no_publisher_url"

        if trafilatura is None:
            return "", "trafilatura_not_installed"

        try:
            downloaded = trafilatura.fetch_url(article_url)

            if not downloaded:
                return "", "download_failed"

            text = trafilatura.extract(
                downloaded,
                include_comments=False,
                include_tables=False,
                favor_precision=True,
            )

            if not text or len(text.strip()) < 150:
                return "", "insufficient_extractable_text"

            return text.strip(), "extracted"

        except Exception as error:
            return "", f"extraction_error: {type(error).__name__}"

    def enrich_document(self, document):
        """
        Resolve the original publisher URL and validate its domain.
        Article extraction is performed later.
        """

        decoded_url, decode_status = self.decode_google_news_url(
            document.get("google_news_url", "")
        )

        document["url"] = self.clean_url(decoded_url)
        document["url_resolution_status"] = decode_status

        if not decoded_url:
            document["content_status"] = "publisher_url_unresolved"
            document["publisher_domain_match"] = False
            return document

        expected_domain = document.get("publisher_domain", "")

        if expected_domain:

            matches = self.is_allowed_domain(
                decoded_url,
                expected_domain
            )

            document["publisher_domain_match"] = matches

            if not matches:
                document["content_status"] = "publisher_domain_mismatch"
                return document

        else:
            document["publisher_domain_match"] = None

        document["content_status"] = "pending_extraction"

        return document


    def extract_selected_documents(self, documents):
        """
        Extract the highest-relevance articles first.

        Uses combined keyword and Sentence-BERT relevance scores.
        All documents are retained, including those not extracted.
        """

        if not self.extract_article_text:
            for document in documents:
                document["content_status"] = "not_requested"
            return documents

        pending_documents = [
            document
            for document in documents
            if document.get("content_status") == "pending_extraction"
            and document.get("url")
        ]

        # Prioritize globally by combined relevance.
        pending_documents.sort(
            key=lambda document: document.get(
                "combined_relevance", 0.0
            ),
            reverse=True
        )

        selected = pending_documents[
            :self.max_article_extractions
        ]

        for document in selected:

            self._extractions_used += 1

            article_text, status = self.extract_article(
                document["url"]
            )

            document["text"] = article_text
            document["content_status"] = status

        # Record articles not selected for extraction.
        selected_ids = {id(document) for document in selected}

        for document in documents:

            if (
                document.get("content_status") == "pending_extraction"
                and id(document) not in selected_ids
            ):
                document["content_status"] = "extraction_limit_reached"

        return documents

    # --------------------------------------------------------
    # PARSE RSS ITEM
    # --------------------------------------------------------

    def parse_item(
        self,
        item,
        category: str,
        search_query: str,
    ):
        title = item.findtext("title", default="").strip()
        google_news_url = item.findtext("link", default="").strip()

        source_element = item.find("source")

        publisher = (
            source_element.text.strip()
            if source_element is not None and source_element.text
            else "Unknown"
        )

        publisher_url = (
            source_element.get("url", "")
            if source_element is not None
            else ""
        )

        published_date = self.parse_date(item.findtext("pubDate"))

        google_news_url = self.clean_url(google_news_url)

        if not self.is_valid_article(title, google_news_url):
            return None

        publisher_domain = urlparse(publisher_url).hostname or ""
        publisher_domain = publisher_domain.lower()

        document = {
            "title": title,
            "text": "",
            "source": publisher,
            "source_url": publisher_url,
            "publisher_domain": publisher_domain,
            "url": "",
            "google_news_url": google_news_url,
            "date": published_date,
            "date_source": "Google News RSS pubDate",
            "category": category,
            "search_query": search_query,
            "language": "English",
            "retrieval_method": "Google News RSS",
            "url_resolution_status": "pending",
            "content_status": "pending",
            "publisher_domain_match": None,
        }

        return self.enrich_document(document)

    # --------------------------------------------------------
    # DUPLICATE REMOVAL
    # --------------------------------------------------------

    @staticmethod
    def remove_duplicates(documents):
        unique_documents = {}
        unique_titles = set()

        for document in documents:
            url = (
                document.get("url")
                or document.get("google_news_url")
                or ""
            ).lower().rstrip("/")

            title = re.sub(
                r"\s+",
                " ",
                document.get("title", "").lower().strip(),
            )

            # Prefer the resolved publisher URL. Fall back to the RSS URL,
            # then title, when URL resolution was unsuccessful.
            key = url if url else title

            if not key or key in unique_documents or title in unique_titles:
                continue

            unique_documents[key] = document
            unique_titles.add(title)

        return list(unique_documents.values())

    # --------------------------------------------------------
    # CLAIM KEYWORD EXTRACTION
    # --------------------------------------------------------

    @staticmethod
    def extract_keywords(claim):

        stopwords = {
            "the", "is", "are", "was", "were", "a", "an",
            "and", "or", "but", "of", "to", "in", "on",
            "at", "for", "from", "by", "with", "about",
            "has", "have", "had", "be", "been", "being",
            "this", "that", "these", "those", "it", "its",
            "as", "after", "before", "into", "their", "they",
            "he", "she", "we", "you", "who", "what", "when",
            "where", "why", "how", "announced", "announces",
            "according", "reportedly", "claims", "claimed",
            "says", "said", "new","government", "recent", 
            "latest", "currently","today", "yesterday", 
            "currently", "newly","announced", "announcement"
        }

        words = re.findall(r"[a-zA-Z0-9']+", claim.lower())

        keywords = []

        for word in words:

            if word in stopwords:
                continue

            if len(word) <= 2:
                continue

            if word not in keywords:
                keywords.append(word)

        # Preserve more claim-specific terms.
        return " ".join(keywords[:10])

    # --------------------------------------------------------
    # CLAIM-SPECIFIC SEARCH QUERY GENERATION
    # --------------------------------------------------------

    @staticmethod
    def generate_search_queries(claim):

        claim = claim.strip()
        keywords = EnglishNewsCollector.extract_keywords(claim)

        queries = []

        # Exact claim search
        if len(claim) >= 15:
            queries.append(f'"{claim}" when:30d')

        # Focused keyword search
        if keywords:
            queries.append(f'{keywords} when:30d')

        # Search for reporting about the claim
        if keywords:
            queries.append(
                f'{keywords} news report when:30d'
            )

        return list(dict.fromkeys(queries))

    @staticmethod
    def generate_fact_check_queries(claim):

        claim = claim.strip()
        keywords = EnglishNewsCollector.extract_keywords(claim)

        queries = []

        # Exact claim investigation
        if len(claim) >= 15:
            queries.append(
                f'"{claim}" fact check when:30d'
            )

        # Keyword-based fact-check search
        if keywords:
            queries.append(
                f'{keywords} fact check when:30d'
            )

        # Search for disputed or misleading claims
        if keywords:
            queries.append(
                f'{keywords} false misleading claim when:30d'
            )

        return list(dict.fromkeys(queries))

    @staticmethod
    def rank_by_title_relevance(claim, documents):
        """
        Rank collected articles using claim-to-title keyword overlap.

        This is a preliminary relevance score, NOT a truth score.
        All documents are retained.
        """

        if not documents:
            return []

        claim_keywords = set(
            EnglishNewsCollector.extract_keywords(claim).split()
        )

        ranked_documents = []

        for document in documents:

            title = document.get("title", "")

            title_keywords = set(
                EnglishNewsCollector.extract_keywords(title).split()
            )

            if not claim_keywords or not title_keywords:
                overlap = 0.0
            else:
                overlap = (
                    len(claim_keywords & title_keywords)
                    / len(claim_keywords)
                )

            document["title_relevance"] = round(overlap, 4)

            if overlap >= 0.5:
                document["preliminary_relevance"] = "DIRECT"
            elif overlap >= 0.25:
                document["preliminary_relevance"] = "TOPICAL"
            elif overlap > 0:
                document["preliminary_relevance"] = "WEAK"
            else:
                document["preliminary_relevance"] = "UNRELATED"

            ranked_documents.append(document)

        ranked_documents.sort(
            key=lambda item: item["title_relevance"],
            reverse=True
        )

        return ranked_documents

    @staticmethod
    def rank_by_semantic_relevance(claim, documents):
        """
        Rank articles using Sentence-BERT semantic similarity.

        This score measures textual relevance, not factual accuracy.
        """

        if not documents:
            return []

        from src.evidence_retrieval import EvidenceRetriever

        retriever = EvidenceRetriever()

        titles = [
            document.get("title", "")
            for document in documents
        ]

        valid_indices = [
            index for index, title in enumerate(titles)
            if title.strip()
        ]

        if not valid_indices:
            return documents

        embeddings = retriever.generate_embeddings(
            [claim] + [titles[index] for index in valid_indices]
        )

        claim_embedding = embeddings[0]

        for position, index in enumerate(valid_indices, start=1):

            similarity = float(
                embeddings[position] @ claim_embedding
            )

            documents[index]["semantic_title_relevance"] = round(
                similarity, 4
            )
            keyword_score = documents[index].get(
                "title_relevance", 0.0
            )

            combined_score = (
                0.3 * keyword_score
                + 0.7 * max(0.0, similarity)
            )

            documents[index]["combined_relevance"] = round(
                combined_score, 4
            )

        documents.sort(
            key=lambda document: document.get(
            "combined_relevance", -1
            ),
            reverse=True
        )

        return documents

    # --------------------------------------------------------
    # GENERAL NEWS DISCOVERY
    # --------------------------------------------------------

    def search_news(self, claim, max_results=10):

        queries = self.generate_search_queries(claim)

        documents = []

        # Add publisher-specific news searches.
        keywords = self.extract_keywords(claim)

        for source_name, domain in ADDITIONAL_NEWS_SOURCES.items():
            queries.append(
                f"site:{domain} {keywords} when:30d"
            )

        # Distribute the result limit across queries.
        per_query_limit = max(1, max_results)

        for query in queries:

            items = self.fetch_rss(query)

            query_documents = []

            for item in items[:MAX_RESULTS_PER_QUERY]:

                document = self.parse_item(
                    item=item,
                    category="news",
                    search_query=query,
                )

                if not document:
                    continue

                # Validate publisher-specific searches.
                if query.startswith("site:"):

                    domain = query.split()[0].replace("site:", "")

                    publisher_url = document.get("source_url", "")

                    if not self.is_allowed_domain(
                        publisher_url,
                        domain
                    ):
                        continue

                query_documents.append(document)

                if len(query_documents) >= per_query_limit:
                    break

            documents.extend(query_documents)

        documents = self.remove_duplicates(documents)

        return documents[:max_results]

    # --------------------------------------------------------
    # FACT-CHECK DISCOVERY
    # --------------------------------------------------------

    def search_fact_checks(
        self,
        claim,
        max_results_per_source=5,
    ):

        base_queries = self.generate_fact_check_queries(claim)

        documents = []

        for source_name, domain in FACT_CHECK_SOURCES.items():

            source_count = 0

            # Restrict every query to the current fact-checking source.
            for base_query in base_queries:

                query = f"site:{domain} {base_query}"

                items = self.fetch_rss(query)

                for item in items[:MAX_RESULTS_PER_QUERY]:

                    document = self.parse_item(
                        item=item,
                        category="fact_check",
                        search_query=query,
                    )

                    if not document:
                        continue

                    publisher_url = document.get("source_url", "")

                    if not self.is_allowed_domain(
                        publisher_url,
                        domain
                    ):
                        continue

                    document["source"] = source_name

                    documents.append(document)
                    source_count += 1

                    if source_count >= max_results_per_source:
                        break

                if source_count >= max_results_per_source:
                    break

            if source_count:
                print(
                    f"{source_name}: "
                    f"{source_count} article(s) collected"
                )

        return self.remove_duplicates(documents)

    # --------------------------------------------------------
    # COMBINED DISCOVERY
    # --------------------------------------------------------

    def collect(
        self,
        claim: str,
        news_limit: int = 10,
        fact_check_limit: int = 5,
    ):
        if not claim or not claim.strip():
            raise ValueError("Claim cannot be empty.")

        claim = claim.strip()
        self._extractions_used = 0

        print("\nSearching general news...")

        news_documents = self.search_news(
            claim,
            max_results=news_limit,
        )

        print(f"News articles collected: {len(news_documents)}")

        print("\nSearching fact-checking sources...")

        fact_check_documents = self.search_fact_checks(
            claim,
            max_results_per_source=fact_check_limit,
        )

        print(
            "Fact-check articles collected:",
            len(fact_check_documents),
        )

        all_documents = self.remove_duplicates(
            news_documents + fact_check_documents
        )

        # Stage 1: Keyword-based title relevance.
        all_documents = self.rank_by_title_relevance(
            claim,
            all_documents
        )

        # Stage 2: Sentence-BERT semantic relevance.
        all_documents = self.rank_by_semantic_relevance(
            claim,
            all_documents
)

        # Stage 3: Extract the highest-ranked articles first.
        all_documents = self.extract_selected_documents(
            all_documents
        )


        # Extract the most relevant articles first.
        all_documents = self.extract_selected_documents(
            all_documents
        )

        return {
            "claim": claim,
            "news": news_documents,
            "fact_checks": fact_check_documents,
            "all_documents": all_documents,
            "total_documents": len(all_documents),
            "article_texts_extracted": sum(
                1 for doc in all_documents
                if doc.get("content_status") == "extracted"
            ),
            "retrieved_at": datetime.now(timezone.utc).isoformat(),
            "discovery_service": "Google News RSS",
            "interpretation_note": (
                "Search results are discovery leads, not proof that a claim "
                "is true or false. Article text may be unavailable. "
                "Publication dates are taken from Google News RSS metadata."
            ),
        }


# ============================================================
# STANDALONE TEST
# ============================================================

if __name__ == "__main__":
    collector = EnglishNewsCollector(
        extract_article_text=True,
        max_article_extractions=MAX_ARTICLE_EXTRACTIONS,
    )

    test_claim = (
        "The government announced a new climate change policy"
    )

    results = collector.collect(
        claim=test_claim,
        news_limit=5,
        fact_check_limit=2,
    )

    print("\n" + "=" * 60)
    print("COLLECTION SUMMARY")
    print("=" * 60)

    print("Claim:", results["claim"])
    print("News:", len(results["news"]))
    print("Fact checks:", len(results["fact_checks"]))
    print("Total unique documents:", results["total_documents"])
    print("Article texts extracted:", results["article_texts_extracted"])

    print("\nCOLLECTED DOCUMENTS")

    for document in results["all_documents"]:
        print("\nTitle:", document["title"])
        print("Publisher:", document["source"])
        print("Category:", document["category"])
        print("Date:", document["date"])
        print("URL:", document["url"] or "Unresolved")
        print("Google News URL:", document["google_news_url"])
        print("URL resolution:", document["url_resolution_status"])
        print("Content status:", document["content_status"])
        print("Extracted text length:", len(document["text"]))
