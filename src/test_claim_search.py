from src.news_collector import EnglishNewsCollector


def main():

    claim = "The government announced a new climate change policy"

    collector = EnglishNewsCollector(
        extract_article_text=False
    )

    print("\nCOLLECTING NEWS...")
    news = collector.search_news(
        claim,
        max_results=3
    )

    print("\nCOLLECTING FACT-CHECKS...")
    facts = collector.search_fact_checks(
        claim,
        max_results_per_source=1
    )

    # Apply preliminary title relevance ranking.
    news = collector.rank_by_title_relevance(claim, news)
    facts = collector.rank_by_title_relevance(claim, facts)

    print("\n" + "=" * 60)
    print("COLLECTION RESULTS")
    print("=" * 60)

    print("News:", len(news))
    print("Fact-checks:", len(facts))

    print("\nNEWS ARTICLES")

    for index, document in enumerate(news, 1):
        print(f"\n{index}. {document.get('title')}")
        print("Source:", document.get("source"))
        print("URL:", document.get("url"))
        print("Domain match:", document.get("publisher_domain_match"))
        print("Title relevance:", document.get("title_relevance"))
        print("Relevance category:", document.get("preliminary_relevance"))
        print("Content status:", document.get("content_status"))

    print("\nFACT-CHECK ARTICLES")

    for index, document in enumerate(facts, 1):
        print(f"\n{index}. {document.get('title')}")
        print("Source:", document.get("source"))
        print("URL:", document.get("url"))
        print("Domain match:", document.get("publisher_domain_match"))
        print("Title relevance:", document.get("title_relevance"))
        print("Relevance category:", document.get("preliminary_relevance"))
        print("Content status:", document.get("content_status"))


if __name__ == "__main__":
    main()