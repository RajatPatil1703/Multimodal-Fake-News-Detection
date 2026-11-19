import requests
import trafilatura
from bs4 import BeautifulSoup
from pathlib import Path
import pandas as pd

URL = (
    "https://siciliaweb.it/blog-detail/post/501353/"
    "carneficina-di-bambini-ma-i-russi-negano"
)

ROOT = Path(__file__).resolve().parent.parent

OUTPUT = (
    ROOT / "results/recent_datasets/"
    "article_3088673_recovery.txt"
)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 Chrome/120.0.0.0 "
        "Safari/537.36"
    )
}


def main():

    print("=" * 60)
    print("ARTICLE 3088673 TEXT RECOVERY")
    print("=" * 60)

    try:

        response = requests.get(
            URL,
            headers=HEADERS,
            timeout=30
        )

        print("HTTP Status:", response.status_code)
        print("Final URL:", response.url)

        response.raise_for_status()

        html = response.text

        # Method 1: Trafilatura extraction
        text = trafilatura.extract(
            html,
            include_comments=False,
            include_tables=True,
            favor_precision=False,
            favor_recall=True
        )

        if text:
            print("\nTrafilatura extraction successful.")

        # Method 2: BeautifulSoup fallback
        if not text or len(text.split()) < 50:

            print(
                "\nTrying BeautifulSoup fallback..."
            )

            soup = BeautifulSoup(html, "html.parser")

            for element in soup([
                "script",
                "style",
                "nav",
                "footer",
                "header",
                "aside"
            ]):
                element.decompose()

            candidates = []

            for tag in soup.find_all(
                ["article", "main", "div"]
            ):

                content = tag.get_text(
                    separator=" ",
                    strip=True
                )

                if len(content.split()) > len(
                    " ".join(candidates).split()
                ):
                    candidates = [content]

            fallback_text = "\n\n".join(candidates)

            if len(fallback_text.split()) > len(
                (text or "").split()
            ):
                text = fallback_text

        if not text:

            print("\nRECOVERY FAILED")
            return

        word_count = len(text.split())

        print("\nExtracted word count:", word_count)

        OUTPUT.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        OUTPUT.write_text(
            text,
            encoding="utf-8"
        )

        print("\nRECOVERY OUTPUT:")
        print(OUTPUT)

        print("\nARTICLE TEXT PREVIEW:")
        print(text[:2500])

        if word_count < 50:
            print(
                "\nWARNING: Extracted text is too short "
                "for our current training threshold."
            )
        else:
            print(
                "\nRECOVERY SUCCESSFUL: "
                "Text meets the 50-word threshold."
            )

    except requests.RequestException as error:

        print("\nHTTP/DOWNLOAD ERROR:", error)

    except Exception as error:

        print("\nUNEXPECTED ERROR:", error)


if __name__ == "__main__":
    main()