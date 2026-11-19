import pandas as pd
import requests
import trafilatura
import time

from pathlib import Path
from bs4 import BeautifulSoup
from urllib.parse import urlparse


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    ROOT / "results" / "recent_datasets" / "article_url_test.csv"
)

OUTPUT_DIR = ROOT / "results" / "recent_datasets"

OUTPUT_FILE = OUTPUT_DIR / "multi_fake_articles_extracted.csv"

TIMEOUT = 25
DELAY = 0.5

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 Chrome/120.0 Safari/537.36"
    )
}


# ============================================================
# LOAD ACCESSIBLE URLS
# ============================================================

df = pd.read_csv(INPUT_FILE)

accessible = df[
    df["Accessible"].astype(str).str.lower() == "true"
].copy()

accessible = accessible.drop_duplicates(
    subset=["Final_URL"]
)

accessible = accessible[
    accessible["Final_URL"].notna()
]

print("\n========================================")
print("MULTI-FAKE-DETECTIVE ARTICLE EXTRACTION")
print("========================================")

print("Accessible unique URLs:", len(accessible))


# ============================================================
# PREPARE OUTPUT
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

results = []

session = requests.Session()
session.headers.update(HEADERS)


# ============================================================
# ARTICLE EXTRACTION
# ============================================================

for index, (_, row) in enumerate(
    accessible.iterrows(),
    start=1
):

    article_url = row["Final_URL"]

    result = {
        "ID": row["ID"],
        "URL": article_url,
        "Domain": urlparse(article_url).netloc,
        "Title": "",
        "Text": "",
        "Word_Count": 0,
        "Publication_Date": "",
        "Author": "",
        "Site_Name": "",
        "Image_URL": "",
        "Extraction_Status": "FAILED",
        "Error": ""
    }

    print("\n----------------------------------------")
    print(f"Article {index}/{len(accessible)}")
    print("ID:", row["ID"])
    print("Domain:", result["Domain"])

    try:

        response = session.get(
            article_url,
            timeout=TIMEOUT
        )

        response.raise_for_status()

        downloaded = response.content

        # Extract article text
        extracted_text = trafilatura.extract(
            downloaded,
            include_comments=False,
            include_tables=False,
            favor_precision=True
        )

        # Extract article metadata
        metadata = trafilatura.extract_metadata(
            downloaded
        )

        if metadata:

            result["Title"] = (
                getattr(metadata, "title", "") or ""
            )

            result["Publication_Date"] = (
                getattr(metadata, "date", "") or ""
            )

            result["Author"] = (
                getattr(metadata, "author", "") or ""
            )

            result["Site_Name"] = (
                getattr(metadata, "sitename", "") or ""
            )

        # Store extracted text
        if extracted_text:

            result["Text"] = extracted_text

            result["Word_Count"] = len(
                extracted_text.split()
            )

            result["Extraction_Status"] = "SUCCESS"

        else:

            result["Error"] = "No article text extracted"

        # Extract primary image metadata
        soup = BeautifulSoup(
            downloaded,
            "html.parser"
        )

        image = soup.find(
            "meta",
            property="og:image"
        )

        if image:

            result["Image_URL"] = (
                image.get("content", "")
            )

        print("Title:", result["Title"])
        print("Words:", result["Word_Count"])
        print("Image found:", bool(result["Image_URL"]))
        print("Status:", result["Extraction_Status"])

    except Exception as error:

        result["Error"] = str(error)

        print("Error:", error)

    results.append(result)

    # Save progress after every article.
    # This protects completed work if extraction is interrupted.

    pd.DataFrame(results).to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    time.sleep(DELAY)


# ============================================================
# FINAL SUMMARY
# ============================================================

output_df = pd.DataFrame(results)

successful = (
    output_df["Extraction_Status"] == "SUCCESS"
).sum()

failed = len(output_df) - successful

with_text = (
    output_df["Word_Count"] > 0
).sum()

with_images = (
    output_df["Image_URL"] != ""
).sum()

print("\n========================================")
print("FINAL EXTRACTION SUMMARY")
print("========================================")

print("Total articles:", len(output_df))
print("Successfully extracted:", successful)
print("Failed extractions:", failed)

print(
    "Text extraction rate:",
    round(successful / len(output_df) * 100, 2)
    if len(output_df) else 0,
    "%"
)

print("Articles containing text:", with_text)
print("Articles with image metadata:", with_images)

print("\nResults saved to:")
print(OUTPUT_FILE)

print("\nExtraction completed.")