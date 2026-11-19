import pandas as pd
import requests
import trafilatura

from pathlib import Path
from bs4 import BeautifulSoup
from urllib.parse import urlparse

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = ROOT / "results" / "recent_datasets" / "article_url_test.csv"

OUTPUT_DIR = ROOT / "results" / "recent_datasets"

OUTPUT_FILE = OUTPUT_DIR / "article_extraction_test.csv"

TIMEOUT = 25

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

accessible = df[df["Accessible"] == True].copy()

# Select five different articles for testing.
samples = accessible.drop_duplicates(
    subset=["Final_URL"]
).head(5)

print("\n====================================")
print("ARTICLE EXTRACTION TEST")
print("====================================")

print("Articles selected:", len(samples))


# ============================================================
# ARTICLE EXTRACTION
# ============================================================

results = []

session = requests.Session()
session.headers.update(HEADERS)

for _, row in samples.iterrows():

    article_url = row["Final_URL"]

    print("\n------------------------------------")
    print("Article ID:", row["ID"])
    print("URL:", article_url)

    result = {
        "ID": row["ID"],
        "URL": article_url,
        "Domain": urlparse(article_url).netloc,
        "Title": "",
        "Text": "",
        "Word_Count": 0,
        "Image_URL": "",
        "Extraction_Status": "FAILED",
        "Error": ""
    }

    try:

        response = session.get(
            article_url,
            timeout=TIMEOUT
        )

        response.raise_for_status()

        downloaded = response.content

        # Extract article text.
        extracted_text = trafilatura.extract(
            downloaded,
            include_comments=False,
            include_tables=False,
            favor_precision=True
        )

        # Extract metadata.
        metadata = trafilatura.extract_metadata(downloaded)

        if metadata and metadata.title:
            result["Title"] = metadata.title

        if extracted_text:
            result["Text"] = extracted_text
            result["Word_Count"] = len(
                extracted_text.split()
            )

            result["Extraction_Status"] = "SUCCESS"
        else:
            result["Error"] = "No article text extracted"

        # Find the primary image from HTML metadata.
        soup = BeautifulSoup(
            downloaded,
            "html.parser"
        )

        image = soup.find(
            "meta",
            property="og:image"
        )

        if image:
            result["Image_URL"] = image.get("content", "")

        print("Title:", result["Title"])
        print("Word count:", result["Word_Count"])
        print("Image found:", bool(result["Image_URL"]))
        print("Status:", result["Extraction_Status"])

    except Exception as error:

        result["Error"] = str(error)

        print("Extraction failed:", error)

    results.append(result)


# ============================================================
# SAVE RESULTS
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

output_df = pd.DataFrame(results)

output_df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# SUMMARY
# ============================================================

successful = (
    output_df["Extraction_Status"] == "SUCCESS"
).sum()

print("\n====================================")
print("EXTRACTION SUMMARY")
print("====================================")

print("Articles tested:", len(output_df))
print("Successfully extracted:", successful)
print("Failed:", len(output_df) - successful)

print(
    "Text extraction rate:",
    round(successful / len(output_df) * 100, 2)
    if len(output_df) else 0,
    "%"
)

print(
    "Articles with image metadata:",
    (output_df["Image_URL"] != "").sum()
)

print("\nResults saved to:")
print(OUTPUT_FILE)