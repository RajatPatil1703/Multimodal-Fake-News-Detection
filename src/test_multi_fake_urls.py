import pandas as pd
import requests
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "dataset"
    / "recent"
    / "multi_fake_detective"
    / "train"
    / "MULTI-Fake-Detective_Task1_IDs - MULTI-Fake-Detective_Task1_IDs.tsv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "results"
    / "recent_datasets"
    / "article_url_test.csv"
)

TIMEOUT = 15
MAX_WORKERS = 5

# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading training dataset...")

df = pd.read_csv(INPUT_FILE, sep="\t")

articles = (
    df[df["Type"] == "article"]
    .drop_duplicates(subset=["ID", "URL"])
    .copy()
)

print("Unique articles:", len(articles))

# ============================================================
# URL TEST FUNCTION
# ============================================================

def check_url(row):

    url = row["URL"]

    result = {
        "ID": row["ID"],
        "Original_URL": url,
        "Final_URL": "",
        "HTTP_Status": None,
        "Accessible": False,
        "Error": ""
    }

    try:

        response = requests.get(
            url,
            timeout=TIMEOUT,
            allow_redirects=True,
            headers={
                "User-Agent": "Mozilla/5.0"
            }
        )

        result["Final_URL"] = response.url
        result["HTTP_Status"] = response.status_code

        result["Accessible"] = (
            response.status_code < 400
        )

    except requests.RequestException as error:

        result["Error"] = str(error)

    return result


# ============================================================
# TEST URLS
# ============================================================

print("\nChecking shortened article URLs...\n")

results = []

with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:

    futures = [
        executor.submit(check_url, row)
        for _, row in articles.iterrows()
    ]

    for future in tqdm(
        as_completed(futures),
        total=len(futures)
    ):

        results.append(future.result())


# ============================================================
# SAVE RESULTS
# ============================================================

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_FILE,
    index=False
)

# ============================================================
# SUMMARY
# ============================================================

successful = results_df["Accessible"].sum()

print("\n====================================")
print("URL ACCESSIBILITY RESULTS")
print("====================================")

print("Unique URLs tested:", len(results_df))
print("Accessible:", successful)
print("Inaccessible:", len(results_df) - successful)

print(
    "Accessibility rate:",
    round(successful / len(results_df) * 100, 2),
    "%"
)

print("\nHTTP status distribution:")

print(
    results_df["HTTP_Status"]
    .value_counts(dropna=False)
    .sort_index()
)

print("\nResults saved to:")
print(OUTPUT_FILE)