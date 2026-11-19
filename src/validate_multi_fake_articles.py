import pandas as pd
import re

from pathlib import Path
from urllib.parse import urlparse


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    ROOT / "results" / "recent_datasets"
    / "multi_fake_articles_extracted.csv"
)

OUTPUT_DIR = ROOT / "results" / "recent_datasets"

QUALITY_FILE = (
    OUTPUT_DIR / "multi_fake_article_quality_report.csv"
)

FLAGGED_FILE = (
    OUTPUT_DIR / "multi_fake_flagged_articles.csv"
)

SUMMARY_FILE = (
    OUTPUT_DIR / "multi_fake_quality_summary.txt"
)

MIN_WORD_COUNT = 100


# ============================================================
# LOAD DATA
# ============================================================

print("\n==========================================")
print("MULTI-FAKE-DETECTIVE DATA QUALITY CHECK")
print("==========================================")

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input file not found: {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

print("\nTotal records:", len(df))


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def is_valid_url(value):

    if pd.isna(value) or not str(value).strip():
        return False

    try:
        parsed = urlparse(str(value))

        return (
            parsed.scheme in ("http", "https")
            and bool(parsed.netloc)
        )

    except Exception:
        return False


def normalize_text(value):

    if pd.isna(value):
        return ""

    text = str(value).lower()

    text = re.sub(r"\s+", " ", text)

    text = re.sub(r"[^\w\s]", "", text)

    return text.strip()


def is_suspicious_title(value):

    if pd.isna(value):
        return True

    title = str(value).strip().lower()

    suspicious_titles = {
        "",
        "linkedin",
        "facebook",
        "twitter",
        "home",
        "404",
        "page not found",
        "access denied"
    }

    return title in suspicious_titles


# ============================================================
# INITIALIZE QUALITY REPORT
# ============================================================

report = df.copy()

report["Quality_Issues"] = ""

report["Quality_Status"] = "PASS"

report["Duplicate_ID"] = False

report["Duplicate_URL"] = False

report["Duplicate_Text"] = False

report["Short_Text"] = False

report["Suspicious_Title"] = False

report["Missing_Publication_Date"] = False

report["Invalid_Publication_Date"] = False

report["Missing_Image_URL"] = False

report["Invalid_Image_URL"] = False

report["Invalid_Article_URL"] = False


# ============================================================
# CHECK DUPLICATE RECORDS
# ============================================================

report["Duplicate_ID"] = (
    report["ID"].duplicated(keep=False)
)

report["Duplicate_URL"] = (
    report["URL"].duplicated(keep=False)
)

normalized_text = report["Text"].apply(
    normalize_text
)

report["Normalized_Text"] = normalized_text

report["Duplicate_Text"] = (
    normalized_text.ne("")
    & normalized_text.duplicated(keep=False)
)


# ============================================================
# CHECK TEXT QUALITY
# ============================================================

report["Actual_Word_Count"] = (
    report["Text"]
    .fillna("")
    .astype(str)
    .apply(lambda x: len(x.split()))
)

report["Short_Text"] = (
    report["Actual_Word_Count"] < MIN_WORD_COUNT
)

report["Word_Count_Mismatch"] = (
    report["Word_Count"].fillna(0).astype(int)
    != report["Actual_Word_Count"]
)


# ============================================================
# CHECK TITLES
# ============================================================

report["Suspicious_Title"] = (
    report["Title"].apply(is_suspicious_title)
)


# ============================================================
# CHECK PUBLICATION DATES
# ============================================================

dates = pd.to_datetime(
    report["Publication_Date"],
    errors="coerce",
    utc=True
)

report["Parsed_Publication_Date"] = dates

report["Missing_Publication_Date"] = (
    report["Publication_Date"].isna()
    | report["Publication_Date"].astype(str).str.strip().eq("")
)

report["Invalid_Publication_Date"] = (
    ~report["Missing_Publication_Date"]
    & dates.isna()
)


# ============================================================
# CHECK ARTICLE AND IMAGE URLS
# ============================================================

report["Invalid_Article_URL"] = (
    ~report["URL"].apply(is_valid_url)
)

report["Missing_Image_URL"] = (
    report["Image_URL"].isna()
    | report["Image_URL"].astype(str).str.strip().eq("")
)

report["Invalid_Image_URL"] = (
    ~report["Missing_Image_URL"]
    & ~report["Image_URL"].apply(is_valid_url)
)


# ============================================================
# CHECK EXTRACTION STATUS
# ============================================================

report["Extraction_Failed"] = (
    report["Extraction_Status"].astype(str).str.upper()
    != "SUCCESS"
)


# ============================================================
# GENERATE QUALITY FLAGS
# ============================================================

checks = {
    "Extraction failed": "Extraction_Failed",
    "Short article text": "Short_Text",
    "Suspicious title": "Suspicious_Title",
    "Duplicate ID": "Duplicate_ID",
    "Duplicate URL": "Duplicate_URL",
    "Duplicate article text": "Duplicate_Text",
    "Missing publication date": "Missing_Publication_Date",
    "Invalid publication date": "Invalid_Publication_Date",
    "Missing image URL": "Missing_Image_URL",
    "Invalid image URL": "Invalid_Image_URL",
    "Invalid article URL": "Invalid_Article_URL",
    "Word count mismatch": "Word_Count_Mismatch"
}

for issue_name, column_name in checks.items():

    mask = report[column_name].fillna(False)

    report.loc[mask, "Quality_Issues"] += (
        issue_name + "; "
    )


report["Quality_Status"] = report[
    "Quality_Issues"
].apply(
    lambda x: "REVIEW" if x else "PASS"
)


# ============================================================
# SAVE REPORTS
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# Remove internal normalized text column.
report = report.drop(
    columns=["Normalized_Text"]
)

report.to_csv(
    QUALITY_FILE,
    index=False,
    encoding="utf-8-sig"
)

flagged = report[
    report["Quality_Status"] == "REVIEW"
].copy()

flagged.to_csv(
    FLAGGED_FILE,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# GENERATE SUMMARY
# ============================================================

summary = []

summary.append("MULTI-FAKE-DETECTIVE DATA QUALITY SUMMARY")
summary.append("=" * 50)

summary.append(f"Total records: {len(report)}")

summary.append(
    f"Records requiring review: {len(flagged)}"
)

summary.append(
    f"Records passing checks: "
    f"{(report['Quality_Status'] == 'PASS').sum()}"
)

summary.append("")

summary.append("INDIVIDUAL QUALITY CHECKS")
summary.append("-" * 50)

for issue_name, column_name in checks.items():

    count = int(
        report[column_name].fillna(False).sum()
    )

    summary.append(
        f"{issue_name}: {count}"
    )


summary.append("")
summary.append("EXTRACTION STATUS")
summary.append("-" * 50)

summary.append(
    f"Successful: "
    f"{(report['Extraction_Status'] == 'SUCCESS').sum()}"
)

summary.append(
    f"Failed: "
    f"{report['Extraction_Failed'].sum()}"
)

summary.append("")
summary.append("OUTPUT FILES")
summary.append("-" * 50)

summary.append(str(QUALITY_FILE))
summary.append(str(FLAGGED_FILE))


summary_text = "\n".join(summary)

with open(
    SUMMARY_FILE,
    "w",
    encoding="utf-8"
) as file:

    file.write(summary_text)


# ============================================================
# DISPLAY SUMMARY
# ============================================================

print("\n" + summary_text)

print("\n==========================================")
print("QUALITY VALIDATION COMPLETED")
print("==========================================")