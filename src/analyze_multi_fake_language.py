import pandas as pd
import re
from pathlib import Path
from collections import Counter


# ============================================================
# PATH CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    ROOT
    / "dataset/recent/multi_fake_detective/"
    / "multi_fake_experimental.csv"
)

OUTPUT_DIR = ROOT / "results/recent_datasets"

DETAIL_FILE = (
    OUTPUT_DIR / "multi_fake_language_analysis.csv"
)

SUMMARY_FILE = (
    OUTPUT_DIR / "multi_fake_language_summary.txt"
)


# ============================================================
# LANGUAGE INDICATORS
# ============================================================

ITALIAN_WORDS = {
    "il", "lo", "la", "gli", "le", "un", "una", "di",
    "che", "per", "con", "della", "delle", "dello",
    "sono", "essere", "stato", "stata", "anche",
    "come", "dopo", "prima", "dalla", "nella",
    "sulla", "questo", "questa", "dove", "quando",
    "guerra", "ucraina", "russia", "governo",
    "presidente", "persone", "paese", "oggi",
    "ieri", "notizie", "secondo", "mentre"
}

ENGLISH_WORDS = {
    "the", "and", "is", "are", "was", "were",
    "of", "to", "in", "for", "with", "that",
    "this", "from", "have", "has", "had",
    "not", "but", "they", "their", "which",
    "after", "before", "government", "president",
    "people", "country", "today", "yesterday",
    "news", "according", "while", "war"
}


# ============================================================
# TEXT ANALYSIS
# ============================================================

def tokenize(text):

    return re.findall(
        r"\b[a-zA-ZÀ-ÿ]+\b",
        str(text).lower()
    )


def estimate_language(text):

    words = tokenize(text)

    if not words:
        return "UNKNOWN", 0.0, 0.0, 0.0

    counts = Counter(words)

    italian_count = sum(
        counts[word] for word in ITALIAN_WORDS
    )

    english_count = sum(
        counts[word] for word in ENGLISH_WORDS
    )

    total_words = len(words)

    italian_ratio = italian_count / total_words
    english_ratio = english_count / total_words

    if italian_ratio >= 0.035 and italian_ratio > english_ratio:
        language = "LIKELY_ITALIAN"

    elif english_ratio >= 0.035 and english_ratio > italian_ratio:
        language = "LIKELY_ENGLISH"

    elif italian_ratio >= 0.02 and english_ratio >= 0.02:
        language = "POSSIBLY_MIXED"

    else:
        language = "UNCERTAIN"

    return (
        language,
        round(italian_ratio * 100, 3),
        round(english_ratio * 100, 3),
        total_words
    )


# ============================================================
# TEXT QUALITY ANALYSIS
# ============================================================

def analyze_text_quality(text):

    text = str(text)

    words = tokenize(text)

    replacement_count = text.count("�")

    total_characters = max(len(text), 1)

    replacement_percentage = (
        replacement_count / total_characters
    ) * 100

    unique_words = len(set(words))

    lexical_diversity = (
        unique_words / len(words) * 100
        if words else 0
    )

    return {
        "Word_Count_Recalculated": len(words),
        "Unique_Words": unique_words,
        "Lexical_Diversity_Percentage": round(
            lexical_diversity, 2
        ),
        "Replacement_Character_Count": replacement_count,
        "Replacement_Character_Percentage": round(
            replacement_percentage, 4
        )
    }


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():

    print("=" * 65)
    print("MULTI-FAKE-DETECTIVE LANGUAGE ANALYSIS")
    print("=" * 65)

    # --------------------------------------------------------
    # 1. Load dataset
    # --------------------------------------------------------

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE}"
        )

    df = pd.read_csv(
        INPUT_FILE,
        encoding="utf-8-sig"
    )

    print("\nTotal records:", len(df))

    if "Text" not in df.columns:

        raise ValueError(
            "The dataset does not contain a Text column."
        )

    # --------------------------------------------------------
    # 2. Analyze language and text quality
    # --------------------------------------------------------

    language_results = []

    for _, row in df.iterrows():

        text = row["Text"]

        language, italian_ratio, english_ratio, words = (
            estimate_language(text)
        )

        quality = analyze_text_quality(text)

        language_results.append({

            "ID": row["ID"],

            "Estimated_Language": language,

            "Italian_Indicator_Percentage": italian_ratio,

            "English_Indicator_Percentage": english_ratio,

            **quality

        })

    results = pd.DataFrame(language_results)

    # --------------------------------------------------------
    # 3. Combine original metadata
    # --------------------------------------------------------

    original_columns = [
        column for column in [
            "ID",
            "Label",
            "Title",
            "Text_Word_Count",
            "Encoding_Quality"
        ]
        if column in df.columns
    ]

    results = df[original_columns].merge(
        results,
        on="ID",
        how="inner"
    )

    # --------------------------------------------------------
    # 4. Language distribution
    # --------------------------------------------------------

    language_distribution = (
        results["Estimated_Language"]
        .value_counts()
    )

    # --------------------------------------------------------
    # 5. Encoding statistics
    # --------------------------------------------------------

    corrupted_records = (
        results["Replacement_Character_Count"] > 0
    ).sum()

    clean_records = len(results) - corrupted_records

    # --------------------------------------------------------
    # 6. Average text statistics
    # --------------------------------------------------------

    average_words = round(
        results["Word_Count_Recalculated"].mean(), 2
    )

    average_lexical_diversity = round(
        results["Lexical_Diversity_Percentage"].mean(), 2
    )

    # --------------------------------------------------------
    # 7. Save detailed results
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(
        DETAIL_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # 8. Generate summary
    # --------------------------------------------------------

    report = []

    report.append("=" * 60)
    report.append("MULTI-FAKE-DETECTIVE LANGUAGE ANALYSIS")
    report.append("=" * 60)

    report.append(
        f"\nTotal analyzed records: {len(results)}"
    )

    report.append(
        "\nESTIMATED LANGUAGE DISTRIBUTION"
    )

    for language, count in language_distribution.items():

        percentage = count / len(results) * 100

        report.append(
            f"{language}: {count} "
            f"({percentage:.2f}%)"
        )

    report.append(
        "\nTEXT QUALITY"
    )

    report.append(
        f"Average word count: {average_words}"
    )

    report.append(
        "Average lexical diversity: "
        f"{average_lexical_diversity}%"
    )

    report.append(
        "\nENCODING QUALITY"
    )

    report.append(
        f"Records without replacement characters: {clean_records}"
    )

    report.append(
        f"Records with replacement characters: {corrupted_records}"
    )

    report.append(
        "\nMETHODOLOGY NOTES"
    )

    report.append(
        "- Language estimates use manually curated Italian "
        "and English word indicators."
    )

    report.append(
        "- These estimates are preliminary and are not "
        "a validated language identification system."
    )

    report.append(
        "- Original text and labels remain unchanged."
    )

    report.append(
        "- No automatic translation or encoding repair "
        "was performed."
    )

    report.append(
        "\nOUTPUT FILE"
    )

    report.append(str(DETAIL_FILE))

    report_text = "\n".join(report)

    SUMMARY_FILE.write_text(
        report_text,
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # 9. Display results
    # --------------------------------------------------------

    print("\n" + report_text)

    print("\n" + "=" * 65)
    print("LANGUAGE ANALYSIS COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()