import streamlit as st
import pandas as pd

from pathlib import Path
from PIL import Image


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    ROOT / "results" / "recent_datasets"
    / "multi_fake_image_manual_review.csv"
)

OUTPUT_FILE = INPUT_FILE

LABEL_NAMES = {
    0: "Certainly Fake",
    1: "Probably Fake",
    2: "Probably Real",
    3: "Certainly Real"
}

VISUAL_CATEGORIES = [
    "NEWS_PHOTO",
    "MAP",
    "SCREENSHOT",
    "LOGO",
    "ICON",
    "ILLUSTRATION",
    "STOCK_IMAGE",
    "OTHER"
]

RELEVANCE_OPTIONS = [
    "RELEVANT",
    "UNCERTAIN",
    "IRRELEVANT"
]

DECISION_OPTIONS = [
    "KEEP",
    "REVIEW",
    "REJECT"
]


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="MULTI-Fake Image Review",
    page_icon="🔍",
    layout="wide"
)


# ============================================================
# LOAD DATA
# ============================================================

@st.cache_data
def load_data():

    df = pd.read_csv(INPUT_FILE)

    df = df.astype(object).where(pd.notna(df), "")

    return df


if not INPUT_FILE.exists():

    st.error("Manual review CSV not found.")

    st.stop()


if "review_df" not in st.session_state:

    st.session_state.review_df = load_data()

if "current_index" not in st.session_state:

    st.session_state.current_index = 0


df = st.session_state.review_df


# ============================================================
# SAVE FUNCTION
# ============================================================

def save_data():

    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )


# ============================================================
# HEADER
# ============================================================

st.title("MULTI-Fake-DetectiVE")
st.subheader("Manual Image Relevance Review")

st.markdown(
    "Inspect each image alongside its original article "
    "and record an independent visual relevance decision."
)

st.divider()


# ============================================================
# PROGRESS
# ============================================================

total = len(df)

reviewed = (
    df["Review_Decision"]
    .astype(str)
    .str.strip()
    .ne("")
    .sum()
)

progress = reviewed / total if total else 0

st.progress(progress)

st.write(
    f"**Review Progress:** {reviewed} / {total} articles "
    f"({progress * 100:.1f}%)"
)

st.divider()


# ============================================================
# NAVIGATION
# ============================================================

nav1, nav2, nav3 = st.columns([1, 2, 1])

with nav1:

    if st.button(
        "⬅ Previous",
        use_container_width=True
    ):

        if st.session_state.current_index > 0:

            st.session_state.current_index -= 1

            st.rerun()


with nav2:

    selected = st.number_input(
        "Go to article number",
        min_value=1,
        max_value=max(total, 1),
        value=st.session_state.current_index + 1
    )

    if selected - 1 != st.session_state.current_index:

        st.session_state.current_index = selected - 1

        st.rerun()


with nav3:

    if st.button(
        "Next ➡",
        use_container_width=True
    ):

        if st.session_state.current_index < total - 1:

            st.session_state.current_index += 1

            st.rerun()


# ============================================================
# CURRENT ARTICLE
# ============================================================

index = st.session_state.current_index

row = df.iloc[index]

st.divider()

st.header(f"Article ID: {row['ID']}")

label = int(row["Label"])

st.info(
    f"Original Dataset Label: {LABEL_NAMES[label]} ({label})"
)


# ============================================================
# IMAGE AND ARTICLE
# ============================================================

image_col, article_col = st.columns([1, 1.2])

with image_col:

    st.subheader("Article Image")

    image_path = ROOT / str(row["Image_Path"])

    if image_path.exists():

        with Image.open(image_path) as image:

            st.image(image.copy(), width="stretch")

            st.caption(
                f"Dimensions: {image.width} × {image.height}"
            )

    else:

        st.error("Image file not found.")


with article_col:

    st.subheader("Article Information")

    st.markdown(f"**Title:** {row['Title']}")

    st.markdown("**Extracted Article Text:**")

    with st.container(height=400):

        st.write(row["Text"])


# ============================================================
# REVIEW FORM
# ============================================================

st.divider()

st.header("Visual Review Decision")

category_values = [""] + VISUAL_CATEGORIES

relevance_values = [""] + RELEVANCE_OPTIONS

decision_values = [""] + DECISION_OPTIONS


def existing_index(options, value):

    try:
        return options.index(value)
    except ValueError:
        return 0


with st.form(
    key=f"review_form_{row['ID']}"
):

    category = st.selectbox(
        "Visual Category",
        category_values,
        index=existing_index(
            category_values,
            row["Visual_Category"]
        )
    )

    relevance = st.selectbox(
        "Relevance",
        relevance_values,
        index=existing_index(
            relevance_values,
            row["Relevance_Status"]
        )
    )

    decision = st.selectbox(
        "Review Decision",
        decision_values,
        index=existing_index(
            decision_values,
            row["Review_Decision"]
        )
    )

    notes = st.text_area(
        "Review Notes",
        value=str(row["Review_Notes"]),
        height=100
    )

    submitted = st.form_submit_button(
        "💾 Save Review Decision",
        use_container_width=True
    )

    if submitted:

        if not category or not relevance or not decision:

            st.error(
                "Please complete all three review selections."
            )

        else:

            df.at[index, "Visual_Category"] = category

            df.at[index, "Relevance_Status"] = relevance

            df.at[index, "Review_Decision"] = decision

            df.at[index, "Review_Notes"] = notes

            save_data()

            st.success(
                f"Review saved successfully for article {row['ID']}."
            )

            st.rerun()


# ============================================================
# REVIEW SUMMARY
# ============================================================

st.divider()

st.header("Review Summary")

summary_col1, summary_col2, summary_col3 = st.columns(3)

decisions = df["Review_Decision"].value_counts()

summary_col1.metric(
    "KEEP",
    int(decisions.get("KEEP", 0))
)

summary_col2.metric(
    "REVIEW",
    int(decisions.get("REVIEW", 0))
)

summary_col3.metric(
    "REJECT",
    int(decisions.get("REJECT", 0))
)

st.caption(
    "All saved decisions are written to the original manual-review CSV."
)