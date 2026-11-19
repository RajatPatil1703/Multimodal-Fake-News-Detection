import json

import sys

from datetime import datetime

from pathlib import Path

from urllib.parse import quote_plus



import pandas as pd

import streamlit as st

from PIL import Image





# ============================================================
# PROJECT CONFIGURATION
# ============================================================
BASE_DIR = Path(__file__).resolve().parent

SRC_DIR = BASE_DIR / "src"



if str(SRC_DIR) not in sys.path:

    sys.path.insert(0, str(SRC_DIR))



from predict import predict





# ============================================================
# PAGE CONFIGURATION
# ============================================================
st.set_page_config(

    page_title="Multimodal Fake News Detection",

    page_icon="🔍",

    layout="wide"

)





# ============================================================
# CLASS LABELS
# ============================================================
CLASS_LABELS = {

    0: "🔴 Fake News",

    1: "🟢 Real News"

}





# ============================================================
# FACT-CHECKING SOURCES
# ============================================================
FACT_CHECKERS = [

    {

        "name": "BOOM Live",

        "domain": "boomlive.in/fact-check",

        "description": "Indian misinformation, viral images and claims."

    },

    {

        "name": "Alt News",

        "domain": "altnews.in",

        "description": "Indian news and viral claim verification."

    },

    {

        "name": "Factly",

        "domain": "factly.in",

        "description": "Fact-checking and data verification."

    },

    {

        "name": "Reuters Fact Check",

        "domain": "reuters.com/fact-check",

        "description": "International news and misinformation."

    },

    {

        "name": "AP Fact Check",

        "domain": "apnews.com/hub/ap-fact-check",

        "description": "International claims and news verification."

    },

    {

        "name": "Snopes",

        "domain": "snopes.com",

        "description": "Viral stories, rumours and misinformation."

    },

    {

        "name": "PIB Fact Check",

        "domain": "pib.gov.in/factcheck",

        "description": "Claims concerning the Government of India."

    }

]





def create_fact_check_url(headline, domain):

    search_query = f'site:{domain} "{headline}"'

    return "https://www.google.com/search?q=" + quote_plus(search_query)





# ============================================================
# CACHED ENGLISH VERIFICATION ENGINE
# ============================================================
@st.cache_resource(show_spinner=False)

def load_english_verification_engine():

    """Load the English models once per Streamlit process."""

    from english_verification_engine import EnglishVerificationEngine



    return EnglishVerificationEngine(relevance_threshold=0.50)





# ============================================================
# SESSION STATE
# ============================================================
if "prediction_history" not in st.session_state:

    st.session_state.prediction_history = []



if "english_history" not in st.session_state:

    st.session_state.english_history = []





# ============================================================
# APPLICATION HEADER
# ============================================================
st.title("🔍 Multimodal Fake News Detection")



st.caption(

    "CNN + BiLSTM Multimodal Classification | "

    "DeBERTa + Semantic Retrieval + NLI Evidence Analysis"

)



st.info(

    "This application provides model-based classification and, when "

    "evidence is supplied, an automated assessment of how that evidence "

    "relates to a claim. Neither output is a substitute for independent "

    "fact-checking."

)



with st.expander("About this Project"):

    st.markdown(

        """

        ### Existing multimodal system

        - CNN: image feature extraction

        - BiLSTM: text feature extraction

        - Feature fusion: combines image and text features

        - Classifier: predicts the Fakeddit-associated class



        **Fakeddit test accuracy:** 83.16%



        Fakeddit uses distant supervision based on subreddit themes.

        Its labels do not represent independent fact-checking of every item.



        ### English text verification system

        - DeBERTa-v3-base: predicts classes learned from Fakeddit training labels.

        - Sentence-BERT: retrieves semantically similar supplied evidence.

        - NLI DeBERTa-v3-small: estimates whether each evidence passage

          supports, contradicts, or is neutral toward the claim.

        - Evidence aggregation: reports support, contradiction, conflict,

          or insufficient evidence.



        The DeBERTa class probability is not a probability that a claim is

        factually true. NLI output can also be wrong and requires source and

        context review.

        """

    )





# ============================================================
# APPLICATION MODES
# ============================================================
multimodal_tab, english_tab = st.tabs(

    ["🖼️ Multimodal Analysis", "📝 English Text Verification"]

)





# ============================================================
# TAB 1: EXISTING MULTIMODAL APPLICATION
# ============================================================
with multimodal_tab:



    st.header("Multimodal News Analysis")

    st.write("Analyse a headline together with its associated news image.")



    headline = st.text_area(

        "News Headline",

        placeholder="Enter your news headline...",

        height=120,

        key="multimodal_headline"

    )



    uploaded_image = st.file_uploader(

        "Upload Associated News Image",

        type=["jpg", "jpeg", "png", "webp"],

        key="multimodal_image"

    )



    if uploaded_image is not None:

        try:

            preview_image = Image.open(uploaded_image).convert("RGB")

            st.image(

                preview_image,

                caption="Uploaded News Image",

                width=350

            )

        except Exception as error:

            st.error(f"Could not read the uploaded image: {error}")



    if st.button(

        "🔍 Detect Fake News",

        type="primary",

        width="stretch",

        key="run_multimodal"

    ):

        if not headline.strip():

            st.warning("Please enter a news headline.")



        elif uploaded_image is None:

            st.warning("Please upload an associated image.")



        else:

            image_path = None



            try:

                with st.spinner("Analysing headline and image..."):

                    temp_dir = BASE_DIR / "temp"

                    temp_dir.mkdir(exist_ok=True)



                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

                    image_path = temp_dir / f"uploaded_{timestamp}.jpg"



                    image = Image.open(uploaded_image).convert("RGB")

                    image.save(image_path, format="JPEG")



                    predicted_class, confidence, class_probabilities = predict(

                        headline,

                        image_path

                    )



                predicted_label = CLASS_LABELS[predicted_class]



                prediction_record = {

                    "Headline": headline,

                    "Predicted Result": predicted_label,

                    "Confidence": f"{confidence:.2f}%",

                    "Date and Time": datetime.now().strftime(

                        "%d-%m-%Y %H:%M:%S"

                    )

                }



                st.session_state.prediction_history.insert(

                    0,

                    prediction_record

                )



                st.success("Multimodal analysis completed.")



                st.subheader("Prediction Results")



                col1, col2 = st.columns(2)



                with col1:

                    st.metric("Predicted Result", predicted_label)



                with col2:

                    st.metric("Model Confidence", f"{confidence:.2f}%")



                st.subheader("Class Probability Analysis")



                col1, col2 = st.columns(2)



                with col1:

                    st.metric(

                        "🔴 Fake News Probability",

                        f"{class_probabilities[0] * 100:.2f}%"

                    )



                with col2:

                    st.metric(

                        "🟢 Real News Probability",

                        f"{class_probabilities[1] * 100:.2f}%"

                    )



                probability_data = pd.DataFrame(

                    {

                        "Probability (%)": [

                            class_probabilities[0] * 100,

                            class_probabilities[1] * 100

                        ]

                    },

                    index=["Fake News", "Real News"]

                )



                st.subheader("Prediction Confidence Chart")

                st.bar_chart(probability_data)



                st.warning(

                    "This prediction reflects patterns learned from "

                    "Fakeddit labels. It is not independent proof that "

                    "the news is fake or real."

                )



                st.subheader("🌐 Search Independent Fact-Checking Sources")



                st.caption(

                    "These buttons open site-restricted searches. They do "

                    "not automatically retrieve or verify articles."

                )



                for start in range(0, len(FACT_CHECKERS), 2):

                    cols = st.columns(2)



                    for offset, checker in enumerate(

                        FACT_CHECKERS[start:start + 2]

                    ):

                        with cols[offset]:

                            st.link_button(

                                f"🔎 Search on {checker['name']}",

                                create_fact_check_url(

                                    headline,

                                    checker["domain"]

                                ),

                                width="stretch"

                            )

                            st.caption(checker["description"])



                st.info(

                    "PIB Fact Check handles claims concerning the "

                    "Government of India. For other topics, consult "

                    "independent fact-checking and authoritative sources."

                )



            except Exception as error:

                st.error(f"Multimodal prediction failed: {error}")



            finally:

                if image_path is not None and image_path.exists():

                    try:

                        image_path.unlink()

                    except OSError:

                        pass





# ============================================================
# TAB 2: ENGLISH TEXT CLASSIFICATION + EVIDENCE VERIFICATION
# ============================================================
with english_tab:



    st.header("English Text Verification")



    st.write(

        "Submit an English claim or news passage. The DeBERTa classifier "

        "will analyse its learned Fakeddit patterns. You can also provide "

        "evidence passages for semantic retrieval and NLI analysis."

    )



    english_text = st.text_area(

        "Claim or News Text",

        placeholder="Enter the English claim or news text to analyse...",

        height=150,

        key="english_claim"

    )

    st.markdown("### Automatic Evidence Collection")



    st.caption(

        "Search English-language news and fact-checking sources "

        "using Google News RSS."

    )



    auto_col1, auto_col2 = st.columns(2)



    with auto_col1:

        news_limit = st.selectbox(

            "Maximum news articles",

            [3, 5, 10],

            index=0,

            key="auto_news_limit"

        )



    with auto_col2:

        fact_check_limit = st.selectbox(

            "Maximum articles per fact-checking source",

            [1, 2, 3],

            index=0,

            key="auto_fact_check_limit"

        )



    auto_collect = st.checkbox(

        "Automatically collect evidence before analysis",

        value=False,

        key="auto_collect_evidence"

    )



    with st.expander("Provide evidence passages (optional)", expanded=True):

        st.markdown(

            """

            **Note:** Evidence can now be collected automatically from

            news and fact-checking sources. You can also provide your own

            evidence passages for additional analysis.



            Automatically collected articles and manually supplied

            passages are analysed together.



            Separate multiple passages using a line containing exactly.

            """

        )



        evidence_text = st.text_area(

            "Evidence passages",

            placeholder=(

                "Paste the first evidence passage here.\n"

                "---\n"

                "Paste a second evidence passage here."

            ),

            height=180,

            key="english_evidence"

        )



        evidence_source = st.text_input(

            "Evidence source name (applies to pasted passages)",

            value="User-provided source",

            key="english_evidence_source"

        )



    if st.button(

        "🧠 Analyse English Text",

        type="primary",

        width="stretch",

        key="run_english"

    ):



        if not english_text.strip():

            st.warning("Please enter text to analyse.")



        else:

            evidence_documents = []
            collection = None



            # ------------------------------------------------
            # AUTOMATIC EVIDENCE COLLECTION
            # ------------------------------------------------
            if auto_collect:



                try:

                    from src.news_collector import EnglishNewsCollector



                    with st.spinner(

                        "Searching news and fact-checking sources..."

                    ):



                        collector = EnglishNewsCollector(

                            extract_article_text=True,

                            max_article_extractions=8

                        )



                        collection = collector.collect(

                            claim=english_text.strip(),

                            news_limit=news_limit,

                            fact_check_limit=fact_check_limit

                        )



                    automatic_documents = collection["all_documents"]



                    evidence_documents.extend(

                        automatic_documents

                    )





                    st.success(

                        f"Collected {collection['total_documents']} articles. "

                        f"Successfully extracted text from "

                        f"{collection['article_texts_extracted']} articles."

                    )



                except Exception as collection_error:



                    st.error(

                        f"Automatic evidence collection failed: "

                        f"{collection_error}"

                    )



            # ------------------------------------------------
            # MANUAL EVIDENCE COLLECTION
            # ------------------------------------------------
            if evidence_text.strip():

                passages = [

                    part.strip()

                    for part in evidence_text.split("\n---\n")

                    if part.strip()

                ]



                for index, passage in enumerate(passages, start=1):

                    evidence_documents.append(

                        {

                            "title": f"User-provided evidence {index}",

                            "text": passage,

                            "source": evidence_source.strip()

                            or "User-provided source",

                            "url": "",

                            "date": ""

                        }

                    )



            try:

                with st.spinner(

                    "Loading models and analysing the submitted text..."

                ):

                    engine = load_english_verification_engine()



                    result = engine.analyse(

                        text=english_text.strip(),

                        evidence_documents=evidence_documents,

                        top_k=5

                    )



                classification = result["classification"]

                verification = result["evidence_verification"]



                st.success("English text analysis completed.")



                st.subheader("1. DeBERTa Classification")

                                # ============================================
                # AUTOMATIC COLLECTION RESULTS
                # ============================================
                if auto_collect and collection:



                    st.divider()

                    st.subheader("Automatic Evidence Collection")



                    col1, col2, col3 = st.columns(3)



                    col1.metric(

                        "News Articles",

                        len(collection["news"])

                    )



                    col2.metric(

                        "Fact-Check Articles",

                        len(collection["fact_checks"])

                    )



                    col3.metric(

                        "Extracted Articles",

                        collection["article_texts_extracted"]

                    )



                    # ----------------------------------------
                    # FACT-CHECK ARTICLES
                    # ----------------------------------------
                    st.markdown("#### Fact-Checking Sources")



                    if collection["fact_checks"]:



                        for index, article in enumerate(

                            collection["fact_checks"], 1

                        ):



                            with st.expander(

                                f"{index}. {article.get('title', 'Untitled')}"

                            ):



                                st.write(

                                    "Publisher:",

                                    article.get("source", "Unknown")

                                )



                                st.write(

                                    "Publication date:",

                                    article.get("date", "Unknown")

                                )



                                st.write(

                                    "Content status:",

                                    article.get("content_status", "Unknown")

                                )



                                if article.get("url"):

                                    st.link_button(

                                        "Open Original Article",

                                        article["url"]

                                    )



                    else:

                        st.info("No fact-check articles were found.")



                    # ----------------------------------------
                    # NEWS ARTICLES
                    # ----------------------------------------
                    st.markdown("#### News Coverage")



                    if collection["news"]:



                        for index, article in enumerate(

                            collection["news"], 1

                        ):



                            with st.expander(

                                f"{index}. {article.get('title', 'Untitled')}"

                            ):



                                st.write(

                                    "Publisher:",

                                    article.get("source", "Unknown")

                                )



                                st.write(

                                    "Publication date:",

                                    article.get("date", "Unknown")

                                )



                                st.write(

                                    "Content status:",

                                    article.get("content_status", "Unknown")

                                )



                                if article.get("url"):

                                    st.link_button(

                                        "Open Original Article",

                                        article["url"]

                                    )



                    else:

                        st.info("No news articles were found.")



                col1, col2, col3 = st.columns(3)



                with col1:

                    st.metric(

                        "Predicted Class",

                        classification["prediction"]

                    )



                with col2:

                    st.metric(

                        "Fake News Score",

                        f"{classification['fake_probability'] * 100:.2f}%"

                    )



                with col3:

                    st.metric(

                        "Real News Score",

                        f"{classification['real_probability'] * 100:.2f}%"

                    )



                st.caption(

                    "These are classification scores learned from "

                    "Fakeddit weak labels, not factual truth probabilities."

                )



                probability_data = pd.DataFrame(

                    {

                        "Score (%)": [

                            classification["fake_probability"] * 100,

                            classification["real_probability"] * 100

                        ]

                    },

                    index=["Fake News class", "Real News class"]

                )



                st.bar_chart(probability_data)



                st.divider()

                st.subheader("2. Evidence Verification")



                status = verification["status"]



                if status == "SUPPORTED BY AVAILABLE EVIDENCE":

                    st.success(status)

                elif status == "CONTRADICTED BY AVAILABLE EVIDENCE":

                    st.error(status)

                elif status == "CONFLICTING EVIDENCE":

                    st.warning(status)

                else:

                    st.info(status)



                st.write(verification["reason"])



                # Passage counts and unique-article counts are displayed
                # separately because several passages can come from one article.
                metric_cols = st.columns(4)

                passage_metrics = [
                    ("Retrieved passages", verification.get("retrieved_count", 0)),
                    ("Analysed passages", verification.get("analysed_count", 0)),
                    ("Unique articles", verification.get("article_count", 0)),
                    ("Fact-check passages", verification.get("fact_check_count", 0))
                ]

                for column, (label, value) in zip(metric_cols, passage_metrics):
                    column.metric(label, value)

                article_metric_cols = st.columns(4)

                article_metrics = [
                    ("Supporting articles", verification.get("supporting_count", 0)),
                    ("Contradicting articles", verification.get("contradicting_count", 0)),
                    ("Conflicting articles", verification.get("conflicting_count", 0)),
                    ("Neutral articles", verification.get("neutral_count", 0))
                ]

                for column, (label, value) in zip(article_metric_cols, article_metrics):
                    column.metric(label, value)

                # Each original article is counted once in this summary.
                article_results = verification.get("article_results", [])

                if article_results:
                    st.markdown("#### Article-level evidence assessment")

                    for index, article in enumerate(article_results, start=1):
                        assessment = article.get("assessment", "UNASSESSED")
                        title = article.get("title", "Untitled")
                        source = article.get("source", "Unknown")

                        with st.expander(f"{index}. {title} — {assessment}"):
                            st.write("Publisher:", source)
                            st.write("Assessment:", assessment)
                            st.write(
                                "Passages considered:",
                                article.get(
                                    "passage_count",
                                    len(article.get("passages", []))
                                )
                            )
                            st.write(
                                "Maximum entailment signal:",
                                f"{article.get('support_score', 0.0):.4f}"
                            )
                            st.write(
                                "Maximum contradiction signal:",
                                f"{article.get('contradiction_score', 0.0):.4f}"
                            )
                            st.write(
                                "Maximum neutral signal:",
                                f"{article.get('neutral_score', 0.0):.4f}"
                            )

                            if article.get("url"):
                                st.link_button(
                                    "Open original article",
                                    article["url"]
                                )

                    st.caption(
                        "Article-level signal scores come from NLI outputs. "
                        "They are not calibrated probabilities that an article "
                        "or claim is factually true."
                    )

                if verification["evidence"]:

                    st.markdown("#### Individual evidence analysis")



                    for index, item in enumerate(

                        verification["evidence"],

                        start=1

                    ):

                        with st.expander(

                            f"{index}. {item['title']} — "

                            f"{item['prediction'].upper()}"

                        ):

                            st.write("Source:", item["source"])

                            st.write(

                                "Semantic similarity:",

                                (

                                    f"{item['similarity']:.4f}"

                                    if item["similarity"] is not None

                                    else "Unavailable"

                                )

                            )

                            st.write(

                                "NLI confidence:",

                                f"{item['confidence']:.4f}"

                            )



                            st.write("NLI probabilities:")

                            st.json(item["probabilities"])



                            if item.get("url"):

                                st.link_button(

                                    "Open evidence source",

                                    item["url"]

                                )



                if verification["excluded_evidence"]:

                    with st.expander("Excluded low-relevance evidence"):

                        for item in verification["excluded_evidence"]:

                            st.write("Title:", item["title"])

                            st.write("Source:", item["source"])

                            st.write(

                                "Similarity:",

                                f"{item['similarity']:.4f}"

                            )

                            st.write("Reason:", item["reason"])



                st.divider()

                st.subheader("3. Combined Interpretation")

                st.write(result["interpretation"])



                st.warning(

                    "Automated semantic similarity and NLI predictions can "

                    "be incorrect. Review original sources, publication "

                    "dates, context and source reliability before reaching "

                    "a conclusion. No evidence supplied means the system "

                    "must report insufficient evidence."

                )



                st.subheader("4. Independent Fact-Checking Searches")



                for start in range(0, len(FACT_CHECKERS), 2):

                    cols = st.columns(2)



                    for offset, checker in enumerate(

                        FACT_CHECKERS[start:start + 2]

                    ):

                        with cols[offset]:

                            st.link_button(

                                f"🔎 Search on {checker['name']}",

                                create_fact_check_url(

                                    english_text.strip(),

                                    checker["domain"]

                                ),

                                width="stretch"

                            )

                            st.caption(checker["description"])



                history_record = {

                    "Text": english_text.strip(),

                    "DeBERTa prediction": classification["prediction"],

                    "Evidence status": verification["status"],

                    "Evidence passages analysed": verification["analysed_count"],
                    "Unique articles": verification.get("article_count", 0),
                    "Supporting articles": verification.get("supporting_count", 0),
                    "Contradicting articles": verification.get("contradicting_count", 0),
                    "Conflicting articles": verification.get("conflicting_count", 0),

                    "Date and Time": datetime.now().strftime(

                        "%d-%m-%Y %H:%M:%S"

                    )

                }



                st.session_state.english_history.insert(

                    0,

                    history_record

                )



            except Exception as error:

                st.error(f"English verification failed: {error}")





# ============================================================
# PREDICTION HISTORY
# ============================================================
st.divider()

st.header("📋 Analysis History")



history_tab1, history_tab2 = st.tabs(

    ["Multimodal History", "English Verification History"]

)



with history_tab1:

    history = st.session_state.prediction_history



    if history:

        st.write(f"Total multimodal predictions: **{len(history)}**")



        history_df = pd.DataFrame(history)



        st.dataframe(

            history_df,

            width="stretch",

            hide_index=True

        )



        st.download_button(

            label="Download Multimodal History",

            data=history_df.to_csv(index=False).encode("utf-8"),

            file_name="multimodal_prediction_history.csv",

            mime="text/csv"

        )



        if st.button("Clear Multimodal History"):

            st.session_state.prediction_history = []

            st.rerun()

    else:

        st.info("No multimodal predictions yet.")



with history_tab2:

    history = st.session_state.english_history



    if history:

        st.write(f"Total English analyses: **{len(history)}**")



        history_df = pd.DataFrame(history)



        st.dataframe(

            history_df,

            width="stretch",

            hide_index=True

        )



        st.download_button(

            label="Download English Analysis History",

            data=history_df.to_csv(index=False).encode("utf-8"),

            file_name="english_verification_history.csv",

            mime="text/csv"

        )



        if st.button("Clear English History"):

            st.session_state.english_history = []

            st.rerun()

    else:

        st.info("No English text analyses yet.")





# ============================================================
# FOOTER
# ============================================================
st.divider()



st.caption(

    "Deep Learning Course Project | "

    "Multimodal Fake News Detection and English Evidence Verification"

)
