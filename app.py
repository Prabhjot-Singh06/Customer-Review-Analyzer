import streamlit as st
import pandas as pd
import re
import matplotlib.pyplot as plt
from pathlib import Path
from transformers import pipeline

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AI Customer Review Analyzer",
    page_icon="📊",
    layout="wide"
)

# =====================================================
# 2. LOAD TRAINED MODEL
# =====================================================

# Uses the local "sentiment_roberta" folder if present, otherwise Hugging Face
LOCAL_DIR = Path(__file__).parent / "sentiment_roberta"
HF_REPO = "YOUR_USERNAME/sentiment-roberta"  # change to your repo


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    source = str(LOCAL_DIR) if LOCAL_DIR.exists() else HF_REPO
    return pipeline("sentiment-analysis", model=source, tokenizer=source)


model = load_model()

# =====================================================
# 3. TEXT PREPROCESSING
# =====================================================

def preprocess_text(text):

    # Keep case and punctuation: the model was trained on raw text
    text = re.sub(r"http\S+|www\S+|<.*?>", " ", str(text))

    return re.sub(r"\s+", " ", text).strip()


# =====================================================
# 4. SENTIMENT PREDICTION
# =====================================================

def predict_many(reviews):

    cleaned = [preprocess_text(r) for r in reviews]

    results = model(cleaned, truncation=True, max_length=256, batch_size=16)

    return [r["label"].capitalize() for r in results]


def predict_sentiment(review):

    return predict_many([review])[0]


# =====================================================
# 5. ASPECT DEFINITIONS
# =====================================================

ASPECTS = {

    "Product Quality": [
        "quality", "material", "build",
        "durability", "durable", "defective"
    ],

    "Price": [
        "price", "cost", "expensive",
        "cheap", "affordable", "value"
    ],

    "Delivery": [
        "delivery", "shipping", "courier",
        "late", "delivered", "shipment"
    ],

    "Customer Service": [
        "service", "support", "staff",
        "customer care", "refund", "response"
    ],

    "Packaging": [
        "packaging", "package", "box",
        "wrapped", "damaged"
    ],

    "Product Performance": [
        "performance", "battery", "speed",
        "working", "function", "features"
    ]
}


# =====================================================
# 6. ASPECT-BASED SENTIMENT ANALYSIS
# =====================================================

def analyze_aspects(review):

    sentences = re.split(r'(?<=[.!?])\s+', str(review))

    results = []

    for sentence in sentences:

        sentence = sentence.strip()

        if not sentence:
            continue

        sentence_lower = sentence.lower()

        for aspect, keywords in ASPECTS.items():

            matched_keywords = [
                keyword for keyword in keywords
                if re.search(
                    r"\b" + re.escape(keyword) + r"\b",
                    sentence_lower
                )
            ]

            if matched_keywords:

                sentiment = predict_sentiment(sentence)

                results.append({

                    "Aspect": aspect,

                    "Matched Keyword": ", ".join(
                        matched_keywords
                    ),

                    "Review Sentence": sentence,

                    "Predicted Sentiment": sentiment

                })

    return pd.DataFrame(results)


# =====================================================
# 7. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.title("📊 Review Analyzer")

st.sidebar.write(
    "AI-Powered Customer Feedback Analysis"
)

page = st.sidebar.radio(

    "Navigation",

    [
        "Dashboard",
        "Analyze Single Review",
        "Bulk Review Analysis",
        "Aspect-Based Analysis"
    ]

)


# =====================================================
# 8. DASHBOARD
# =====================================================

if page == "Dashboard":

    st.title("📊 AI-Powered Customer Review Analyzer")

    st.write(
        "Understand customer opinions using "
        "Machine Learning and Natural Language Processing."
    )

    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    col1.metric("ML Model", "Trained")

    col2.metric("Analysis Type", "Sentiment")

    col3.metric("Advanced Feature", "ABSA")

    st.markdown("---")

    st.subheader("🚀 Application Features")

    col1, col2 = st.columns(2)

    with col1:

        st.info("""
        **Single Review Analysis**

        Enter an individual customer review
        and predict its sentiment.
        """)

        st.info("""
        **Bulk Review Analysis**

        Upload a CSV file and analyse
        multiple customer reviews.
        """)

    with col2:

        st.info("""
        **Aspect-Based Analysis**

        Identify customer opinions about
        quality, price, delivery and service.
        """)

        st.info("""
        **Visual Analytics**

        Understand customer sentiment
        through interactive charts.
        """)

    st.markdown("---")

    st.subheader("⚙️ How the System Works")

    st.write("""
    1. Customer reviews are provided as input.
    2. Text preprocessing cleans the reviews.
    3. A tokenizer converts text into tokens.
    4. A fine-tuned RoBERTa model predicts sentiment.
    5. Aspect analysis identifies specific feedback areas.
    6. Results are presented through tables and charts.
    """)

    st.caption(
        "Technologies: Python | NLP | RoBERTa | "
        "Transformers | Streamlit"
    )


# =====================================================
# 9. SINGLE REVIEW ANALYSIS
# =====================================================

elif page == "Analyze Single Review":

    st.title("📝 Single Customer Review Analysis")

    st.write(
        "Enter a customer review to predict its sentiment."
    )

    review = st.text_area(

        "Customer Review",

        placeholder=(
            "Example: The product quality is excellent "
            "and I love it."
        ),

        height=150

    )

    if st.button("Analyze Review"):

        if review.strip():

            sentiment = predict_sentiment(review)

            st.subheader("Analysis Result")

            if sentiment.lower() == "positive":

                st.success("😊 Positive Sentiment")

            elif sentiment.lower() == "negative":

                st.error("😞 Negative Sentiment")

            elif sentiment.lower() == "neutral":

                st.info("😐 Neutral Sentiment")

            else:

                st.info(f"Predicted Sentiment: {sentiment}")

            st.write(
                "**Predicted Sentiment:**",
                sentiment
            )

        else:

            st.warning("Please enter a customer review.")


# =====================================================
# 10. BULK REVIEW ANALYSIS
# =====================================================

elif page == "Bulk Review Analysis":

    st.title("📁 Bulk Customer Review Analysis")

    st.write(
        "Upload a CSV file containing multiple customer reviews."
    )

    uploaded_file = st.file_uploader(

        "Upload Customer Review Dataset",

        type=["csv"]

    )

    if uploaded_file:

        try:

            data = pd.read_csv(uploaded_file)

            if data.empty:

                st.error("The uploaded CSV is empty.")

            else:

                st.subheader("Uploaded Dataset")

                st.write("Dataset Shape:", data.shape)

                st.dataframe(
                    data.head(),
                    width="stretch"
                )

                review_column = st.selectbox(

                    "Select Review Column",

                    data.columns

                )

                if st.button("Analyze All Reviews"):

                    data = data.dropna(
                        subset=[review_column]
                    ).copy()

                    data[review_column] = (
                        data[review_column].astype(str)
                    )

                    with st.spinner("Analyzing reviews..."):
                        data["Predicted Sentiment"] = predict_many(
                            data[review_column].tolist()
                        )

                    st.success("Analysis completed!")

                    st.subheader("Prediction Results")

                    st.dataframe(
                        data,
                        width="stretch"
                    )

                    counts = data[
                        "Predicted Sentiment"
                    ].value_counts()

                    # Metrics

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Total Reviews",
                        len(data)
                    )

                    col2.metric(
                        "Positive Reviews",
                        counts.get("Positive", 0)
                    )

                    col3.metric(
                        "Negative Reviews",
                        counts.get("Negative", 0)
                    )

                    # Chart

                    st.subheader("Sentiment Distribution")

                    fig, ax = plt.subplots(figsize=(8, 5))

                    counts.plot(
                        kind="bar",
                        ax=ax
                    )

                    ax.set_xlabel("Sentiment")

                    ax.set_ylabel("Number of Reviews")

                    ax.set_title(
                        "Customer Sentiment Distribution"
                    )

                    st.pyplot(fig)

                    # Download

                    csv = data.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(

                        "⬇️ Download Analysis Report",

                        data=csv,

                        file_name="customer_review_analysis.csv",

                        mime="text/csv"

                    )

        except Exception as e:

            st.error(f"Error processing CSV: {e}")


# =====================================================
# 11. ASPECT-BASED SENTIMENT ANALYSIS
# =====================================================

elif page == "Aspect-Based Analysis":

    st.title("🔍 Aspect-Based Sentiment Analysis")

    st.write(
        "Discover what customers think about "
        "different aspects of a product or service."
    )

    st.info(
        "Analyse feedback about Product Quality, Price, "
        "Delivery, Customer Service, Packaging and Performance."
    )

    review = st.text_area(

        "Enter Detailed Customer Review",

        placeholder=(
            "The product quality is excellent. "
            "However, delivery was very slow. "
            "Customer service was disappointing."
        ),

        height=180

    )

    if st.button("Analyze Aspects"):

        if review.strip():

            results = analyze_aspects(review)

            if not results.empty:

                st.success("Aspect analysis completed!")

                st.subheader("Aspect Analysis Results")

                st.dataframe(
                    results,
                    width="stretch"
                )

                # Aspect sentiment summary

                st.subheader("Aspect Sentiment Summary")

                summary = pd.crosstab(

                    results["Aspect"],

                    results["Predicted Sentiment"]

                )

                st.dataframe(
                    summary,
                    width="stretch"
                )

                # Visualisation

                st.subheader("Aspect-Wise Sentiment Chart")

                fig, ax = plt.subplots(figsize=(10, 5))

                summary.plot(
                    kind="bar",
                    ax=ax
                )

                ax.set_xlabel("Product Aspects")

                ax.set_ylabel("Number of Predictions")

                ax.set_title(
                    "Aspect-Based Sentiment Distribution"
                )

                plt.xticks(rotation=30, ha="right")

                plt.tight_layout()

                st.pyplot(fig)

                # Download results

                csv = results.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(

                    "⬇️ Download Aspect Analysis",

                    data=csv,

                    file_name="aspect_sentiment_analysis.csv",

                    mime="text/csv"

                )

            else:

                st.warning(
                    "No recognised aspects were found. "
                    "Try mentioning quality, price, delivery, "
                    "service, packaging or performance."
                )

        else:

            st.warning("Please enter a customer review.")


# =====================================================
# 12. FOOTER
# =====================================================

st.sidebar.markdown("---")

st.sidebar.caption(
    "AI Customer Review Analyzer | Built with Python and Streamlit"
)
