import streamlit as st
import pandas as pd
import time
import plotly.express as px
import pickle
import os

# =================================================
# Load Naive Bayes Model & TF-IDF Vectorizer
# =================================================
MODEL_PATH = "models/naive_bayes_model.pkl"
VECTORIZER_PATH = "models/tfidf_vectorizer.pkl"

if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
    st.error("❌ Model or vectorizer not found. Please train the model first.")
    st.stop()

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

with open(VECTORIZER_PATH, "rb") as f:
    vectorizer = pickle.load(f)

# =================================================
# Page Configuration
# =================================================
st.set_page_config(
    page_title="Real-Time Social Media Analytics for Brand Monitoring",
    layout="wide"
)

# =================================================
# Dashboard Title
# =================================================
st.title("📊 Real-Time Social Media Analytics for Brand Monitoring")

# =================================================
# 🟢 Manual Sentiment Analysis (HYBRID)
# =================================================
st.markdown("---")
st.subheader("📝 Manual Sentiment Analysis")

user_text = st.text_area(
    "Enter text to analyze sentiment:",
    placeholder="Type a sentence about the brand..."
)

if st.button("Analyze Sentiment"):
    if user_text.strip() == "":
        st.warning("Please enter some text.")
    else:
        text_lower = user_text.lower()

        # 🔹 Rule-based mixed sentiment detection
        contrast_words = [" but ","not","however ", " although ", " though "]

        if any(word in text_lower for word in contrast_words):
            st.info("⚪ Sentiment: Neutral (Mixed Opinion Detected)")
        else:
            text_vec = vectorizer.transform([user_text])
            prediction = model.predict(text_vec)[0]

            if prediction == "Positive":
                st.success("✅ Sentiment: Positive")
            elif prediction == "Negative":
                st.error("❌ Sentiment: Negative")
            else:
                st.info("⚪ Sentiment: Neutral")

# =================================================
# 🔴 Live Streaming Section
# =================================================
st.markdown("---")
st.info("🔴 Live data is streaming...")

DATA_PATH = "data/live_stream.csv"
placeholder = st.empty()

# =================================================
# Live Data Loop
# =================================================
while True:
    try:
        df = pd.read_csv(DATA_PATH)

        with placeholder.container():
            st.subheader("📥 Live Incoming Data")
            st.dataframe(df.tail(10))

            sentiment_counts = df["sentiment"].value_counts().reset_index()
            sentiment_counts.columns = ["Sentiment", "Count"]

            fig = px.bar(
                sentiment_counts,
                x="Sentiment",
                y="Count",
                color="Sentiment",
                title="Live Sentiment Distribution",
                text="Count"
            )

            st.plotly_chart(fig, use_container_width=True)

            negative_count = sentiment_counts[
                sentiment_counts["Sentiment"] == "Negative"
            ]["Count"].sum()

            if negative_count > 500:
                st.error("🚨 ALERT: High negative sentiment detected!")

        time.sleep(5)

    except Exception:
        st.warning("Waiting for live data...")
        time.sleep(3)
