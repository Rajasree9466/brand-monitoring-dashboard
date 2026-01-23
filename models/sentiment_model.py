import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report


def run_sentiment_analysis():
    print("📥 Loading dataset...")

    # -------------------------------------------------
    # 1. Data Ingestion
    # -------------------------------------------------
    df = pd.read_csv("data/twitter_data.csv")

    # Safety check
    required_columns = {"text", "sentiment"}
    if not required_columns.issubset(df.columns):
        raise ValueError("Dataset must contain 'text' and 'sentiment' columns")

    print(f"✅ Dataset loaded with {len(df)} records")

    # -------------------------------------------------
    # 2. Data Understanding
    # -------------------------------------------------
    X = df["text"].astype(str)
    y = df["sentiment"]

    # -------------------------------------------------
    # 3. Train-Test Split
    # -------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("🔀 Train-Test split completed")

    # -------------------------------------------------
    # 4. Feature Engineering (TF-IDF)
    # -------------------------------------------------
    vectorizer = TfidfVectorizer(
        max_features=5000,
        stop_words="english",
        ngram_range=(1, 2)
    )

    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    print("⚙️ TF-IDF feature extraction completed")

    # -------------------------------------------------
    # 5. Model Training (Naive Bayes)
    # -------------------------------------------------
    model = MultinomialNB()
    model.fit(X_train_vec, y_train)

    print("🤖 Naive Bayes model trained")

    # -------------------------------------------------
    # 6. Model Evaluation
    # -------------------------------------------------
    y_pred = model.predict(X_test_vec)

    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n✅ Model Accuracy: {accuracy * 100:.2f}%")

    print("\n📊 Classification Report:")
    print(classification_report(y_test, y_pred))

    # -------------------------------------------------
    # 7. Save Model & Vectorizer
    # -------------------------------------------------
    with open("models/naive_bayes_model.pkl", "wb") as f:
        pickle.dump(model, f)

    with open("models/tfidf_vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)

    print("💾 Model and vectorizer saved successfully")

    # -------------------------------------------------
    # 8. Predict Sentiment for Full Dataset
    # -------------------------------------------------
    df["predicted_sentiment"] = model.predict(
        vectorizer.transform(X)
    )

    # -------------------------------------------------
    # 9. Save Analyzed Dataset
    # -------------------------------------------------
    df.to_csv("data/analyzed_twitter_data.csv", index=False)
    print("📁 analyzed_twitter_data.csv created with full dataset")


if __name__ == "__main__":
    run_sentiment_analysis()
