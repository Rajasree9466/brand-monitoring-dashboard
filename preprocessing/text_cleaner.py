import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer

# Download required NLTK resources (run once)
nltk.download("punkt")
nltk.download("stopwords")

# Initialize stemmer and stopwords
stemmer = PorterStemmer()
stop_words = set(stopwords.words("english"))

def clean_text(text):
    """
    Perform full text preprocessing:
    - lowercase
    - remove URLs
    - remove punctuation & numbers
    - tokenize
    - remove stopwords
    - apply stemming
    """
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)

    tokens = word_tokenize(text)
    tokens = [stemmer.stem(word) for word in tokens if word not in stop_words]

    return " ".join(tokens)

def preprocess_data():
    print("📥 Loading dataset...")
   df = pd.read_csv("streaming/data/twitter_data.csv"))

    # Remove extra spaces in sentiment labels
    df["sentiment"] = df["sentiment"].str.strip()

    # Apply text preprocessing
    df["text"] = df["text"].apply(clean_text)

    # Final sentiment label column
    df["sentiment_label"] = df["sentiment"]

    # Save processed data
    df.to_csv("streaming/data/analyzed_twitter_data.csv", index=False)

    print("✅ Preprocessing completed successfully")
    print(df[["text", "sentiment_label"]].head())

if __name__ == "__main__":
    preprocess_data()
