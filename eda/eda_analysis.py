import pandas as pd
import matplotlib.pyplot as plt

# =================================================
# 1. Data Ingestion (Load Dataset)
# =================================================
print("📥 Loading dataset...")
df = pd.read_csv("data/analyzed_twitter_data.csv")

# =================================================
# 2. Data Understanding
# =================================================
print("\n📊 Dataset Shape (Rows, Columns):")
print(df.shape)

print("\n📋 Column Names:")
print(df.columns)

print("\n🧾 First 5 Rows:")
print(df.head())

# =================================================
# 3. Missing Value Analysis
# =================================================
print("\n❓ Missing Values in Each Column:")
print(df.isnull().sum())

# =================================================
# 4. Sentiment Distribution (EDA)
# =================================================
print("\n📈 Sentiment Distribution:")
print(df["sentiment"].value_counts())

plt.figure(figsize=(6, 4))
df["sentiment"].value_counts().plot(
    kind="bar",
    title="Sentiment Distribution",
    xlabel="Sentiment",
    ylabel="Count",
    color=["green", "red", "gray"]
)
plt.tight_layout()
plt.show()

# =================================================
# 5. Text Length Analysis
# =================================================
df["text_length"] = df["text"].apply(len)

print("\n📏 Text Length Statistics:")
print(df["text_length"].describe())

plt.figure(figsize=(6, 4))
df["text_length"].plot(
    kind="hist",
    bins=30,
    title="Tweet Text Length Distribution"
)
plt.xlabel("Text Length")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# =================================================
# 6. Sentiment-wise Text Length Analysis
# =================================================
print("\n📊 Average Text Length by Sentiment:")
print(df.groupby("sentiment")["text_length"].mean())

# =================================================
# EDA Completed
# =================================================
print("\n✅ Exploratory Data Analysis Completed Successfully")
