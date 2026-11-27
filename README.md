# Real-Time Social Media Analytics for Brand Monitoring

A Python-based social media analytics project that uses Natural Language Processing (NLP) and Machine Learning to analyze Twitter data, classify sentiment, and visualize brand-related opinions through an interactive Streamlit dashboard.

## Project Overview

This project explores how social media data can be used to understand public sentiment and monitor brand reputation. It processes Twitter text data, applies sentiment classification, and presents analytical results through a dashboard.

The project also demonstrates simulated real-time data streaming to represent incoming social media posts.

## Key Features

- **Text Preprocessing:** Cleans text by removing URLs, punctuation, numbers, and stopwords, followed by tokenization and stemming.
- **Sentiment Classification:** Uses a Multinomial Naive Bayes model to classify text based on sentiment labels.
- **TF-IDF Feature Extraction:** Converts text into numerical features for machine learning.
- **Exploratory Data Analysis:** Examines sentiment distribution, missing values, and tweet length.
- **Interactive Dashboard:** Displays incoming records and sentiment distribution using Streamlit and Plotly.
- **Manual Sentiment Analysis:** Allows users to enter text and analyze its sentiment.
- **Simulated Real-Time Streaming:** Processes records one at a time with a time delay.
- **Negative Sentiment Alert:** Displays an alert when the negative sentiment count exceeds 500.

## Technologies Used

- **Programming Language:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn, Multinomial Naive Bayes
- **Natural Language Processing:** NLTK
- **Feature Extraction:** TF-IDF
- **Data Visualization:** Matplotlib, Plotly
- **Dashboard:** Streamlit
- **Model Storage:** Pickle

## Project Workflow

1. Load the Twitter dataset from a CSV file.
2. Clean and preprocess the text using NLTK.
3. Explore the dataset through exploratory data analysis.
4. Split the data into training and testing sets.
5. Extract text features using TF-IDF.
6. Train a Multinomial Naive Bayes sentiment classification model.
7. Evaluate the model using accuracy and a classification report.
8. Save the trained model and TF-IDF vectorizer.
9. Simulate incoming social media data.
10. Display sentiment information and visualizations through the dashboard.

## Project Structure

```text
brand-monitoring-dashboard/
│
├── app.py
├── requirements.txt
├── README.md
│
├── eda/
│   └── eda_analysis.py
│
├── models/
│   ├── sentiment_model.py
│   ├── naive_bayes_model.pkl
│   └── tfidf_vectorizer.pkl
│
├── preprocessing/
│   ├── text_cleaner.py
│   └── dashboards/
│       └── dashboard.py
│
└── streaming/
    ├── simulated_stream.py
    └── data/
        ├── twitter_data.csv
        ├── analyzed_twitter_data.csv
        └── live_stream.csv
```

## Learning Outcomes

- Gained practical exposure to Python-based data analysis.
- Understood text preprocessing and NLP techniques.
- Learned TF-IDF feature extraction.
- Explored machine learning model training and evaluation.
- Practiced exploratory data analysis and visualization.
- Understood how to build an interactive dashboard using Streamlit.
- Explored simulated real-time data processing.

## Project Information

- **Project Title:** Real-Time Social Media Analytics for Brand Monitoring
- **Domain:** Artificial Intelligence and Machine Learning
- **Project Type:** Final-Year Group Project
- **Data Source:** Twitter dataset

## Important Note

The project currently demonstrates simulated real-time streaming using an existing Twitter dataset. It does not establish a live connection to the Twitter API.

The repository's execution paths and application entry points may require correction before the project can be run successfully from a fresh setup.

## Author

**Rajasree**

[GitHub Profile](https://github.com/Rajasree9466)
