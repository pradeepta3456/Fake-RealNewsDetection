"""
preprocess.py
-------------
Handles all data loading, cleaning, and feature extraction
for the Fake News Detection project.
"""

import re
import os
import pickle
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split


# ── Text Cleaning ──────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """
    Lowercase, strip URLs, HTML tags, punctuation, and extra whitespace.
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)          # remove URLs
    text = re.sub(r"<.*?>", "", text)                    # strip HTML tags
    text = re.sub(r"[^a-z\s]", "", text)                 # keep letters only
    text = re.sub(r"\s+", " ", text).strip()             # collapse whitespace
    return text


# ── Dataset Loading ────────────────────────────────────────────────────────────

def load_dataset(data_dir: str = "data") -> pd.DataFrame:
    """
    Loads True.csv and Fake.csv from data_dir, adds binary label,
    and returns a shuffled combined DataFrame.

    Label: 1 = Real News, 0 = Fake News
    """
    true_path = os.path.join(data_dir, "True.csv")
    fake_path = os.path.join(data_dir, "Fake.csv")

    if not os.path.exists(true_path) or not os.path.exists(fake_path):
        raise FileNotFoundError(
            f"Could not find True.csv or Fake.csv in '{data_dir}'.\n"
            "Please download the dataset from:\n"
            "https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset\n"
            "and place True.csv and Fake.csv inside the 'data/' folder."
        )

    df_true = pd.read_csv(true_path)
    df_fake = pd.read_csv(fake_path)

    df_true["label"] = 1   # Real
    df_fake["label"] = 0   # Fake

    df = pd.concat([df_true, df_fake], ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle
    return df


# ── Preprocessing Pipeline ─────────────────────────────────────────────────────

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Applies cleaning and feature engineering:
    - Combines title + text
    - Removes nulls
    - Applies clean_text()
    - Drops short articles (< 50 chars)
    """
    # Combine title and article body
    df = df.copy()
    df["title"]   = df["title"].fillna("")
    df["text"]    = df["text"].fillna("")
    df["content"] = df["title"] + " " + df["text"]

    # Clean
    df["content"] = df["content"].apply(clean_text)

    # Drop near-empty rows
    df = df[df["content"].str.len() > 50].reset_index(drop=True)

    print(f"[Preprocess] Dataset size after cleaning: {len(df):,} articles")
    print(f"[Preprocess] Label distribution:\n{df['label'].value_counts().to_string()}")

    return df[["content", "label", "subject", "date"]] \
        if "subject" in df.columns else df[["content", "label"]]


# ── TF-IDF Vectorisation ────────────────────────────────────────────────────────

def build_tfidf(
    X_train: pd.Series,
    max_features: int = 50_000,
    ngram_range: tuple = (1, 2),
) -> TfidfVectorizer:
    """
    Fits and returns a TF-IDF vectorizer on training data.
    Uses unigrams + bigrams, sublinear TF scaling, and stop-word removal.
    """
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        sublinear_tf=True,
        stop_words="english",
        min_df=2,
    )
    vectorizer.fit(X_train)
    return vectorizer


# ── Train/Test Split ────────────────────────────────────────────────────────────

def split_data(df: pd.DataFrame, test_size: float = 0.20):
    """
    Splits into train/test, returns X_train, X_test, y_train, y_test.
    Stratified split to maintain class balance.
    """
    X = df["content"]
    y = df["label"]
    return train_test_split(X, y, test_size=test_size,
                            random_state=42, stratify=y)


# ── Persistence Helpers ─────────────────────────────────────────────────────────

def save_vectorizer(vectorizer: TfidfVectorizer,
                    path: str = "saved_models/tfidf.pkl") -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(vectorizer, f)
    print(f"[Save] Vectorizer saved → {path}")


def load_vectorizer(path: str = "saved_models/tfidf.pkl") -> TfidfVectorizer:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Vectorizer not found at {path}. Run train.py first.")
    with open(path, "rb") as f:
        return pickle.load(f)
