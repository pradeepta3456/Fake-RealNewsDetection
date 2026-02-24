"""
models.py
---------
Defines and returns the AI classifiers used in this project.

Algorithms implemented:
  1. Logistic Regression       – Baseline linear classifier
  2. Passive Aggressive Classifier – Fast online learning, good for text
  3. Multinomial Naive Bayes   – Probabilistic text classifier
  4. Random Forest             – Ensemble tree-based approach
"""

import os
import pickle
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline


# ── Model Registry ──────────────────────────────────────────────────────────────

MODELS = {
    "logistic_regression": LogisticRegression(
        max_iter=1000,
        C=1.0,
        solver="lbfgs",
        multi_class="auto",
        random_state=42,
        n_jobs=-1,
    ),
    "passive_aggressive": PassiveAggressiveClassifier(
        max_iter=50,
        C=0.5,
        random_state=42,
    ),
    "naive_bayes": MultinomialNB(
        alpha=0.1,
    ),
    "random_forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1,
    ),
}


def get_model(name: str):
    """Return a fresh (unfitted) model by name."""
    name = name.lower()
    if name not in MODELS:
        raise ValueError(
            f"Unknown model '{name}'. Choose from: {list(MODELS.keys())}"
        )
    return MODELS[name]


# ── Persistence ─────────────────────────────────────────────────────────────────

def save_model(model, name: str,
               directory: str = "saved_models") -> None:
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"{name}.pkl")
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"[Save] Model saved → {path}")


def load_model(name: str, directory: str = "saved_models"):
    path = os.path.join(directory, f"{name}.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No saved model at {path}. Run train.py first."
        )
    with open(path, "rb") as f:
        model = pickle.load(f)
    print(f"[Load] Model loaded ← {path}")
    return model
