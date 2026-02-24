"""
train.py
--------
Trains all four classifiers on the preprocessed dataset,
evaluates them, and saves the best-performing one.

Usage:
    python train.py
    python train.py --model logistic_regression
    python train.py --data_dir data --model all
"""

import argparse
import time
import numpy as np

from src.preprocess import (
    load_dataset, preprocess, split_data,
    build_tfidf, save_vectorizer,
)
from src.models import MODELS, save_model
from src.evaluate import evaluate_model, print_report, plot_confusion_matrix


def train_single(name: str, model, X_train_vec, X_test_vec, y_train, y_test):
    """Train one model and return its metrics."""
    print(f"\n{'─'*50}")
    print(f"  Training: {name.upper().replace('_', ' ')}")
    print(f"{'─'*50}")

    t0 = time.time()
    model.fit(X_train_vec, y_train)
    elapsed = time.time() - t0

    metrics = evaluate_model(model, X_test_vec, y_test)
    metrics["train_time_s"] = round(elapsed, 2)

    print_report(name, metrics)
    return model, metrics


def main(args):
    # ── 1. Load & Preprocess ──────────────────────────────────────────────────
    print("\n=== FAKE NEWS DETECTOR — TRAINING PIPELINE ===\n")
    print("[Step 1] Loading dataset …")
    df = load_dataset(args.data_dir)

    print("[Step 2] Preprocessing …")
    df = preprocess(df)

    # ── 2. Split ──────────────────────────────────────────────────────────────
    print("[Step 3] Splitting data (80% train / 20% test) …")
    X_train, X_test, y_train, y_test = split_data(df, test_size=0.20)
    print(f"         Train: {len(X_train):,}  |  Test: {len(X_test):,}")

    # ── 3. TF-IDF ─────────────────────────────────────────────────────────────
    print("[Step 4] Fitting TF-IDF vectorizer (50k features, bigrams) …")
    vectorizer = build_tfidf(X_train, max_features=50_000, ngram_range=(1, 2))
    X_train_vec = vectorizer.transform(X_train)
    X_test_vec  = vectorizer.transform(X_test)
    save_vectorizer(vectorizer)

    # ── 4. Train ──────────────────────────────────────────────────────────────
    models_to_train = (
        list(MODELS.items()) if args.model == "all"
        else [(args.model, MODELS[args.model])]
    )

    results = {}
    trained_models = {}
    for name, clf in models_to_train:
        trained_clf, metrics = train_single(
            name, clf, X_train_vec, X_test_vec, y_train, y_test
        )
        save_model(trained_clf, name)
        results[name] = metrics
        trained_models[name] = trained_clf

    # ── 5. Summary Table ──────────────────────────────────────────────────────
    print("\n\n=== SUMMARY ===")
    header = f"{'Model':<28} {'Accuracy':>10} {'F1 (macro)':>12} {'Precision':>10} {'Recall':>10} {'Time(s)':>9}"
    print(header)
    print("─" * len(header))
    best_name, best_acc = None, 0.0
    for name, m in results.items():
        acc = m["accuracy"]
        print(
            f"{name:<28} {acc:>10.4f} {m['f1_macro']:>12.4f} "
            f"{m['precision_macro']:>10.4f} {m['recall_macro']:>10.4f} "
            f"{m['train_time_s']:>9.2f}"
        )
        if acc > best_acc:
            best_acc, best_name = acc, name

    print(f"\n[Best Model] {best_name} (accuracy={best_acc:.4f})")

    # ── 6. Confusion Matrix (best model) ─────────────────────────────────────
    if args.plot:
        best_model = trained_models[best_name]
        plot_confusion_matrix(
            best_model, X_test_vec, y_test,
            title=f"Confusion Matrix – {best_name}",
        )

    print("\n[Done] All models saved to saved_models/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Fake News Detection models")
    parser.add_argument("--data_dir", default="data",
                        help="Folder containing True.csv and Fake.csv")
    parser.add_argument("--model", default="all",
                        choices=["all", "logistic_regression",
                                 "passive_aggressive", "naive_bayes",
                                 "random_forest"],
                        help="Which model(s) to train")
    parser.add_argument("--plot", action="store_true",
                        help="Show confusion matrix plot for best model")
    args = parser.parse_args()
    main(args)
