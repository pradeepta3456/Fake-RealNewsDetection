"""
evaluate.py
-----------
Model evaluation utilities: metrics, reports, and visualisation.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend (safe for servers)
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, f1_score, precision_score,
    recall_score, classification_report,
    confusion_matrix, roc_auc_score, roc_curve,
)


LABEL_NAMES = {0: "FAKE", 1: "REAL"}


def evaluate_model(model, X_test, y_test) -> dict:
    """
    Returns a dict of key evaluation metrics.
    """
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy":         round(accuracy_score(y_test, y_pred), 4),
        "f1_macro":         round(f1_score(y_test, y_pred, average="macro"), 4),
        "f1_weighted":      round(f1_score(y_test, y_pred, average="weighted"), 4),
        "precision_macro":  round(precision_score(y_test, y_pred, average="macro",
                                                  zero_division=0), 4),
        "recall_macro":     round(recall_score(y_test, y_pred, average="macro"), 4),
        "classification_report": classification_report(
            y_test, y_pred, target_names=["FAKE", "REAL"]
        ),
    }

    # ROC-AUC (requires predict_proba or decision_function)
    try:
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
        else:
            y_prob = model.decision_function(X_test)
        metrics["roc_auc"] = round(roc_auc_score(y_test, y_prob), 4)
    except Exception:
        metrics["roc_auc"] = "N/A"

    return metrics


def print_report(name: str, metrics: dict) -> None:
    print(f"\n  Accuracy  : {metrics['accuracy']}")
    print(f"  F1 (macro): {metrics['f1_macro']}")
    print(f"  Precision : {metrics['precision_macro']}")
    print(f"  Recall    : {metrics['recall_macro']}")
    print(f"  ROC-AUC   : {metrics.get('roc_auc', 'N/A')}")
    print(f"  Train time: {metrics.get('train_time_s', '?')}s")
    print(f"\n  Classification Report:\n{metrics['classification_report']}")


def plot_confusion_matrix(
    model, X_test, y_test,
    title: str = "Confusion Matrix",
    save_path: str = "saved_models/confusion_matrix.png",
) -> None:
    """Generate and save a heatmap confusion matrix."""
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["FAKE", "REAL"],
        yticklabels=["FAKE", "REAL"],
        ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"[Plot] Confusion matrix saved → {save_path}")
    plt.close()


def plot_roc_curve(
    models_dict: dict,
    X_test,
    y_test,
    save_path: str = "saved_models/roc_curves.png",
) -> None:
    """
    Plot ROC curves for multiple models.
    models_dict: {name: fitted_model}
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    for name, model in models_dict.items():
        try:
            if hasattr(model, "predict_proba"):
                y_prob = model.predict_proba(X_test)[:, 1]
            else:
                y_prob = model.decision_function(X_test)
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            auc = roc_auc_score(y_test, y_prob)
            ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
        except Exception:
            pass

    ax.plot([0, 1], [0, 1], "k--", label="Random")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves – All Models", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"[Plot] ROC curves saved → {save_path}")
    plt.close()


def plot_feature_importance(
    vectorizer,
    model,
    top_n: int = 20,
    save_path: str = "saved_models/feature_importance.png",
) -> None:
    """
    Plot top-N TF-IDF features by coefficient (Logistic Regression).
    """
    if not hasattr(model, "coef_"):
        print("[Skip] Feature importance only available for linear models.")
        return

    feature_names = np.array(vectorizer.get_feature_names_out())
    coefs = model.coef_[0]

    top_fake = np.argsort(coefs)[:top_n]
    top_real = np.argsort(coefs)[-top_n:][::-1]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, indices, label, color in [
        (axes[0], top_fake, "FAKE predictors", "#e74c3c"),
        (axes[1], top_real, "REAL predictors", "#2ecc71"),
    ]:
        words = feature_names[indices]
        scores = np.abs(coefs[indices])
        ax.barh(range(top_n), scores[::-1], color=color, edgecolor="black")
        ax.set_yticks(range(top_n))
        ax.set_yticklabels(words[::-1], fontsize=9)
        ax.set_title(label, fontsize=13, fontweight="bold")
        ax.set_xlabel("|Coefficient|")

    plt.suptitle("Top TF-IDF Feature Coefficients", fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"[Plot] Feature importance saved → {save_path}")
    plt.close()
