"""
cli.py
------
Command-Line Interface for the Fake News Detector.
Allows users to:
  1. Predict single article (paste text)
  2. Predict from a file
  3. Run a batch prediction on a CSV
  4. View model information
"""

import os
import sys
import csv
import textwrap
import argparse

from src.preprocess import clean_text, load_vectorizer
from src.models import load_model


# ── ANSI Colours ────────────────────────────────────────────────────────────────
RED    = "\033[91m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
RESET  = "\033[0m"


BANNER = f"""
{CYAN}{BOLD}
╔══════════════════════════════════════════════╗
║        FAKE NEWS DETECTOR  v1.0              ║
║   STW5000CEM — Introduction to AI            ║
║   Softwarica College / Coventry University   ║
╚══════════════════════════════════════════════╝
{RESET}"""

MENU = f"""
{BOLD}Options:{RESET}
  {CYAN}[1]{RESET} Predict from pasted text
  {CYAN}[2]{RESET} Predict from a text file
  {CYAN}[3]{RESET} Batch predict from CSV
  {CYAN}[4]{RESET} Show model info
  {CYAN}[q]{RESET} Quit
"""


def load_artifacts(model_name: str):
    """Load vectorizer + model. Returns (vectorizer, model)."""
    try:
        vectorizer = load_vectorizer()
        model      = load_model(model_name)
        return vectorizer, model
    except FileNotFoundError as e:
        print(f"{RED}[Error]{RESET} {e}")
        print("Run  python train.py  first to train and save a model.")
        sys.exit(1)


def predict_text(text: str, vectorizer, model) -> tuple:
    """
    Clean → vectorise → predict.
    Returns (label_str, confidence_pct).
    """
    cleaned  = clean_text(text)
    vec      = vectorizer.transform([cleaned])
    pred     = model.predict(vec)[0]
    label    = "REAL" if pred == 1 else "FAKE"

    conf = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(vec)[0]
        conf  = round(proba[pred] * 100, 1)
    elif hasattr(model, "decision_function"):
        score = abs(model.decision_function(vec)[0])
        conf  = round(min(score / 2 * 100, 99.9), 1)   # rough confidence

    return label, conf


def display_prediction(text: str, label: str, conf, source: str = "") -> None:
    colour = GREEN if label == "REAL" else RED
    bar    = "█" * int((conf or 50) / 5)
    snippet = textwrap.shorten(text, width=80, placeholder="…")

    print(f"\n{BOLD}{'─'*55}{RESET}")
    if source:
        print(f"  Source : {source}")
    print(f"  Article: {snippet}")
    print(f"  Verdict: {colour}{BOLD}{label}{RESET}")
    if conf:
        print(f"  Confidence: {colour}{bar}{RESET} {conf}%")
    print(f"{BOLD}{'─'*55}{RESET}\n")


# ── Modes ────────────────────────────────────────────────────────────────────────

def mode_paste(vectorizer, model) -> None:
    print(f"\n{YELLOW}Paste your article text (press Enter twice when done):{RESET}")
    lines = []
    while True:
        line = input()
        if line == "" and lines and lines[-1] == "":
            break
        lines.append(line)
    text = "\n".join(lines).strip()
    if not text:
        print(f"{RED}No text entered.{RESET}")
        return
    label, conf = predict_text(text, vectorizer, model)
    display_prediction(text, label, conf)


def mode_file(vectorizer, model) -> None:
    path = input(f"{YELLOW}Enter path to .txt file: {RESET}").strip()
    if not os.path.exists(path):
        print(f"{RED}File not found: {path}{RESET}")
        return
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    label, conf = predict_text(text, vectorizer, model)
    display_prediction(text, label, conf, source=path)


def mode_batch(vectorizer, model) -> None:
    path = input(
        f"{YELLOW}Enter path to CSV file (must have a 'text' column): {RESET}"
    ).strip()
    if not os.path.exists(path):
        print(f"{RED}File not found: {path}{RESET}")
        return

    results = []
    with open(path, newline="", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        if "text" not in (reader.fieldnames or []):
            print(f"{RED}CSV must contain a 'text' column.{RESET}")
            return
        for row in reader:
            label, conf = predict_text(row["text"], vectorizer, model)
            results.append({**row, "predicted_label": label, "confidence": conf})

    out_path = path.replace(".csv", "_predictions.csv")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    real_count = sum(1 for r in results if r["predicted_label"] == "REAL")
    fake_count = len(results) - real_count
    print(f"\n{GREEN}Batch complete!{RESET}")
    print(f"  Total articles : {len(results)}")
    print(f"  Classified REAL: {GREEN}{real_count}{RESET}")
    print(f"  Classified FAKE: {RED}{fake_count}{RESET}")
    print(f"  Output saved → {out_path}")


def mode_info(model_name: str, vectorizer, model) -> None:
    print(f"\n{BOLD}Model Information{RESET}")
    print(f"  Model name  : {model_name}")
    print(f"  Model type  : {type(model).__name__}")
    print(f"  Vocab size  : {len(vectorizer.vocabulary_):,} features")
    print(f"  Classes     : FAKE (0), REAL (1)")


# ── Main Interactive Loop ────────────────────────────────────────────────────────

def interactive_loop(model_name: str) -> None:
    print(BANNER)
    print(f"Loading model: {BOLD}{model_name}{RESET} …")
    vectorizer, model = load_artifacts(model_name)
    print(f"{GREEN}Ready!{RESET}")

    while True:
        print(MENU)
        choice = input(f"{BOLD}> {RESET}").strip().lower()

        if choice == "1":
            mode_paste(vectorizer, model)
        elif choice == "2":
            mode_file(vectorizer, model)
        elif choice == "3":
            mode_batch(vectorizer, model)
        elif choice == "4":
            mode_info(model_name, vectorizer, model)
        elif choice in ("q", "quit", "exit"):
            print(f"\n{CYAN}Goodbye!{RESET}\n")
            break
        else:
            print(f"{RED}Invalid choice. Please select 1–4 or q.{RESET}")


# ── CLI Entry Point ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Fake News Detector – CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model",
        default="logistic_regression",
        choices=["logistic_regression", "passive_aggressive",
                 "naive_bayes", "random_forest"],
        help="Which saved model to use for predictions (default: logistic_regression)",
    )
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="Predict directly from a string (non-interactive mode)",
    )
    args = parser.parse_args()

    if args.text:
        # Quick non-interactive prediction
        vectorizer, model = load_artifacts(args.model)
        label, conf = predict_text(args.text, vectorizer, model)
        display_prediction(args.text, label, conf)
    else:
        interactive_loop(args.model)


if __name__ == "__main__":
    main()
