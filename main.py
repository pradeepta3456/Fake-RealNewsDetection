import sys

def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("train", "predict"):
        print("\nUsage:")
        print("  python main.py train    -- Train all models")
        print("  python main.py predict  -- Launch interactive CLI\n")
        sys.exit(0)

    command = sys.argv[1]

    if command == "train":
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("command")
        parser.add_argument("--data_dir", default="data")
        parser.add_argument("--model", default="all",
            choices=["all", "logistic_regression", "passive_aggressive",
                     "naive_bayes", "random_forest"])
        parser.add_argument("--plot", action="store_true")
        args = parser.parse_args()
        from train import main as train_main
        train_main(args)

    elif command == "predict":
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("command")
        parser.add_argument("--model", default="logistic_regression",
            choices=["logistic_regression", "passive_aggressive",
                     "naive_bayes", "random_forest"])
        parser.add_argument("--text", default=None)
        args = parser.parse_args()

        from src.preprocess import clean_text, load_vectorizer
        from src.models import load_model

        vectorizer = load_vectorizer()
        model = load_model(args.model)

        if args.text:
            cleaned = clean_text(args.text)
            vec = vectorizer.transform([cleaned])
            pred = model.predict(vec)[0]
            label = "REAL" if pred == 1 else "FAKE"
            conf = None
            if hasattr(model, "predict_proba"):
                conf = round(model.predict_proba(vec)[0][pred] * 100, 1)
            print(f"\n  Verdict    : {label}")
            if conf:
                print(f"  Confidence : {conf}%")
            print()
        else:
            from src.cli import interactive_loop
            interactive_loop(args.model)

if __name__ == "__main__":
    main()
