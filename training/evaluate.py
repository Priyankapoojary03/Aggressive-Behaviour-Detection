"""Evaluate a saved model against a separate labeled CSV."""
import argparse
import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from app.text_utils import normalize_text

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="CSV with text,label columns")
    parser.add_argument("--model", default="models/classifier.joblib")
    args = parser.parse_args()
    df = pd.read_csv(args.data).dropna(subset=["text", "label"])
    x = df["text"].astype(str).map(normalize_text)
    y = df["label"].astype(str).str.strip().str.lower()
    model = joblib.load(args.model)
    pred = model.predict(x)
    print("Confusion matrix (labels: aggressive, non_aggressive):")
    print(confusion_matrix(y, pred, labels=["aggressive", "non_aggressive"]))
    print(classification_report(y, pred, labels=["aggressive", "non_aggressive"],
                                zero_division=0))
if __name__ == "__main__":
    main()
