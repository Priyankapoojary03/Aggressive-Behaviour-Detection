"""Train TF-IDF + Logistic Regression from a CSV with text,label columns."""
import argparse
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from app.text_utils import normalize_text

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/train.csv")
    parser.add_argument("--output", default="models")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    df = pd.read_csv(args.data)
    if not {"text", "label"}.issubset(df.columns):
        raise ValueError("CSV must contain text and label columns.")
    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str).map(normalize_text)
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    allowed = {"aggressive", "non_aggressive"}
    if set(df["label"].unique()) != allowed:
        raise ValueError("Dataset must contain both labels: aggressive and non_aggressive.")
    if df["label"].value_counts().min() < 2:
        raise ValueError("Need at least two samples in each class.")
    x_train, x_val, y_train, y_val = train_test_split(
        df["text"], df["label"], test_size=args.test_size,
        random_state=args.seed, stratify=df["label"])
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), max_features=50000,
                                 sublinear_tf=True, min_df=1)),
        ("char", TfidfVectorizer(analyzer="char", ngram_range=(3, 5),
                                 max_features=50000, sublinear_tf=True, min_df=1))
    ])
    model = Pipeline([("features", features),
                      ("classifier", LogisticRegression(max_iter=1000,
                                                        class_weight="balanced",
                                                        random_state=args.seed))])
    model.fit(x_train, y_train)
    print(classification_report(y_val, model.predict(x_val), zero_division=0))
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "classifier.joblib")
    metadata = {"model": "TF-IDF word+character ngrams + LogisticRegression",
                "seed": args.seed, "validation_size": args.test_size,
                "training_rows": len(x_train), "validation_rows": len(x_val),
                "classes": sorted(allowed)}
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved model to {out / 'classifier.joblib'}")

if __name__ == "__main__":
    main()
