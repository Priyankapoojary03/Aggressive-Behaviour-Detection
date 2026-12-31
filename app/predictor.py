"""Loads the locally trained scikit-learn pipeline."""
from pathlib import Path
import joblib
from app.text_utils import normalize_text

MODEL_PATH = Path("models/classifier.joblib")

class ModelNotReady(RuntimeError):
    pass

def predict(text: str, threshold: float = 0.5) -> dict:
    if not MODEL_PATH.exists():
        raise ModelNotReady("Model not found. Train it first using training.train.")
    model = joblib.load(MODEL_PATH)
    cleaned = normalize_text(text)
    probabilities = model.predict_proba([cleaned])[0]
    classes = list(model.classes_)
    if "aggressive" not in classes:
        raise ModelNotReady("The trained model does not contain the 'aggressive' class.")
    score = float(probabilities[classes.index("aggressive")])
    return {
        "label": "aggressive" if score >= threshold else "non_aggressive",
        "aggressive_probability": score,
        "threshold": threshold,
        "review_recommended": score >= threshold,
        "disclaimer": "Automated estimate only. A human must review context before taking action."
    }
