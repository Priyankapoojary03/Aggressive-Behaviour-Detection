# Aggressive Behaviour Detection in Social Media Posts

A reproducible NLP project for identifying potentially aggressive or harmful language in social-media text. It provides a FastAPI inference service, a small browser UI, and a training/evaluation pipeline.

> **Research/demo tool only.** Predictions are probabilistic text classifications, not proof of intent or a person's character. Do not use this project for automated punishment, moderation decisions without human review, or profiling individuals.

## Features
- Text preprocessing with Unicode normalization and conservative whitespace cleanup.
- TF-IDF word and character n-gram features with a Logistic Regression classifier.
- Training, stratified evaluation, confusion matrix, and classification report.
- FastAPI endpoint with input validation and health/model status.
- Simple responsive web interface.
- Model artifacts are generated locally from a dataset; no fabricated pretrained weights or accuracy claims are included.

## Project structure
```
app/
  __init__.py
  main.py
  schemas.py
  text_utils.py
  predictor.py
training/
  train.py
  evaluate.py
web/
  index.html
  styles.css
  app.js
data/
  README.md
models/                 # generated locally; not committed
tests/
  test_text_utils.py
requirements.txt
.gitignore
```

## 1. Setup
Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## 2. Prepare your dataset
Create `data/train.csv` with exactly these columns:

| text | label |
|---|---|
| example post text | non_aggressive |
| another example | aggressive |

Use labels `aggressive` and `non_aggressive`. The examples above are schema illustrations, not training data. Use a dataset you are licensed and permitted to use. Review annotation guidelines, class balance, language coverage, duplicates, and personal information before training.

## 3. Train and evaluate
```bash
python -m training.train --data data/train.csv --output models
python -m training.evaluate --data data/train.csv --model models/classifier.joblib
```
The evaluation command shown above evaluates on the supplied CSV. For a meaningful estimate of generalization, use a separate held-out test CSV:
```bash
python -m training.evaluate --data data/test.csv --model models/classifier.joblib
```
Keep train/test splits separated by author or time where possible to reduce leakage. Do not report training-set scores as test performance.

## 4. Run the API and UI
```bash
uvicorn app.main:app --reload
```
Open http://127.0.0.1:8000 for the UI and http://127.0.0.1:8000/docs for API documentation.

### API
- `GET /api/health` — service and model status.
- `POST /api/predict` — classify one text.

Example:
```bash
curl -X POST http://127.0.0.1:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"This is an example post"}'
```

## Responsible-use and limitations
- Aggression is context-dependent: sarcasm, quotation, reclaimed language, dialect, and conversation context can be misclassified.
- A text-only model cannot infer intent, target, or real-world threat reliably.
- Dataset bias and label disagreement can cause uneven error rates across groups and dialects.
- Keep a human reviewer in the loop; provide an appeal/correction process in any deployment.
- Avoid storing submitted text unless necessary and consented to. This demo does not persist requests.
- Tune the decision threshold on validation data for the intended use; the default is 0.50.
- This baseline is TF-IDF + Logistic Regression. Transformer and Word2Vec experiments can be added as separately evaluated comparisons; they are not represented as already trained here.

## Reproducibility
Record dataset source/version, license, preprocessing, split strategy, random seed, package versions, class distribution, threshold, and metrics with each experiment. Never claim a metric unless it is produced by an independent evaluation run.

## License
Add a license only after choosing terms appropriate for your dataset and project.
