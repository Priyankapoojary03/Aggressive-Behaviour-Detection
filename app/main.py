from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from app.schemas import PredictRequest, PredictResponse
from app.predictor import predict, ModelNotReady, MODEL_PATH

app = FastAPI(title="Aggressive Behaviour Detection API", version="1.0.0",
              description="Research/demo NLP classifier. Human review is required.")
WEB_DIR = Path(__file__).resolve().parent.parent / "web"
app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

@app.get("/", include_in_schema=False)
def home():
    return FileResponse(WEB_DIR / "index.html")

@app.get("/api/health")
def health():
    return {"status": "ok", "model_ready": MODEL_PATH.exists()}

@app.post("/api/predict", response_model=PredictResponse)
def classify(payload: PredictRequest):
    if not payload.text.strip():
        raise HTTPException(status_code=422, detail="Text cannot be blank.")
    try:
        return predict(payload.text)
    except ModelNotReady as exc:
        raise HTTPException(status_code=503, detail=str(exc))
