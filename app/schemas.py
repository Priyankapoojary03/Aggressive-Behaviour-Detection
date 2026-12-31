from pydantic import BaseModel, Field

class PredictRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000, description="Social-media post text")

class PredictResponse(BaseModel):
    label: str
    aggressive_probability: float
    threshold: float
    review_recommended: bool
    disclaimer: str
