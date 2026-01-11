# app.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, conlist, confloat, conint
import joblib
import numpy as np
from fastapi.middleware.cors import CORSMiddleware

# Load model and features
model = joblib.load("calories_model.pkl")
FEATURES = joblib.load("model_features.pkl")  # list of feature names in order

app = FastAPI(title="Calories Prediction API")

# Allow local dev (change origins for production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # for dev only; use explicit list in prod
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Strict request schema using Pydantic
from pydantic import BaseModel, Field

class PredictRequest(BaseModel):
    Gender: int = Field(..., ge=0, le=1)
    Age: float = Field(..., ge=0)
    Height: float = Field(..., ge=0)
    Weight: float = Field(..., ge=0)
    Duration: float = Field(..., ge=0)
    Heart_Rate: float = Field(..., ge=0)
    Body_Temp: float = Field(..., ge=0)


class PredictResponse(BaseModel):
    calories: float

@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest):
    # Construct feature vector in the same order as FEATURES
    try:
        # convert to list in same order as FEATURES
        values = [getattr(payload, f) for f in FEATURES]
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid payload: {e}")

    arr = np.array([values])
    pred = model.predict(arr)
    return {"calories": float(pred[0])}
