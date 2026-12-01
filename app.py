import os
import pandas as pd
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_pipeline import (
    NUM_COLS,
    SELECTED_FEATURES,
    MODEL_CHOICES,
    clean_data,
    load_data,
    load_model,
    retrain,
    transform_data,
)

MODEL_PATH = os.getenv("MODEL_PATH", "model.joblib")
DATA_PATH = os.getenv("DATA_PATH", "adult.data.csv")

app = FastAPI(title="Adult Census Income API", version="1.0")

# Chargement du modèle au démarrage
model = load_model(MODEL_PATH)

# Recalcul du scaler (le même que celui de l'entraînement)
_, scaler = transform_data(clean_data(load_data(DATA_PATH)))
SCALE_IDX = {col: i for i, col in enumerate(NUM_COLS)}


class Features(BaseModel):
    age: int = Field(..., ge=17, le=100, examples=[39])
    education_num: int = Field(..., ge=1, le=16, examples=[13])
    hours_per_week: int = Field(..., ge=1, le=99, examples=[40])


class RetrainRequest(BaseModel):
    model_type: str = Field("xgboost", examples=["forest"])
    params: Optional[dict] = Field(None, examples=[{"n_estimators": 300, "max_depth": 6}])


def scale(col, value):
    """Normalise une valeur comme le StandardScaler de l'entraînement."""
    i = SCALE_IDX[col]
    return (value - scaler.mean_[i]) / scaler.scale_[i]


@app.get("/")
def home():
    return {"message": "API opérationnelle. Voir /docs"}


@app.post("/predict")
def predict(features: Features):
    """Prédit si le revenu est > 50K (1) ou <= 50K (0)."""
    try:
        row = pd.DataFrame(
            [[scale(col, getattr(features, col)) for col in SELECTED_FEATURES]],
            columns=SELECTED_FEATURES,
        )
        proba = float(model.predict_proba(row)[0][1])
        return {"prediction": int(proba >= 0.5), "probability": round(proba, 3)}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erreur de prédiction : {exc}")


@app.post("/retrain")
def retrain_endpoint(req: RetrainRequest):
    """Réentraîne le modèle avec de nouveaux hyperparamètres."""
    global model
    if req.model_type not in MODEL_CHOICES:
        raise HTTPException(status_code=400, detail=f"Modèle inconnu. Choix : {MODEL_CHOICES}")
    try:
        model, metrics = retrain(DATA_PATH, req.model_type, req.params, MODEL_PATH)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Erreur de réentraînement : {exc}")
    return {"message": "Modèle réentraîné", "model_type": req.model_type, "metrics": metrics}
