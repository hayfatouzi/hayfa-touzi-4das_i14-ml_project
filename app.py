import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from model_pipeline import load_model, predict

MODEL_PATH = "model.joblib"
SCALER_PATH = "scaler.joblib"

app = FastAPI(title="Customer Churn API")

# Chargement du modèle et du scaler au démarrage
model = load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)


# Schéma de validation des données
class CustomerFeatures(BaseModel):
    CreditScore: int = Field(ge=0)
    Gender: int = Field(ge=0, le=1)
    Age: int = Field(gt=0)
    Tenure: int = Field(ge=0)
    Balance: float = Field(ge=0)
    NumOfProducts: int = Field(ge=1)
    HasCrCard: int = Field(ge=0, le=1)
    IsActiveMember: int = Field(ge=0, le=1)
    EstimatedSalary: float = Field(ge=0)


# Route de prédiction
@app.post("/predict")
def predict_churn(features: CustomerFeatures):
    try:
        # Respecter l'ordre des features
        data = pd.DataFrame(
            [features.model_dump()],
            columns=scaler.feature_names_in_,
        )

        # Normalisation avec le scaler sauvegardé
        data_scaled = scaler.transform(data)

        # Appel de la fonction ML existante
        prediction = predict(data_scaled, model=model)

        # Retourner la prédiction au format JSON
        return {"prediction": int(prediction[0])}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
    }
