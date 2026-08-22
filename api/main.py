"""
api/main.py
===========

API con FastAPI que expone el modelo de churn prediction. Pensada para
simular cómo un equipo de CRM/retención consultaría el riesgo de churn de
un cliente en tiempo real (por ejemplo, antes de decidir si ofrecerle una
promoción de retención).

Endpoints:
    GET  /health   -> chequeo de salud del servicio.
    POST /predict  -> recibe los datos de un cliente y devuelve la
                       probabilidad de churn.

Correr localmente:
    uvicorn api.main:app --reload

Documentación interactiva (Swagger UI) autogenerada por FastAPI:
    http://127.0.0.1:8000/docs
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, Dict, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.predict import load_model, predict_churn

# El modelo se carga UNA sola vez al arrancar el proceso (no en cada
# request) y se guarda en este diccionario mutable. Cargar un modelo de
# ~300 árboles desde disco en cada request sería lento e innecesario: el
# artifact no cambia entre requests.
_model_artifact: Dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Hook de startup/shutdown de FastAPI (reemplaza al `@app.on_event`
    clásico, que está deprecado desde FastAPI >= 0.109)."""
    _model_artifact["value"] = load_model()
    yield
    _model_artifact.clear()


app = FastAPI(
    title="Churn Prediction API",
    description="Predice la probabilidad de que un cliente se dé de baja (churn).",
    version="1.0.0",
    lifespan=lifespan,
)


# --- Esquema de entrada -----------------------------------------------
#
# Se usa `Literal` (en vez de `str` libre) en todos los campos
# categóricos: además de validar el TIPO, valida que el VALOR sea
# exactamente uno de los que el modelo conoce de entrenamiento. Un typo
# como "yes" en minúscula o "Fiber Optic" con mayúscula distinta se
# rechaza con un 422 claro, en vez de silenciosamente producir una
# predicción sin sentido (con align_features esas columnas quedarían en
# 0, como si el cliente no tuviera ese servicio).
class CustomerData(BaseModel):
    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1] = Field(..., description="1 si es adulto mayor, 0 si no")
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    tenure: int = Field(..., ge=0, le=100, description="Meses de antigüedad como cliente")
    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    OnlineBackup: Literal["Yes", "No", "No internet service"]
    DeviceProtection: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(..., ge=0, description="Cargo mensual en USD")
    TotalCharges: float = Field(..., ge=0, description="Cargo total acumulado en USD")

    model_config = {
        "json_schema_extra": {
            "example": {
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 5,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 85.0,
                "TotalCharges": 425.0,
            }
        }
    }


class PredictionResponse(BaseModel):
    churn_prediction: Literal["Yes", "No"]
    churn_probability: float = Field(..., ge=0, le=1, description="Probabilidad de churn (0 a 1)")


@app.get("/health")
def health() -> Dict[str, str]:
    """Chequeo simple de que el servicio está levantado y el modelo cargado."""
    status = "ok" if "value" in _model_artifact else "model not loaded"
    return {"status": status}


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerData) -> PredictionResponse:
    """Recibe los datos de un cliente y devuelve la probabilidad de churn.

    FastAPI + Pydantic validan automáticamente el body del request contra
    `CustomerData` antes de que este código se ejecute: si falta un campo,
    tiene el tipo equivocado, o un valor categórico no reconocido, la API
    responde 422 con el detalle del error sin llegar a invocar el modelo.
    """
    if "value" not in _model_artifact:
        # No debería pasar en un arranque normal (lifespan ya cargó el
        # modelo), pero se deja como resguardo explícito.
        raise HTTPException(status_code=503, detail="El modelo todavía no está cargado.")

    result = predict_churn(customer.model_dump(), artifact=_model_artifact["value"])
    return PredictionResponse(**result)
