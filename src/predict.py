"""
predict.py
==========

Carga el artifact entrenado (modelo + scaler + columnas de features) y
expone `predict_churn`, que recibe los datos crudos de UN cliente nuevo y
devuelve la predicción de churn con su probabilidad.

Esta función es la única fuente de verdad para inferencia: tanto un uso
por línea de comandos (`python -m src.predict`) como la API
(`api/main.py`) la reusan directamente, para que nunca puedan divergir en
cómo preprocesan los datos de entrada.

Uso:
    python -m src.predict
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import pandas as pd

from src.data_processing import (
    align_features,
    clean_missing_values,
    encode_categorical_features,
    scale_features,
)

DEFAULT_MODEL_PATH = "models/churn_model.joblib"


def load_model(model_path: str = DEFAULT_MODEL_PATH) -> Dict[str, Any]:
    """Carga el artifact persistido por `train.py`.

    Parameters
    ----------
    model_path : str, default "models/churn_model.joblib"
        Ruta al archivo generado por `train.py` con `joblib.dump`.

    Returns
    -------
    Dict[str, Any]
        Diccionario con las claves "model", "scaler", "feature_columns"
        y "numeric_columns".

    Raises
    ------
    FileNotFoundError
        Si todavía no se entrenó ningún modelo.
    """
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo en '{model_path}'. Corré primero "
            "'python -m src.train' para entrenar y guardar un modelo."
        )
    return joblib.load(path)


def predict_churn(
    customer_data: Dict[str, Any],
    artifact: Optional[Dict[str, Any]] = None,
    model_path: str = DEFAULT_MODEL_PATH,
) -> Dict[str, Any]:
    """Predice si un cliente va a darse de baja (churn).

    Parameters
    ----------
    customer_data : Dict[str, Any]
        Datos crudos de UN cliente, con las mismas columnas que el
        dataset original (sin `customerID` ni `Churn`). Por ejemplo:
        `{"gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", ...}`.
    artifact : Optional[Dict[str, Any]], default None
        Artifact ya cargado con `load_model`. Pasarlo explícitamente evita
        releer el archivo de disco en cada llamada (por ejemplo, la API
        lo carga una sola vez al arrancar y lo reusa en cada request). Si
        es `None`, se carga automáticamente desde `model_path`.
    model_path : str, default "models/churn_model.joblib"
        Ruta al modelo, usada solo si no se pasa `artifact`.

    Returns
    -------
    Dict[str, Any]
        `{"churn_prediction": "Yes" | "No", "churn_probability": float}`.
        `churn_probability` es la probabilidad estimada (0 a 1) de que el
        cliente pertenezca a la clase "Churn".
    """
    if artifact is None:
        artifact = load_model(model_path)

    # Se reusan EXACTAMENTE las mismas funciones que en entrenamiento
    # (clean -> encode -> align -> scale), para garantizar que el cliente
    # nuevo se procese con la misma lógica que vio el modelo al entrenar.
    df = pd.DataFrame([customer_data])
    df = clean_missing_values(df)
    X, _ = encode_categorical_features(df, target_column="Churn")
    X = align_features(X, artifact["feature_columns"])
    X, _ = scale_features(X, artifact["numeric_columns"], scaler=artifact["scaler"])

    model = artifact["model"]
    prediction = model.predict(X)[0]
    probability = model.predict_proba(X)[0][1]  # probabilidad de la clase 1 ("Churn")

    return {
        "churn_prediction": "Yes" if prediction == 1 else "No",
        "churn_probability": float(probability),
    }


if __name__ == "__main__":
    # Ejemplo de uso manual: cliente con perfil típico de alto riesgo de
    # churn (contrato mes a mes, poca antigüedad, fibra óptica sin
    # servicios adicionales de seguridad/soporte).
    example_customer = {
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
    result = predict_churn(example_customer)
    print(f"Predicción: {result['churn_prediction']}")
    print(f"Probabilidad de churn: {result['churn_probability']:.2%}")
