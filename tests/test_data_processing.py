"""
tests/test_data_processing.py
==============================

Tests unitarios para src/data_processing.py.

Se usan DataFrames pequeños armados a mano (no el CSV real de Kaggle):
los tests deben poder correr en cualquier entorno (incluyendo CI) sin
depender de que alguien haya descargado el dataset, y deben ejecutarse en
milisegundos.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_processing import (
    align_features,
    clean_missing_values,
    encode_categorical_features,
    scale_features,
)


# --------------------------------------------------------------------
# clean_missing_values
# --------------------------------------------------------------------


def test_clean_missing_values_imputes_total_charges_for_new_customers():
    """Un cliente con tenure=0 y TotalCharges=' ' (string vacío, el caso
    real del dataset de Kaggle) debe quedar con TotalCharges = 0.0, no NaN
    ni descartado."""
    df = pd.DataFrame(
        {
            "tenure": [0, 12],
            "TotalCharges": [" ", "850.5"],
            "MonthlyCharges": [70.0, 70.0],
            "Churn": ["No", "Yes"],
        }
    )

    cleaned = clean_missing_values(df)

    assert pd.api.types.is_numeric_dtype(cleaned["TotalCharges"])
    assert cleaned.loc[cleaned["tenure"] == 0, "TotalCharges"].iloc[0] == 0.0
    assert cleaned["TotalCharges"].isna().sum() == 0
    assert len(cleaned) == 2  # no se descartó ninguna fila


def test_clean_missing_values_leaves_valid_rows_untouched():
    """Si no hay nulos ni inconsistencias, los valores no deberían cambiar."""
    df = pd.DataFrame(
        {
            "tenure": [1, 24],
            "TotalCharges": ["100.5", "2400.0"],
            "MonthlyCharges": [50.0, 100.0],
            "Churn": ["No", "No"],
        }
    )

    cleaned = clean_missing_values(df)

    assert cleaned["TotalCharges"].tolist() == [100.5, 2400.0]
    assert cleaned["MonthlyCharges"].tolist() == [50.0, 100.0]
    assert len(cleaned) == 2


def test_clean_missing_values_drops_rows_without_target():
    """Una fila sin valor de Churn no sirve ni para entrenar ni evaluar,
    y debe descartarse."""
    df = pd.DataFrame(
        {
            "tenure": [5, 10, 15],
            "TotalCharges": ["100.0", "200.0", "300.0"],
            "MonthlyCharges": [20.0, 20.0, 20.0],
            "Churn": ["Yes", None, "No"],
        }
    )

    cleaned = clean_missing_values(df)

    assert len(cleaned) == 2
    assert cleaned["Churn"].isna().sum() == 0


def test_clean_missing_values_removes_exact_duplicates():
    """Filas duplicadas exactas se eliminan para no sobre-representar un
    mismo registro en el entrenamiento."""
    df = pd.DataFrame(
        {
            "tenure": [5, 5],
            "TotalCharges": ["100.0", "100.0"],
            "MonthlyCharges": [20.0, 20.0],
            "Churn": ["Yes", "Yes"],
        }
    )

    cleaned = clean_missing_values(df)

    assert len(cleaned) == 1


# --------------------------------------------------------------------
# encode_categorical_features
# --------------------------------------------------------------------


def test_encode_categorical_features_maps_binary_columns_and_target():
    df = pd.DataFrame(
        {
            "customerID": ["0001-AAA"],
            "gender": ["Male"],
            "Partner": ["Yes"],
            "Dependents": ["No"],
            "Contract": ["Two year"],
            "Churn": ["Yes"],
        }
    )

    X, y = encode_categorical_features(df, target_column="Churn")

    assert "customerID" not in X.columns  # se descarta, no es feature
    assert "Churn" not in X.columns  # se separa como target
    assert X.loc[0, "gender"] == 1  # Male -> 1
    assert X.loc[0, "Partner"] == 1  # Yes -> 1
    assert X.loc[0, "Dependents"] == 0  # No -> 0
    assert y.iloc[0] == 1  # Churn "Yes" -> 1


def test_encode_categorical_features_one_hot_for_multi_category_columns():
    """Una columna con más de dos categorías (ej. Contract) debe generar
    columnas dummy, sin importar cuántas categorías distintas aparezcan
    en el batch que se está procesando (ver test de un solo cliente en
    test_align_features_fills_missing_dummy_columns)."""
    df = pd.DataFrame(
        {
            "Contract": ["Month-to-month", "Two year", "One year"],
            "Churn": ["Yes", "No", "No"],
        }
    )

    X, _ = encode_categorical_features(df, target_column="Churn")

    assert "Contract_Month-to-month" in X.columns
    assert "Contract_Two year" in X.columns
    assert "Contract_One year" in X.columns
    # Cada fila prende solo el dummy correspondiente a su categoría.
    assert X.loc[0, "Contract_Month-to-month"] == 1
    assert X.loc[0, "Contract_Two year"] == 0


# --------------------------------------------------------------------
# scale_features
# --------------------------------------------------------------------


def test_scale_features_fit_then_reuse_scaler_is_consistent():
    """El scaler ajustado en 'train' debe poder reusarse en 'test' sin
    volver a ajustarse (evita data leakage)."""
    X_train = pd.DataFrame({"tenure": [0.0, 10.0, 20.0], "flag": [1, 0, 1]})
    X_new = pd.DataFrame({"tenure": [10.0], "flag": [1]})

    X_train_scaled, scaler = scale_features(X_train, numeric_columns=["tenure"])
    X_new_scaled, same_scaler = scale_features(X_new, numeric_columns=["tenure"], scaler=scaler)

    # El scaler pasado se reusa (no se crea uno nuevo).
    assert same_scaler is scaler
    # tenure=10 en X_train corresponde a la media -> debería escalar a ~0.
    assert X_train_scaled["tenure"].to_numpy()[1] == pytest.approx(0.0, abs=1e-8)
    # Mismo valor (10.0) en datos nuevos debe escalar exactamente igual.
    assert X_new_scaled["tenure"].iloc[0] == pytest.approx(X_train_scaled["tenure"].iloc[1])
    # La columna no numérica no se toca.
    assert X_train_scaled["flag"].tolist() == [1, 0, 1]


# --------------------------------------------------------------------
# align_features
# --------------------------------------------------------------------


def test_align_features_fills_missing_dummy_columns_with_zero():
    """Caso real de inferencia: un solo cliente con Contract='One year'
    no genera las columnas dummy de las otras categorías de Contract que
    sí existían en el set de entrenamiento. align_features debe
    completarlas con 0 y mantener el orden esperado por el modelo."""
    X_single_customer = pd.DataFrame({"Contract_One year": [1], "tenure": [12]})
    feature_columns = ["tenure", "Contract_Month-to-month", "Contract_One year", "Contract_Two year"]

    aligned = align_features(X_single_customer, feature_columns)

    assert list(aligned.columns) == feature_columns
    assert aligned.loc[0, "Contract_Month-to-month"] == 0
    assert aligned.loc[0, "Contract_Two year"] == 0
    assert aligned.loc[0, "Contract_One year"] == 1
