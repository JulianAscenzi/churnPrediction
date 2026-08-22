"""
data_processing.py
===================

Funciones de preprocesamiento para el dataset "Telco Customer Churn" (Kaggle).

Diseño: en vez de envolver todo en un único sklearn.Pipeline, se exponen
funciones separadas y puras (no mutan el DataFrame de entrada, siempre
devuelven una copia) para que cada paso se pueda testear, reusar y explicar
de forma aislada -- tanto en entrenamiento (train.py) como en inferencia
(predict.py / api/main.py), que necesitan aplicar exactamente la misma
lógica de limpieza/encoding/escalado sobre datos nuevos.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd
from sklearn.preprocessing import StandardScaler

# Columnas identificadoras: no aportan señal predictiva (son únicas por
# fila) y si se dejaran como feature categórica generarían miles de
# columnas dummy inútiles (alta cardinalidad) -> se descartan explícitamente.
_ID_COLUMNS = ["customerID"]

# --- Esquema de columnas categóricas del dataset Telco Customer Churn ---
#
# IMPORTANTE: qué columna es "binaria" vs "multi-categoría" se define acá
# como una lista FIJA (conocimiento del dataset), no infiriendo tipos a
# partir de los valores únicos presentes en el DataFrame que se está
# procesando en cada llamada. Si se infiriera dinámicamente, funcionaría
# bien con el dataset completo pero fallaría en inferencia: un cliente
# nuevo (una sola fila) para la columna "MultipleLines" puede traer solo
# el valor "No", que visto de forma aislada parece binario (Yes/No),
# aunque en el dataset de entrenamiento esa columna tiene 3 categorías
# ("Yes", "No", "No phone service") y se codificó con one-hot. Con listas
# fijas, el mismo cliente se codifica siempre igual, tenga o no todas las
# categorías representadas en esa llamada puntual.

# Columnas binarias Yes/No -> se mapean a 0/1 (una sola columna ya
# representa toda la información; one-hot sería redundante).
_BINARY_YES_NO_COLUMNS = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]
_BINARY_YES_NO_MAP = {"Yes": 1, "No": 0}

# Columna binaria con valores Male/Female.
_BINARY_GENDER_COLUMNS = ["gender"]
_BINARY_GENDER_MAP = {"Male": 1, "Female": 0}

# Columnas con más de dos categorías -> one-hot encoding (no tienen una
# relación de orden entre sí, así que un encoding ordinal introduciría una
# relación numérica falsa).
_MULTI_CATEGORY_COLUMNS = [
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaymentMethod",
]


def _string_columns(df: pd.DataFrame) -> List[str]:
    """Devuelve los nombres de las columnas de texto de `df`.

    Se usa `pd.api.types.is_string_dtype` en vez de
    `df.select_dtypes(include="object")` a propósito: pandas 2.x
    representa columnas de texto como dtype "object", pero pandas >= 3
    puede representarlas con un dtype nativo "str" distinto (ver
    `pd.options.future.infer_string`). `select_dtypes(include="object")`
    no encuentra esas columnas bajo pandas 3 y las salta en silencio (sin
    error, simplemente no limpia/imputa esas columnas). `is_string_dtype`
    reconoce ambos casos, así el código funciona igual en las dos
    versiones de pandas.
    """
    return [c for c in df.columns if pd.api.types.is_string_dtype(df[c])]


def load_data(filepath: str) -> pd.DataFrame:
    """Carga el dataset de churn desde un archivo CSV.

    Parameters
    ----------
    filepath : str
        Ruta al archivo CSV (por ejemplo, "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv").

    Returns
    -------
    pd.DataFrame
        Datos crudos, tal como vienen en el CSV (sin ninguna limpieza aplicada).

    Raises
    ------
    FileNotFoundError
        Si `filepath` no existe. Se relanza con un mensaje más claro que
        indica dónde debe colocarse el dataset descargado de Kaggle.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo '{filepath}'. Descargá el dataset "
            "'Telco Customer Churn' de Kaggle y colocalo en data/raw/ "
            "(ver instrucciones en el README)."
        )
    return pd.read_csv(path)


def clean_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Limpia valores nulos e inconsistentes del dataset de churn.

    Aplica dos correcciones específicas de este dataset:

    1. `TotalCharges` viene tipada como texto en el CSV original porque
       ~11 clientes con `tenure == 0` (recién dados de alta) tienen ese
       campo como un string vacío (" ") en lugar de un número. Al forzar
       la conversión a numérico esos valores se vuelven NaN; como esos
       clientes todavía no generaron facturación, se imputan con 0.0 en
       vez de descartar la fila (perderíamos información válida del resto
       de sus columnas).
    2. Cualquier otro NaN remanente se imputa de forma defensiva: mediana
       para columnas numéricas, moda para columnas categóricas. El dataset
       de Kaggle no trae nulos adicionales, pero esto hace la función
       robusta ante datos nuevos con valores faltantes reales.

    También elimina filas duplicadas exactas y filas sin valor de la
    columna objetivo `Churn` (si está presente), ya que no se pueden usar
    ni para entrenar ni para evaluar.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame crudo (salida de `load_data`).

    Returns
    -------
    pd.DataFrame
        Copia del DataFrame con valores nulos resueltos.
    """
    df = df.copy()

    # Limpieza defensiva de espacios en columnas de texto (ej. " " en TotalCharges).
    for col in _string_columns(df):
        df[col] = df[col].str.strip()

    # Caso conocido: TotalCharges llega como texto por strings vacíos.
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        if "tenure" in df.columns:
            # tenure == 0 -> cliente nuevo, todavía no facturado -> 0.0 es el
            # valor correcto (no un promedio ni la mediana del resto).
            mask_new_customer = df["TotalCharges"].isna() & (df["tenure"] == 0)
            df.loc[mask_new_customer, "TotalCharges"] = 0.0
        # Cualquier NaN restante en TotalCharges se imputa con la mediana.
        df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

    # Filas sin etiqueta no sirven ni para entrenar ni para evaluar.
    if "Churn" in df.columns:
        df = df.dropna(subset=["Churn"])

    # Imputación defensiva genérica para el resto de las columnas.
    numeric_columns = df.select_dtypes(include="number").columns
    for col in numeric_columns:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    for col in _string_columns(df):
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].mode(dropna=True).iloc[0])

    df = df.drop_duplicates()

    return df.reset_index(drop=True)


def encode_categorical_features(
    df: pd.DataFrame, target_column: str = "Churn"
) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
    """Codifica variables categóricas y separa la variable objetivo.

    Estrategia de encoding (columnas fijas, ver constantes al inicio del
    módulo -- no se infiere el tipo a partir de los valores presentes en
    `df`, precisamente para que un único cliente nuevo en inferencia se
    codifique igual que en entrenamiento; ver comentario junto a
    `_MULTI_CATEGORY_COLUMNS`):
    - Columnas identificadoras (`customerID`): se descartan, no son features.
    - Columna objetivo (`Churn`): se separa del resto y se mapea Yes/No -> 1/0.
    - Columnas binarias (`gender`, `Partner`, `Dependents`, `PhoneService`,
      `PaperlessBilling`): se mapean a 0/1 con un diccionario fijo, en vez
      de one-hot, porque una sola columna ya captura toda la información
      (evita columnas dummy redundantes).
    - Columnas categóricas con más de dos valores (`InternetService`,
      `Contract`, `PaymentMethod`, `MultipleLines`, etc.): se codifican con
      one-hot encoding (`pd.get_dummies`), porque no tienen una relación de
      orden entre sus categorías (encoding ordinal introduciría una
      relación numérica falsa, ej. "Contract" no es 0 < 1 < 2).
    - Cualquier otra columna de texto no contemplada en el esquema fijo
      (dataset con columnas inesperadas) se codifica igual con one-hot,
      como red de seguridad.

    Esta función se usa tanto en entrenamiento como en inferencia. Si el
    DataFrame no contiene `target_column` (caso típico de un cliente nuevo
    a predecir), simplemente devuelve `y = None`.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame ya limpio (salida de `clean_missing_values`).
    target_column : str, default "Churn"
        Nombre de la columna objetivo a separar y mapear a 0/1.

    Returns
    -------
    Tuple[pd.DataFrame, Optional[pd.Series]]
        `(X, y)`: features codificadas como numéricas, y la serie objetivo
        (o `None` si `target_column` no está en `df`).
    """
    df = df.copy()

    # Las columnas identificadoras no son features predictivas.
    df = df.drop(columns=[c for c in _ID_COLUMNS if c in df.columns])

    y: Optional[pd.Series] = None
    if target_column in df.columns:
        y = df[target_column].map(_BINARY_YES_NO_MAP).astype(int)
        df = df.drop(columns=[target_column])

    # Encoding binario, usando el esquema fijo (no los valores presentes
    # en esta llamada puntual -- ver nota junto a _MULTI_CATEGORY_COLUMNS).
    for col in _BINARY_YES_NO_COLUMNS:
        if col in df.columns:
            df[col] = df[col].map(_BINARY_YES_NO_MAP)
    for col in _BINARY_GENDER_COLUMNS:
        if col in df.columns:
            df[col] = df[col].map(_BINARY_GENDER_MAP)

    # One-hot para las columnas multi-categoría conocidas del esquema...
    multi_category_present = [c for c in _MULTI_CATEGORY_COLUMNS if c in df.columns]
    # ...más cualquier columna de texto inesperada que haya quedado sin
    # tocar (red de seguridad ante columnas nuevas no contempladas arriba).
    other_object_columns = [c for c in _string_columns(df) if c not in multi_category_present]
    columns_to_one_hot = multi_category_present + other_object_columns
    if columns_to_one_hot:
        df = pd.get_dummies(df, columns=columns_to_one_hot, dtype=int)

    return df, y


def align_features(X: pd.DataFrame, feature_columns: List[str]) -> pd.DataFrame:
    """Reordena/completa las columnas de `X` para que coincidan con las de entrenamiento.

    Necesaria en inferencia: al codificar un único cliente nuevo con
    one-hot, es normal que no aparezcan todas las columnas dummy que sí
    existían en el set de entrenamiento (por ejemplo, un solo cliente no
    puede tener a la vez "Contract_One year" y "Contract_Two year"). Esta
    función agrega esas columnas faltantes con valor 0 y descarta columnas
    inesperadas, dejando el DataFrame con exactamente el mismo esquema
    (mismas columnas, mismo orden) que vio el modelo al entrenar.

    Parameters
    ----------
    X : pd.DataFrame
        Features ya codificadas (salida de `encode_categorical_features`).
    feature_columns : List[str]
        Lista de columnas, en orden, que el modelo espera (persistida junto
        al modelo entrenado).

    Returns
    -------
    pd.DataFrame
        `X` reindexado a `feature_columns`, con 0 en las columnas faltantes.
    """
    return X.reindex(columns=feature_columns, fill_value=0)


def scale_features(
    X: pd.DataFrame,
    numeric_columns: List[str],
    scaler: Optional[StandardScaler] = None,
) -> Tuple[pd.DataFrame, StandardScaler]:
    """Escala columnas numéricas con StandardScaler.

    Solo tiene sentido escalar columnas numéricas continuas (`tenure`,
    `MonthlyCharges`, `TotalCharges`); las columnas binarias/one-hot ya
    están en {0, 1} y escalarlas no aporta nada (y complicaría la
    interpretación de coeficientes en modelos lineales).

    La misma función sirve para entrenamiento e inferencia:
    - Entrenamiento: se llama sin `scaler` -> se ajusta uno nuevo sobre
      `X` (debe llamarse solo con el set de train, nunca con test, para
      evitar data leakage).
    - Inferencia / evaluación: se pasa el `scaler` ya ajustado en
      entrenamiento -> solo se transforma, no se vuelve a ajustar.

    Parameters
    ----------
    X : pd.DataFrame
        Features (ya codificadas) a escalar.
    numeric_columns : List[str]
        Nombres de las columnas numéricas continuas a escalar.
    scaler : Optional[StandardScaler], default None
        Si es `None`, se ajusta un `StandardScaler` nuevo sobre `X`. Si se
        provee uno ya ajustado, solo se aplica `.transform`.

    Returns
    -------
    Tuple[pd.DataFrame, StandardScaler]
        Copia de `X` con las columnas numéricas escaladas, y el scaler
        usado (nuevo o el mismo que se pasó por parámetro).
    """
    X = X.copy()
    if scaler is None:
        scaler = StandardScaler()
        X[numeric_columns] = scaler.fit_transform(X[numeric_columns])
    else:
        X[numeric_columns] = scaler.transform(X[numeric_columns])
    return X, scaler
