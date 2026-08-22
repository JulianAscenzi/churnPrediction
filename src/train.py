"""
train.py
========

Entrena el modelo de churn prediction y persiste, en un único archivo,
todo lo necesario para reproducir el mismo preprocesamiento en inferencia
(predict.py / api/main.py): el modelo, el scaler ajustado, la lista de
columnas de features (en orden) y la lista de columnas numéricas.

Uso:
    python -m src.train
    python -m src.train --data-path data/raw/mi_dataset.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# --- Cómo swapear el modelo baseline por otro ------------------------
# Basta con descomentar el import y la instanciación correspondiente
# más abajo (buscar el bloque "Modelo baseline").
#
# from sklearn.linear_model import LogisticRegression
# from sklearn.ensemble import GradientBoostingClassifier
# -----------------------------------------------------------------------

from src.data_processing import (
    clean_missing_values,
    encode_categorical_features,
    load_data,
    scale_features,
)
from src.evaluate import evaluate_model, print_evaluation_report

# Columnas numéricas continuas: son las únicas que tiene sentido escalar
# (las binarias/one-hot ya están en {0, 1}).
NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]

DEFAULT_DATA_PATH = "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"
DEFAULT_MODEL_PATH = "models/churn_model.joblib"
DEFAULT_PROCESSED_DIR = "data/processed"


def parse_args() -> argparse.Namespace:
    """Define y parsea los argumentos de línea de comandos de train.py."""
    parser = argparse.ArgumentParser(description="Entrena el modelo de churn prediction.")
    parser.add_argument("--data-path", default=DEFAULT_DATA_PATH, help="CSV crudo de entrada.")
    parser.add_argument("--model-out", default=DEFAULT_MODEL_PATH, help="Ruta de salida del modelo entrenado.")
    parser.add_argument(
        "--processed-dir", default=DEFAULT_PROCESSED_DIR,
        help="Carpeta donde guardar los splits de train/test ya preprocesados.",
    )
    parser.add_argument("--test-size", type=float, default=0.2, help="Proporción del set de test.")
    parser.add_argument("--random-state", type=int, default=42, help="Semilla para reproducibilidad.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print(f"[1/6] Cargando datos desde '{args.data_path}' ...")
    df = load_data(args.data_path)
    print(f"      {len(df)} filas, {len(df.columns)} columnas.")

    print("[2/6] Limpiando valores nulos/inconsistentes ...")
    df = clean_missing_values(df)

    print("[3/6] Codificando variables categóricas ...")
    X, y = encode_categorical_features(df, target_column="Churn")
    feature_columns = X.columns.tolist()
    churn_rate = y.mean()
    print(f"      {len(feature_columns)} features. Tasa de churn real: {churn_rate:.1%} "
          "(dataset desbalanceado -> ver evaluate.py).")

    # Estratificar por y es clave: sin stratify=y, un split al azar podría
    # dejar, por ejemplo, 20% de churn en train y 35% en test, lo que
    # sesgaría tanto el entrenamiento como la evaluación. Con stratify=y,
    # train y test mantienen la misma proporción de churn que el dataset
    # completo.
    print(f"[4/6] Separando train/test (test_size={args.test_size}, stratify=y) ...")
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y,
    )

    print("[5/6] Escalando features numéricas ...")
    # El scaler se ajusta (fit) SOLO con X_train, nunca con X_test, para
    # evitar data leakage (que estadísticas del test set influyan en el
    # preprocesamiento de entrenamiento). X_test se transforma reusando
    # ese mismo scaler ya ajustado.
    X_train_scaled, scaler = scale_features(X_train, NUMERIC_COLUMNS)
    X_test_scaled, _ = scale_features(X_test, NUMERIC_COLUMNS, scaler=scaler)

    # ------------------------------------------------------------------
    # Modelo baseline: RandomForestClassifier.
    #
    # Se eligió como baseline porque:
    #   1. Maneja bien relaciones no lineales e interacciones entre
    #      variables sin necesidad de feature engineering manual.
    #   2. Es robusto a features en distintas escalas (igual escalamos,
    #      por prolijidad y para poder comparar contra modelos lineales).
    #   3. Da `feature_importances_` "gratis", útil para explicarle a
    #      alguien de negocio qué variables pesan más en la predicción.
    #
    # class_weight="balanced": el target está desbalanceado (~73% No /
    # ~27% Yes). Sin este parámetro, el modelo tiende a optimizar
    # accuracy prediciendo casi siempre "No churn" e ignorando la clase
    # minoritaria. "balanced" pondera cada clase de forma inversamente
    # proporcional a su frecuencia, forzando al modelo a prestarle
    # atención también a los clientes que sí se van.
    # ------------------------------------------------------------------
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        class_weight="balanced",
        random_state=args.random_state,
        n_jobs=-1,
    )

    # --- Alternativas (dejar descomentada solo una) ----------------------
    # Regresión logística: modelo lineal, muy interpretable (coeficientes
    # = cuánto pesa cada feature), buena referencia para comparar contra
    # el RandomForest.
    # model = LogisticRegression(
    #     class_weight="balanced", max_iter=1000, random_state=args.random_state
    # )
    #
    # Gradient Boosting: suele superar en performance a un RandomForest
    # simple, a costa de más tiempo de entrenamiento y más sensibilidad a
    # hiperparámetros (learning_rate, n_estimators, max_depth).
    # model = GradientBoostingClassifier(random_state=args.random_state)
    # -----------------------------------------------------------------------

    print(f"[6/6] Entrenando {model.__class__.__name__} ...")
    model.fit(X_train_scaled, y_train)

    print("\nEvaluación en el set de test:")
    metrics = evaluate_model(model, X_test_scaled, y_test)
    print_evaluation_report(metrics)

    # Persistimos los splits ya preprocesados en data/processed/ para que
    # evaluate.py se pueda correr de forma independiente (por ejemplo,
    # para re-evaluar el modelo actual sin tener que reentrenar).
    processed_dir = Path(args.processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"X_train": X_train_scaled, "y_train": y_train}, processed_dir / "train_set.joblib")
    joblib.dump({"X_test": X_test_scaled, "y_test": y_test}, processed_dir / "test_set.joblib")
    print(f"\nSplits procesados guardados en '{processed_dir}/'.")

    # Artifact único (joblib, no pickle "pelado"): se elige joblib porque
    # es lo recomendado por scikit-learn para serializar modelos con
    # arrays de numpy grandes (más eficiente que pickle estándar), y
    # porque se puede seguir usando pickle.load si hiciera falta (joblib
    # es compatible). Se guarda el modelo JUNTO con el scaler y las
    # columnas de features porque predict.py y api/main.py necesitan
    # reproducir exactamente el mismo preprocesamiento sobre datos nuevos.
    model_out = Path(args.model_out)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model": model,
        "scaler": scaler,
        "feature_columns": feature_columns,
        "numeric_columns": NUMERIC_COLUMNS,
    }
    joblib.dump(artifact, model_out)
    print(f"Modelo guardado en '{model_out}'.")


if __name__ == "__main__":
    main()
