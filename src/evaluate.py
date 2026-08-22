"""
evaluate.py
===========

Métricas de evaluación para el modelo de churn.

-----------------------------------------------------------------------
¿Por qué NO alcanza con accuracy en un problema de churn?
-----------------------------------------------------------------------
El target "Churn" está desbalanceado: en el dataset Telco, ~73% de los
clientes NO se dan de baja y solo ~27% sí. Eso significa que un modelo
inútil que prediga "No churn" para absolutamente todos los clientes,
sin mirar ni una sola feature, ya obtiene ~73% de accuracy.

Ese modelo, sin embargo, tiene:
- Recall de la clase "Churn" = 0%  -> no detecta NI UN SOLO cliente que
  se va a ir. Para el negocio esto es el peor escenario posible: es
  exactamente a los clientes en riesgo a los que se les querría ofrecer
  una promoción de retención, y el modelo no identifica a ninguno.
- Precision de la clase "Churn" = indefinida (nunca predice esa clase).

Por eso, además de accuracy, este módulo reporta:

- **Precision** (de los clientes que el modelo marcó como "van a
  irse", ¿cuántos realmente se fueron?). Precision baja = se gastan
  recursos de retención (descuentos, llamadas) en clientes que de
  todas formas no se iban a ir (falso positivo).
- **Recall** (de los clientes que realmente se fueron, ¿a cuántos
  detectó el modelo?). Recall bajo = se pierden clientes que se podrían
  haber retenido si se los hubiera detectado a tiempo (falso negativo,
  el error más costoso en este negocio).
- **F1-score**: media armónica entre precision y recall, útil como
  métrica única cuando hay que balancear ambos errores.
- **Matriz de confusión**: muestra los 4 casos (verdaderos
  positivos/negativos, falsos positivos/negativos) por separado, sin
  resumir todo en un solo número. Es la fuente de verdad de la que
  salen todas las demás métricas.
-----------------------------------------------------------------------
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

DEFAULT_MODEL_PATH = "models/churn_model.joblib"
DEFAULT_TEST_SET_PATH = "data/processed/test_set.joblib"


def evaluate_model(model: Any, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Any]:
    """Calcula un conjunto completo de métricas de clasificación.

    Se reporta accuracy junto con precision, recall, F1 y matriz de
    confusión (en vez de solo accuracy) porque el target está
    desbalanceado -- ver docstring del módulo para el detalle de por qué
    accuracy sola es engañosa en este problema.

    Parameters
    ----------
    model : Any
        Modelo de scikit-learn ya entrenado, con métodos `.predict` (y
        opcionalmente `.predict_proba`).
    X_test : pd.DataFrame
        Features de test, ya preprocesadas igual que en entrenamiento.
    y_test : pd.Series
        Etiquetas reales de test (0 = no churn, 1 = churn).

    Returns
    -------
    Dict[str, Any]
        Diccionario con "accuracy", "precision", "recall", "f1",
        "confusion_matrix" (np.ndarray 2x2) y "classification_report"
        (string formateado de sklearn).
    """
    y_pred = model.predict(X_test)

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        # pos_label=1 -> la clase de interés es "Churn" (1 = se va).
        "precision": precision_score(y_test, y_pred, pos_label=1, zero_division=0),
        "recall": recall_score(y_test, y_pred, pos_label=1, zero_division=0),
        "f1": f1_score(y_test, y_pred, pos_label=1, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "classification_report": classification_report(
            y_test, y_pred, target_names=["No Churn", "Churn"], zero_division=0
        ),
    }


def print_evaluation_report(metrics: Dict[str, Any]) -> None:
    """Imprime en consola un resumen legible de las métricas de `evaluate_model`.

    Parameters
    ----------
    metrics : Dict[str, Any]
        Diccionario devuelto por `evaluate_model`.
    """
    cm = metrics["confusion_matrix"]
    tn, fp, fn, tp = cm.ravel()

    print("=" * 60)
    print("REPORTE DE EVALUACIÓN")
    print("=" * 60)
    print(f"Accuracy : {metrics['accuracy']:.4f}  "
          "(referencia: predecir siempre 'No churn' ya da ~0.73 -> "
          "por eso esta métrica sola NO alcanza, ver métricas de abajo)")
    print(f"Precision: {metrics['precision']:.4f}  (de los que predije 'Churn', % que realmente se fue)")
    print(f"Recall   : {metrics['recall']:.4f}  (de los que realmente se fueron, % que detecté)")
    print(f"F1-score : {metrics['f1']:.4f}")
    print("-" * 60)
    print("Matriz de confusión:")
    print(f"                  Predicho: No Churn   Predicho: Churn")
    print(f"  Real: No Churn        {tn:>6}              {fp:>6}   (FP)")
    print(f"  Real: Churn    (FN)   {fn:>6}              {tp:>6}")
    print("-" * 60)
    print(classification_report_note())
    print(metrics["classification_report"])
    print("=" * 60)


def classification_report_note() -> str:
    """Nota breve para contextualizar el classification_report de sklearn."""
    return "Detalle por clase (support = cantidad real de ejemplos de esa clase):"


def plot_confusion_matrix(metrics: Dict[str, Any], output_path: str | None = None) -> None:
    """Grafica la matriz de confusión como heatmap con seaborn.

    Parameters
    ----------
    metrics : Dict[str, Any]
        Diccionario devuelto por `evaluate_model`.
    output_path : str | None, default None
        Si se pasa una ruta, la figura se guarda ahí (útil en scripts sin
        entorno gráfico). Si es `None`, se muestra con `plt.show()`.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    cm = metrics["confusion_matrix"]
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Churn", "Churn"],
        yticklabels=["No Churn", "Churn"],
        ax=ax,
    )
    ax.set_xlabel("Predicho")
    ax.set_ylabel("Real")
    ax.set_title("Matriz de confusión")
    fig.tight_layout()

    if output_path:
        fig.savefig(output_path)
        print(f"Gráfico guardado en {output_path}")
    else:
        plt.show()
    plt.close(fig)


def main() -> None:
    """Corre la evaluación de forma standalone, sin reentrenar.

    Carga el modelo y el test set ya persistidos por train.py, y muestra
    el reporte completo. Permite evaluar el modelo actual sin repetir todo
    el pipeline de entrenamiento.
    """
    parser = argparse.ArgumentParser(description="Evalúa el modelo de churn ya entrenado.")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--test-set-path", default=DEFAULT_TEST_SET_PATH)
    parser.add_argument("--plot", action="store_true", help="Guarda la matriz de confusión como PNG.")
    args = parser.parse_args()

    if not Path(args.model_path).exists():
        raise FileNotFoundError(
            f"No se encontró '{args.model_path}'. Corré primero 'python -m src.train'."
        )
    if not Path(args.test_set_path).exists():
        raise FileNotFoundError(
            f"No se encontró '{args.test_set_path}'. Corré primero 'python -m src.train'."
        )

    artifact = joblib.load(args.model_path)
    test_set = joblib.load(args.test_set_path)

    metrics = evaluate_model(artifact["model"], test_set["X_test"], test_set["y_test"])
    print_evaluation_report(metrics)

    if args.plot:
        plot_confusion_matrix(metrics, output_path="models/confusion_matrix.png")


if __name__ == "__main__":
    main()
