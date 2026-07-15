"""Cálculo de métricas de evaluación del clasificador.

Implementa la evaluación reportada en el Anexo 7.1 del Informe de Avance N° 3.
Todas las funciones operan sobre `y_true` / `y_pred_proba` de numpy: no dependen
de TensorFlow ni de ningún modelo en particular.

Convención de la matriz de confusión (idéntica a scikit-learn)::

                      Predicho: 0    Predicho: 1
    Real: 0 (no fuego)     TN             FP
    Real: 1 (fuego)        FN             TP
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.config import settings

__all__ = [
    "metrics_from_confusion",
    "evaluate_predictions",
    "evaluate_model",
    "evaluate_by_group",
    "save_metrics",
]


def _safe_divide(numerator: float, denominator: float) -> float:
    """División que devuelve 0.0 en vez de NaN cuando el denominador es cero.

    El caso degenerado importa: si el modelo no predice ningún positivo, la
    precision es 0.0 por convención, no `NaN` ni una excepción.
    """
    if denominator == 0:
        return 0.0
    return float(numerator) / float(denominator)


def metrics_from_confusion(tn: int, fp: int, fn: int, tp: int) -> dict[str, float]:
    """Métricas escalares derivadas de los cuatro conteos de la matriz.

    Separada del resto para poder verificarla contra la matriz publicada en el
    informe sin necesidad de un vector de predicciones. Ver tests/test_metrics.py.
    """
    total = tn + fp + fn + tp
    accuracy = _safe_divide(tp + tn, total)
    precision = _safe_divide(tp, tp + fp)
    recall = _safe_divide(tp, tp + fn)
    specificity = _safe_divide(tn, tn + fp)
    f1 = _safe_divide(2 * tp, 2 * tp + fp + fn)
    fpr = _safe_divide(fp, fp + tn)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1_score": f1,
        "fpr": fpr,
    }


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Evalúa un vector de probabilidades contra las etiquetas reales.

    Args:
        y_true: etiquetas binarias (0 = no incendio, 1 = incendio).
        y_pred_proba: probabilidades en [0, 1] devueltas por el modelo.
        threshold: umbral de decisión. Por defecto, el de `settings` (0.52).

    Returns:
        Diccionario con las métricas escalares, la matriz de confusión y las
        curvas ROC y precision-recall listas para graficar.
    """
    if threshold is None:
        threshold = settings.CLASSIFICATION_THRESHOLD

    y_true = np.asarray(y_true).ravel().astype(int)
    y_pred_proba = np.asarray(y_pred_proba).ravel().astype(float)

    if y_true.shape != y_pred_proba.shape:
        raise ValueError(
            f"y_true y y_pred_proba deben tener la misma forma: "
            f"{y_true.shape} vs {y_pred_proba.shape}"
        )
    if y_true.size == 0:
        raise ValueError("y_true está vacío: no hay nada que evaluar.")

    y_pred = (y_pred_proba >= threshold).astype(int)

    # labels=[0,1] fuerza la matriz 2x2 incluso si una clase no aparece.
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    result: dict[str, Any] = metrics_from_confusion(tn, fp, fn, tp)
    result["confusion_matrix"] = cm.tolist()
    result["threshold"] = float(threshold)
    result["n_muestras"] = int(y_true.size)
    result["support"] = {"negativos": int((y_true == 0).sum()), "positivos": int((y_true == 1).sum())}

    # Las curvas y las AUC necesitan ambas clases presentes.
    if len(np.unique(y_true)) < 2:
        result["roc_auc"] = 0.0
        result["pr_auc"] = 0.0
        result["fpr_curve"] = []
        result["tpr_curve"] = []
        result["precision_curve"] = []
        result["recall_curve"] = []
        return result

    fpr_curve, tpr_curve, _ = roc_curve(y_true, y_pred_proba)
    precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_pred_proba)

    result["roc_auc"] = float(roc_auc_score(y_true, y_pred_proba))
    result["pr_auc"] = float(average_precision_score(y_true, y_pred_proba))
    result["auc_trapezoidal"] = float(auc(fpr_curve, tpr_curve))
    result["fpr_curve"] = fpr_curve.tolist()
    result["tpr_curve"] = tpr_curve.tolist()
    result["precision_curve"] = precision_curve.tolist()
    result["recall_curve"] = recall_curve.tolist()

    return result


def evaluate_model(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Evalúa un modelo ya entrenado sobre el conjunto de prueba.

    Acepta cualquier objeto con método `.predict(X)` que devuelva probabilidades:
    un modelo de Keras, un predictor del API o un baseline de scikit-learn.
    """
    if not hasattr(model, "predict"):
        raise TypeError(
            f"El modelo debe exponer un método .predict(X); recibido {type(model).__name__}"
        )
    y_pred_proba = np.asarray(model.predict(X_test)).ravel()
    return evaluate_predictions(y_test, y_pred_proba, threshold=threshold)


def evaluate_by_group(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    groups: Sequence[Any],
    threshold: float | None = None,
) -> pd.DataFrame:
    """Desagrega las métricas por grupo (región, altitud, estación, intensidad).

    Args:
        groups: etiqueta de grupo por muestra. Misma longitud que `y_true`.

    Returns:
        DataFrame con una fila por grupo, ordenado por F1 descendente, más una
        fila final `__promedio__` con el promedio no ponderado.
    """
    if threshold is None:
        threshold = settings.CLASSIFICATION_THRESHOLD

    y_true = np.asarray(y_true).ravel().astype(int)
    y_pred_proba = np.asarray(y_pred_proba).ravel().astype(float)
    groups_arr = np.asarray(groups).ravel()

    if not (y_true.size == y_pred_proba.size == groups_arr.size):
        raise ValueError(
            f"y_true, y_pred_proba y groups deben tener la misma longitud: "
            f"{y_true.size}, {y_pred_proba.size}, {groups_arr.size}"
        )

    rows: list[dict[str, Any]] = []
    for group in pd.unique(groups_arr):
        mask = groups_arr == group
        cm = confusion_matrix(
            y_true[mask], (y_pred_proba[mask] >= threshold).astype(int), labels=[0, 1]
        )
        tn, fp, fn, tp = (int(v) for v in cm.ravel())
        row = {"grupo": group, **metrics_from_confusion(tn, fp, fn, tp), "n_muestras": int(mask.sum())}
        rows.append(row)

    df = pd.DataFrame(rows).sort_values("f1_score", ascending=False, ignore_index=True)

    numeric = ["accuracy", "precision", "recall", "specificity", "f1_score", "fpr"]
    promedio = {"grupo": "__promedio__", **{c: float(df[c].mean()) for c in numeric},
                "n_muestras": int(df["n_muestras"].sum())}
    return pd.concat([df, pd.DataFrame([promedio])], ignore_index=True)


def _to_serializable(obj: Any) -> Any:
    """Convierte tipos de numpy a tipos nativos para que `json` no se atragante."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_serializable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


def save_metrics(metrics: dict[str, Any], path: str | Path) -> Path:
    """Serializa un diccionario de métricas a JSON.

    Los `np.ndarray` y escalares de numpy se convierten a tipos nativos: sin esto
    `json.dump` falla con "Object of type ndarray is not JSON serializable".
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(_to_serializable(metrics), fh, ensure_ascii=False, indent=2)
    return path
