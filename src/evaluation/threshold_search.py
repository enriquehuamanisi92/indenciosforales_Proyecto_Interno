"""Búsqueda del umbral óptimo de clasificación.

Implementa el Anexo 7.2 del Informe de Avance N° 3. El umbral por defecto de 0.5
no es necesariamente el mejor: con clases desbalanceadas (35% de positivos) el
punto que maximiza el F1 se desplaza. El barrido sobre el conjunto de validación
situó el óptimo en 0.52.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.metrics import metrics_from_confusion

__all__ = ["find_optimal_threshold", "threshold_table"]

# Métricas admitidas como criterio de optimización.
_SUPPORTED_METRICS = ("f1_score", "accuracy", "precision", "recall", "specificity")

# Alias cómodos: 'f1' es lo que uno escribe por instinto.
_ALIASES = {"f1": "f1_score", "acc": "accuracy", "sensitivity": "recall"}


def _resolve_metric(metric: str) -> str:
    """Normaliza el nombre de la métrica y valida que exista."""
    resolved = _ALIASES.get(metric, metric)
    if resolved not in _SUPPORTED_METRICS:
        raise ValueError(
            f"Métrica '{metric}' no soportada. "
            f"Opciones válidas: {', '.join(_SUPPORTED_METRICS)}"
        )
    return resolved


def _counts_at_threshold(
    y_true: np.ndarray, y_pred_proba: np.ndarray, threshold: float
) -> tuple[int, int, int, int]:
    """Cuenta TN, FP, FN, TP para un umbral dado, sin pasar por sklearn.

    El barrido evalúa 81 umbrales; hacerlo con aritmética de numpy directa evita
    reconstruir la matriz con sklearn en cada paso.
    """
    y_pred = y_pred_proba >= threshold
    y_pos = y_true == 1

    tp = int(np.sum(y_pred & y_pos))
    fp = int(np.sum(y_pred & ~y_pos))
    fn = int(np.sum(~y_pred & y_pos))
    tn = int(np.sum(~y_pred & ~y_pos))
    return tn, fp, fn, tp


def find_optimal_threshold(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    metric: str = "f1",
    start: float = 0.1,
    stop: float = 0.9,
    step: float = 0.01,
) -> tuple[float, list[dict[str, float]]]:
    """Barre los umbrales y devuelve el que maximiza la métrica pedida.

    Args:
        y_true: etiquetas binarias.
        y_pred_proba: probabilidades del modelo en [0, 1].
        metric: criterio a maximizar. Por defecto 'f1'.
        start, stop, step: rango del barrido. Por defecto 0.1–0.9 paso 0.01.

    Returns:
        `(umbral_optimo, historial)`, donde `historial` tiene una entrada por
        umbral evaluado con todas sus métricas. Ante empates gana el umbral más
        bajo, que es el conservador: prefiere no dejar pasar incendios.

    Raises:
        ValueError: si la métrica no existe o el rango es inválido.
    """
    metric_key = _resolve_metric(metric)

    if step <= 0:
        raise ValueError(f"El paso debe ser positivo, recibido {step}")
    if not 0.0 <= start < stop <= 1.0:
        raise ValueError(
            f"Rango inválido: se requiere 0 <= start < stop <= 1, recibido "
            f"start={start}, stop={stop}"
        )

    y_true = np.asarray(y_true).ravel().astype(int)
    y_pred_proba = np.asarray(y_pred_proba).ravel().astype(float)
    if y_true.shape != y_pred_proba.shape:
        raise ValueError(
            f"y_true y y_pred_proba deben tener la misma forma: "
            f"{y_true.shape} vs {y_pred_proba.shape}"
        )

    # np.arange con flotantes acumula error; el redondeo mantiene los umbrales
    # en valores limpios (0.10, 0.11, ...) y hace el resultado reproducible.
    n_steps = int(round((stop - start) / step)) + 1
    thresholds = np.round(start + step * np.arange(n_steps), 10)

    history: list[dict[str, float]] = []
    for threshold in thresholds:
        tn, fp, fn, tp = _counts_at_threshold(y_true, y_pred_proba, float(threshold))
        entry = {"threshold": float(threshold), **metrics_from_confusion(tn, fp, fn, tp)}
        history.append(entry)

    best = max(history, key=lambda row: (row[metric_key], -row["threshold"]))
    return float(best["threshold"]), history


def threshold_table(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    thresholds: list[float] | tuple[float, ...] = (0.30, 0.40, 0.52, 0.60, 0.70, 0.80),
) -> pd.DataFrame:
    """Tabla de métricas para umbrales concretos.

    Reproduce la Tabla 5 del Anexo 1 del Informe N° 3: el compromiso entre
    precision y recall a medida que el umbral sube.
    """
    y_true = np.asarray(y_true).ravel().astype(int)
    y_pred_proba = np.asarray(y_pred_proba).ravel().astype(float)

    rows = []
    for threshold in thresholds:
        tn, fp, fn, tp = _counts_at_threshold(y_true, y_pred_proba, float(threshold))
        rows.append({"umbral": float(threshold), **metrics_from_confusion(tn, fp, fn, tp)})

    return pd.DataFrame(rows)
