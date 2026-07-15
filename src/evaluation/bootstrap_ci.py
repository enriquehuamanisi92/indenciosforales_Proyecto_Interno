"""Intervalos de confianza por bootstrapping.

Implementa la Tabla 8 del Anexo 1 del Informe de Avance N° 3: remuestreo con
reemplazo del conjunto de prueba, 1,000 iteraciones, intervalos de confianza al
95% por el método percentil (2.5 / 97.5).

Responde a la pregunta "¿cuánto de este 94.28% es suerte del conjunto de prueba?".
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from src.config import settings
from src.evaluation.metrics import metrics_from_confusion
from src.evaluation.threshold_search import _counts_at_threshold

__all__ = ["bootstrap_metrics"]

# Métricas sobre las que se calcula el intervalo.
_METRICS = ("accuracy", "precision", "recall", "specificity", "f1_score", "roc_auc")


def bootstrap_metrics(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    n_iterations: int = 1000,
    alpha: float = 0.05,
    threshold: float | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Estima media, desviación estándar e IC de cada métrica por bootstrapping.

    Args:
        y_true: etiquetas binarias.
        y_pred_proba: probabilidades del modelo.
        n_iterations: número de remuestreos. El informe usa 1,000.
        alpha: nivel de significancia. 0.05 → intervalo al 95%.
        threshold: umbral de decisión. Por defecto el de `settings` (0.52).
        seed: semilla del generador, para que el resultado sea reproducible.

    Returns:
        Diccionario `{metrica: {media, ic_95_inferior, ic_95_superior,
        desviacion_estandar}}` más metadatos del remuestreo.
    """
    if threshold is None:
        threshold = settings.CLASSIFICATION_THRESHOLD
    if n_iterations < 2:
        raise ValueError(f"n_iterations debe ser >= 2, recibido {n_iterations}")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha debe estar en (0,1), recibido {alpha}")

    y_true = np.asarray(y_true).ravel().astype(int)
    y_pred_proba = np.asarray(y_pred_proba).ravel().astype(float)
    if y_true.shape != y_pred_proba.shape:
        raise ValueError(
            f"y_true y y_pred_proba deben tener la misma forma: "
            f"{y_true.shape} vs {y_pred_proba.shape}"
        )

    n = y_true.size
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {m: [] for m in _METRICS}

    for _ in range(n_iterations):
        idx = rng.integers(0, n, size=n)
        y_true_bs = y_true[idx]
        y_proba_bs = y_pred_proba[idx]

        # Una remuestra puede quedarse sin una de las clases; el AUC no está
        # definido en ese caso, así que se descarta la iteración completa.
        if len(np.unique(y_true_bs)) < 2:
            continue

        tn, fp, fn, tp = _counts_at_threshold(y_true_bs, y_proba_bs, float(threshold))
        scalar = metrics_from_confusion(tn, fp, fn, tp)
        for metric in _METRICS:
            if metric == "roc_auc":
                samples[metric].append(float(roc_auc_score(y_true_bs, y_proba_bs)))
            else:
                samples[metric].append(scalar[metric])

    if not samples["accuracy"]:
        raise ValueError(
            "Ninguna remuestra contuvo las dos clases. El conjunto es demasiado "
            "pequeño o está totalmente desbalanceado."
        )

    lower_pct = 100 * (alpha / 2)
    upper_pct = 100 * (1 - alpha / 2)

    result: dict[str, Any] = {}
    for metric, values in samples.items():
        arr = np.asarray(values, dtype=float)
        result[metric] = {
            "media": float(arr.mean()),
            "ic_95_inferior": float(np.percentile(arr, lower_pct)),
            "ic_95_superior": float(np.percentile(arr, upper_pct)),
            "desviacion_estandar": float(arr.std(ddof=1)),
        }

    result["_meta"] = {
        "n_iteraciones": n_iterations,
        "n_iteraciones_validas": len(samples["accuracy"]),
        "alpha": alpha,
        "umbral": float(threshold),
        "seed": seed,
        "metodo": "bootstrap percentil, remuestreo con reemplazo",
    }
    return result
