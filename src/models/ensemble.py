"""Ensemble ponderado de modelos (Anexo 7.3 del Informe de Avance N° 3).

Combina las probabilidades de tres modelos entrenados con semillas distintas
(42, 137, 256) mediante votación ponderada con pesos w1=0.35, w2=0.33, w3=0.32.
El ensemble reduce la varianza de las predicciones en un 24.7% respecto al modelo
base y sube el F1 de 0.9156 a 0.9521 (Informe N° 3).

Este módulo es numpy/scikit-learn puro: no importa TensorFlow. Opera sobre cualquier
objeto que exponga un método `.predict(X)` que devuelva probabilidades, así que sirve
igual para modelos Keras que para los predictores del API (`api/services/model_loader.py`).
"""

from __future__ import annotations

from itertools import product
from typing import Any, Iterator, Sequence

import numpy as np
from sklearn.metrics import f1_score

from src.config import settings

# Tolerancia al comparar la suma de los pesos con 1.0 (aritmética de punto flotante).
WEIGHT_SUM_TOL = 1e-6

# Paso de la búsqueda exhaustiva de pesos: 0.01 sobre el símplex.
WEIGHT_GRID_STEP = 0.01
_GRID_DENOMINATOR = int(round(1.0 / WEIGHT_GRID_STEP))


def _validate_weights(n_models: int, weights: Sequence[float]) -> np.ndarray:
    """Valida los pesos del ensemble y los devuelve como array.

    Exige que haya un peso por modelo, que ninguno sea negativo y que sumen 1.0
    (con tolerancia `WEIGHT_SUM_TOL`).
    """
    weights_arr = np.asarray(weights, dtype=float)

    if weights_arr.ndim != 1:
        raise ValueError(f"`weights` debe ser una secuencia 1-D, recibió {weights_arr.shape}")
    if n_models != len(weights_arr):
        raise ValueError(
            f"El número de modelos y de pesos debe coincidir: "
            f"{n_models} modelos vs {len(weights_arr)} pesos"
        )
    if n_models == 0:
        raise ValueError("El ensemble necesita al menos un modelo")
    if np.any(weights_arr < 0):
        raise ValueError(f"Los pesos no pueden ser negativos: {list(weights_arr)}")

    total = float(weights_arr.sum())
    if abs(total - 1.0) > WEIGHT_SUM_TOL:
        raise ValueError(
            f"Los pesos del ensemble deben sumar 1.0, suman {total:.6f}: {list(weights_arr)}"
        )

    return weights_arr


def _stack_predictions(models: Sequence[Any], X: np.ndarray) -> np.ndarray:
    """Apila las probabilidades de cada modelo en una matriz (n_modelos, n_muestras).

    Acepta salidas de forma (n,) o (n, 1) —Keras devuelve la segunda— y las aplana.
    """
    predictions = []
    for index, model in enumerate(models):
        if not hasattr(model, "predict"):
            raise TypeError(
                f"El modelo #{index} ({type(model).__name__}) no expone un método "
                f"`.predict(X)`; el ensemble no puede usarlo"
            )
        proba = np.asarray(model.predict(X), dtype=float)
        if proba.ndim > 1:
            proba = proba.reshape(proba.shape[0], -1)
            if proba.shape[1] != 1:
                raise ValueError(
                    f"El modelo #{index} devolvió {proba.shape[1]} salidas por muestra; "
                    f"se esperaba una única probabilidad (clasificación binaria)"
                )
            proba = proba.ravel()
        predictions.append(proba)

    lengths = {len(p) for p in predictions}
    if len(lengths) > 1:
        raise ValueError(
            f"Los modelos devolvieron distinto número de predicciones: {sorted(lengths)}"
        )

    return np.vstack(predictions)


def ensemble_predict(
    models: Sequence[Any],
    X: np.ndarray,
    weights: Sequence[float] = (0.35, 0.33, 0.32),
) -> np.ndarray:
    """Combina las predicciones de varios modelos por votación ponderada.

    Calcula la media ponderada de las probabilidades: `Σ wᵢ · pᵢ(x)`. Como los pesos
    suman 1 y cada `pᵢ ∈ [0,1]`, el resultado también está en [0,1] y puede
    umbralizarse con `settings.CLASSIFICATION_THRESHOLD`.

    Args:
        models: modelos a combinar. Basta con que expongan `.predict(X)` devolviendo
            probabilidades; sirve tanto para modelos Keras como para los predictores
            del API.
        X: lote de entrada, tal como lo espera el `.predict` de los modelos.
        weights: pesos de cada modelo. Deben sumar 1.0.

    Returns:
        Array 1-D de probabilidades combinadas, de largo `n_muestras`.

    Raises:
        ValueError: si los pesos no suman 1.0, hay algún peso negativo, o el número
            de modelos no coincide con el de pesos.
        TypeError: si algún modelo no expone `.predict`.
    """
    weights_arr = _validate_weights(len(models), weights)
    proba = _stack_predictions(models, X)
    return weights_arr @ proba


def _simplex_grid(n_models: int) -> Iterator[tuple[int, ...]]:
    """Enumera los puntos del símplex con paso 0.01, en unidades enteras de 1/100.

    Devuelve tuplas de enteros que suman 100. Para 3 modelos son 5,151 combinaciones.
    """
    if n_models == 1:
        yield (_GRID_DENOMINATOR,)
        return

    for head in product(range(_GRID_DENOMINATOR + 1), repeat=n_models - 1):
        remainder = _GRID_DENOMINATOR - sum(head)
        if remainder >= 0:
            yield (*head, remainder)


def optimize_weights(
    models: Sequence[Any],
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> tuple[float, ...]:
    """Busca los pesos del ensemble que maximizan el F1 en validación.

    Búsqueda exhaustiva en grid sobre el símplex con paso 0.01: se evalúan todas las
    combinaciones de pesos no negativos que suman 1.0. Para tres modelos son 5,151
    puntos. Las predicciones de cada modelo se calculan una sola vez y se recombinan,
    de modo que el coste de la búsqueda es aritmético, no de inferencia.

    El F1 se mide binarizando la probabilidad combinada con
    `settings.CLASSIFICATION_THRESHOLD` (0.52). Ante empates gana la primera
    combinación encontrada, lo que hace la búsqueda determinista.

    Args:
        models: modelos del ensemble (cualquier objeto con `.predict(X)`).
        X_val: entradas del conjunto de validación.
        y_val: etiquetas binarias del conjunto de validación.

    Returns:
        Tupla de pesos —uno por modelo, sumando 1.0— que maximiza el F1.

    Raises:
        ValueError: si no hay modelos, o si `y_val` no tiene el mismo largo que las
            predicciones.
        TypeError: si algún modelo no expone `.predict`.
    """
    if len(models) == 0:
        raise ValueError("El ensemble necesita al menos un modelo")

    proba = _stack_predictions(models, X_val)
    y_true = np.asarray(y_val).ravel()

    if proba.shape[1] != len(y_true):
        raise ValueError(
            f"Las predicciones ({proba.shape[1]}) y las etiquetas ({len(y_true)}) "
            f"deben tener el mismo largo"
        )

    threshold = settings.CLASSIFICATION_THRESHOLD
    best_weights = tuple(1.0 / len(models) for _ in models)
    best_f1 = -1.0

    for point in _simplex_grid(len(models)):
        weights = np.asarray(point, dtype=float) / _GRID_DENOMINATOR
        combined = weights @ proba
        score = f1_score(y_true, (combined >= threshold).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_weights = tuple(round(float(w), 2) for w in weights)

    return best_weights
