"""Tests de la búsqueda de umbral óptimo (`src/evaluation/threshold_search.py`).

El barrido del Anexo 7.2 recorre 0.1–0.9 con paso 0.01. Los tests comprueban la
cobertura real del barrido, el criterio de selección y las validaciones.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation.threshold_search import find_optimal_threshold, threshold_table


@pytest.fixture
def separable_data() -> tuple[np.ndarray, np.ndarray]:
    """Probabilidades linealmente separables con la frontera justo en 0.5.

    Los negativos llegan justo hasta 0.48 y los positivos arrancan justo en 0.52,
    así que sólo los umbrales de (0.48, 0.52] clasifican perfectamente. El óptimo
    tiene que caer ahí, cerca de 0.5.

    Se usa `linspace` y no un generador aleatorio para que los extremos —0.48 y
    0.52— sean exactos y el umbral esperado sea deducible a mano en vez de
    depender del máximo que salga en la muestra.
    """
    negativos = np.linspace(0.02, 0.48, 200)
    positivos = np.linspace(0.52, 0.98, 150)

    y_true = np.concatenate([np.zeros(200, dtype=int), np.ones(150, dtype=int)])
    y_proba = np.concatenate([negativos, positivos])
    return y_true, y_proba


def test_optimal_threshold_on_separable_data_is_near_half(separable_data) -> None:
    """Con datos separables en 0.5, el umbral óptimo cae cerca de 0.5.

    Cualquier umbral de (0.48, 0.52] logra F1 = 1.0; ante empates el código elige
    el más bajo, que es el conservador (prefiere no dejar pasar incendios).
    """
    y_true, y_proba = separable_data

    umbral, historial = find_optimal_threshold(y_true, y_proba, metric="f1")

    assert 0.45 <= umbral <= 0.55, (
        f"el umbral óptimo debía caer cerca de la frontera 0.5, se obtuvo {umbral}"
    )

    fila = next(row for row in historial if row["threshold"] == pytest.approx(umbral))
    assert fila["f1_score"] == pytest.approx(1.0), (
        "en el umbral óptimo los datos separables deben clasificarse perfectamente"
    )
    assert fila["precision"] == pytest.approx(1.0)
    assert fila["recall"] == pytest.approx(1.0)


def test_lowest_threshold_wins_on_ties(separable_data) -> None:
    """Ante F1 empatado gana el umbral más bajo del rango perfecto.

    El negativo más alto vale exactamente 0.48, así que con umbral 0.48 todavía
    se cuela un falso positivo y 0.49 es el primer umbral del barrido que separa
    sin error. Es un criterio explícito del código, no un accidente.
    """
    y_true, y_proba = separable_data

    umbral, _ = find_optimal_threshold(y_true, y_proba, metric="f1")

    assert umbral == pytest.approx(0.49), (
        f"el primer umbral del barrido con F1=1.0 es 0.49, se eligió {umbral}"
    )


def test_sweep_covers_the_documented_range(separable_data) -> None:
    """El barrido por defecto cubre 0.1–0.9 con paso 0.01: 81 puntos exactos."""
    y_true, y_proba = separable_data

    _, historial = find_optimal_threshold(y_true, y_proba)

    assert len(historial) == 81, (
        f"de 0.1 a 0.9 con paso 0.01 salen 81 umbrales, el historial tiene {len(historial)}"
    )

    umbrales = [row["threshold"] for row in historial]
    assert umbrales[0] == pytest.approx(0.10), "el barrido debe empezar en 0.10"
    assert umbrales[-1] == pytest.approx(0.90), "el barrido debe terminar en 0.90"
    assert umbrales == sorted(umbrales), "los umbrales deben venir en orden creciente"

    # El paso es constante y de 0.01, sin acumular error de coma flotante.
    diferencias = np.diff(umbrales)
    assert np.allclose(diferencias, 0.01), "el paso del barrido debe ser 0.01 en todo el rango"
    assert 0.52 in [pytest.approx(u) for u in umbrales], (
        "el umbral 0.52 del informe debe estar entre los evaluados"
    )


def test_history_entries_expose_all_metrics(separable_data) -> None:
    """Cada entrada del historial trae el umbral y todas sus métricas."""
    y_true, y_proba = separable_data

    _, historial = find_optimal_threshold(y_true, y_proba)

    esperadas = {
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1_score",
        "fpr",
    }
    assert set(historial[0]) == esperadas, (
        f"faltan métricas en el historial: {esperadas - set(historial[0])}"
    )


def test_custom_range_changes_the_sweep(separable_data) -> None:
    """`start`, `stop` y `step` mandan sobre el barrido: no están fijos en el código."""
    y_true, y_proba = separable_data

    _, historial = find_optimal_threshold(y_true, y_proba, start=0.2, stop=0.6, step=0.05)

    umbrales = [row["threshold"] for row in historial]
    assert len(umbrales) == 9, "de 0.2 a 0.6 con paso 0.05 salen 9 umbrales"
    assert umbrales[0] == pytest.approx(0.20)
    assert umbrales[-1] == pytest.approx(0.60)


def test_recall_criterion_prefers_lower_threshold_than_precision() -> None:
    """Optimizar recall o precision lleva a umbrales opuestos.

    Maximizar recall empuja el umbral hacia abajo (detectarlo todo); maximizar
    precision lo empuja hacia arriba (no equivocarse). Si ambos criterios dieran
    lo mismo, la métrica no se estaría usando.
    """
    rng = np.random.default_rng(5)
    y_true = np.concatenate([np.zeros(100, dtype=int), np.ones(100, dtype=int)])
    y_proba = np.concatenate([rng.uniform(0.0, 0.7, 100), rng.uniform(0.3, 1.0, 100)])

    umbral_recall, _ = find_optimal_threshold(y_true, y_proba, metric="recall")
    umbral_precision, _ = find_optimal_threshold(y_true, y_proba, metric="precision")

    assert umbral_recall < umbral_precision, (
        f"maximizar recall debería dar un umbral más bajo que maximizar precision: "
        f"recall={umbral_recall}, precision={umbral_precision}"
    )


def test_metric_aliases_are_equivalent(separable_data) -> None:
    """'f1' es alias de 'f1_score' y 'acc' de 'accuracy': dan el mismo resultado."""
    y_true, y_proba = separable_data

    por_alias, _ = find_optimal_threshold(y_true, y_proba, metric="f1")
    por_nombre, _ = find_optimal_threshold(y_true, y_proba, metric="f1_score")
    assert por_alias == por_nombre, "'f1' y 'f1_score' deben ser el mismo criterio"

    acc_alias, _ = find_optimal_threshold(y_true, y_proba, metric="acc")
    acc_nombre, _ = find_optimal_threshold(y_true, y_proba, metric="accuracy")
    assert acc_alias == acc_nombre, "'acc' y 'accuracy' deben ser el mismo criterio"


@pytest.mark.parametrize("metric", ["auc", "roc_auc", "exactitud", "", "F1_SCORE"])
def test_invalid_metric_raises(separable_data, metric: str) -> None:
    """Una métrica no soportada → ValueError con la lista de opciones válidas."""
    y_true, y_proba = separable_data

    with pytest.raises(ValueError, match="no soportada"):
        find_optimal_threshold(y_true, y_proba, metric=metric)


@pytest.mark.parametrize(
    "start, stop",
    [
        (0.9, 0.1),  # start > stop
        (0.5, 0.5),  # start == stop
        (-0.1, 0.9),  # start fuera de [0,1]
        (0.1, 1.5),  # stop fuera de [0,1]
    ],
)
def test_invalid_range_raises(separable_data, start: float, stop: float) -> None:
    """Un rango inválido → ValueError; se exige 0 <= start < stop <= 1."""
    y_true, y_proba = separable_data

    with pytest.raises(ValueError, match="Rango inválido"):
        find_optimal_threshold(y_true, y_proba, start=start, stop=stop)


@pytest.mark.parametrize("step", [0.0, -0.01])
def test_invalid_step_raises(separable_data, step: float) -> None:
    """Un paso no positivo haría infinito el barrido → ValueError."""
    y_true, y_proba = separable_data

    with pytest.raises(ValueError, match="paso debe ser positivo"):
        find_optimal_threshold(y_true, y_proba, step=step)


def test_mismatched_shapes_raise(separable_data) -> None:
    """`y_true` y `y_pred_proba` de distinto largo → ValueError."""
    y_true, y_proba = separable_data

    with pytest.raises(ValueError, match="misma forma"):
        find_optimal_threshold(y_true, y_proba[:-1])


# --------------------------------------------------------------------------- #
# threshold_table
# --------------------------------------------------------------------------- #


def test_threshold_table_returns_one_row_per_threshold(separable_data) -> None:
    """`threshold_table` devuelve exactamente una fila por umbral pedido."""
    y_true, y_proba = separable_data
    umbrales = (0.30, 0.40, 0.52, 0.60, 0.70, 0.80)

    tabla = threshold_table(y_true, y_proba, thresholds=umbrales)

    assert isinstance(tabla, pd.DataFrame)
    assert len(tabla) == len(umbrales), (
        f"se pidieron {len(umbrales)} umbrales y la tabla tiene {len(tabla)} filas"
    )
    assert list(tabla["umbral"]) == pytest.approx(list(umbrales)), (
        "los umbrales deben salir en el mismo orden en que se pidieron"
    )
    for columna in ("precision", "recall", "f1_score", "accuracy", "fpr"):
        assert columna in tabla.columns, f"falta la columna '{columna}' en la tabla"


def test_threshold_table_default_thresholds_match_the_report(separable_data) -> None:
    """Sin argumentos, la tabla usa los 6 umbrales de la Tabla 5 del Anexo 1."""
    y_true, y_proba = separable_data

    tabla = threshold_table(y_true, y_proba)

    assert list(tabla["umbral"]) == pytest.approx([0.30, 0.40, 0.52, 0.60, 0.70, 0.80])


def test_threshold_table_shows_precision_recall_tradeoff() -> None:
    """Al subir el umbral la precision no baja y el recall no sube.

    Es el compromiso que documenta la Tabla 5: pedir más confianza detecta menos
    incendios pero se equivoca menos.
    """
    rng = np.random.default_rng(99)
    y_true = np.concatenate([np.zeros(150, dtype=int), np.ones(150, dtype=int)])
    y_proba = np.concatenate([rng.uniform(0.0, 0.75, 150), rng.uniform(0.25, 1.0, 150)])

    tabla = threshold_table(y_true, y_proba, thresholds=(0.30, 0.50, 0.70, 0.90))

    recalls = list(tabla["recall"])
    precisions = list(tabla["precision"])

    assert recalls == sorted(recalls, reverse=True), (
        f"el recall debe ser monótono decreciente al subir el umbral: {recalls}"
    )
    assert precisions == sorted(precisions), (
        f"la precision debe ser monótona creciente al subir el umbral: {precisions}"
    )


def test_threshold_table_single_threshold_matches_manual_count() -> None:
    """Una fila con conteos verificados a mano: el cálculo no es una caja negra."""
    y_true = np.array([0, 0, 0, 1, 1, 1, 1])
    y_proba = np.array([0.10, 0.20, 0.60, 0.30, 0.55, 0.80, 0.90])

    # Con umbral 0.52 → predichos positivos: 0.60 (FP), 0.55, 0.80, 0.90 (TP).
    # TP=3, FP=1, FN=1 (el 0.30), TN=2.
    tabla = threshold_table(y_true, y_proba, thresholds=(0.52,))
    fila = tabla.iloc[0]

    assert fila["precision"] == pytest.approx(3 / 4), "TP=3, FP=1 → precision 0.75"
    assert fila["recall"] == pytest.approx(3 / 4), "TP=3, FN=1 → recall 0.75"
    assert fila["accuracy"] == pytest.approx(5 / 7), "5 aciertos de 7"
    assert fila["f1_score"] == pytest.approx(0.75)
    assert fila["fpr"] == pytest.approx(1 / 3), "FP=1, TN=2 → FPR 1/3"
