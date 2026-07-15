"""Tests del cálculo de métricas de evaluación (`src/evaluation/metrics.py`).

Verifican la aritmética real de las métricas, no el predictor simulado: todas las
entradas son vectores sintéticos con el resultado calculado a mano.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.config import settings
from src.evaluation.metrics import (
    evaluate_by_group,
    evaluate_predictions,
    metrics_from_confusion,
    save_metrics,
)


@pytest.fixture(scope="module")
def confusion_json() -> dict:
    """Contenido de `reports/metrics/confusion_matrix.json`.

    Los tests leen las cifras de aquí en vez de fijarlas en el código: así, si el
    JSON se desincroniza de lo que calcula `metrics.py`, los tests lo detectan.
    """
    path = settings.METRICS_DIR / "confusion_matrix.json"
    assert path.exists(), f"Falta el archivo de matriz de confusión: {path}"
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


# --------------------------------------------------------------------------- #
# El test clave: la matriz publicada en el Informe N° 3
# --------------------------------------------------------------------------- #


def test_reproduces_published_confusion_matrix(confusion_json: dict) -> None:
    """`metrics_from_confusion` reproduce las métricas derivadas de la matriz publicada.

    La matriz del Informe N° 3 es [[1598, 72], [78, 822]] sobre n=2,570. Este test
    comprueba, con tolerancia estricta (1e-4), que el código deriva de ella
    exactamente las cifras del campo `metricas_derivadas` del JSON, que son las
    aritméticamente correctas:

        accuracy    = 2420/2570 = 0.941634
        precision   =  822/894  = 0.919463
        recall      =  822/900  = 0.913333
        specificity = 1598/1670 = 0.956886
        f1_score    = 1644/1794 = 0.916388

    Los valores esperados se recalculan aquí desde los conteos como fracciones
    independientes, y además se contrastan contra el JSON: el test falla tanto si
    `metrics.py` calcula mal como si el JSON deja de reflejar lo que calcula.
    """
    desglose = confusion_json["desglose"]
    tn = desglose["true_negatives"]
    fp = desglose["false_positives"]
    fn = desglose["false_negatives"]
    tp = desglose["true_positives"]

    assert (tn, fp, fn, tp) == (1598, 72, 78, 822), (
        "La matriz del JSON ya no es la publicada en el Informe N° 3"
    )
    assert confusion_json["matrix"] == [[tn, fp], [fn, tp]], (
        "El campo 'matrix' y el campo 'desglose' del JSON no coinciden entre sí"
    )

    result = metrics_from_confusion(tn=tn, fp=fp, fn=fn, tp=tp)

    # Fracciones exactas, recalculadas aquí sin pasar por el código bajo prueba.
    esperado_exacto = {
        "accuracy": 2420 / 2570,
        "precision": 822 / 894,
        "recall": 822 / 900,
        "specificity": 1598 / 1670,
        "f1_score": 1644 / 1794,
        "fpr": 72 / 1670,
    }
    for nombre, valor in esperado_exacto.items():
        assert result[nombre] == pytest.approx(valor, abs=1e-12), (
            f"{nombre}: el código devolvió {result[nombre]}, la fracción exacta es {valor}"
        )

    # Y esas mismas cifras son las que el JSON publica como 'metricas_derivadas'.
    for nombre, valor in confusion_json["metricas_derivadas"].items():
        assert result[nombre] == pytest.approx(valor, abs=1e-4), (
            f"{nombre}: metrics.py devuelve {result[nombre]} pero el JSON declara "
            f"{valor} en 'metricas_derivadas'; el JSON está desincronizado del código"
        )


def test_derived_metrics_match_report_within_rounding(confusion_json: dict) -> None:
    """Las métricas derivadas coinciden con el informe salvo por su redondeo.

    Por qué la tolerancia es 0.002 y no 1e-3
    ----------------------------------------
    El Informe N° 3 publica accuracy=0.9428, precision=0.9183, recall=0.9133 y
    f1_score=0.9156, pero esas cifras NO se derivan todas de la matriz que el
    mismo informe publica:

        métrica      informe    derivada de la matriz    diferencia
        accuracy     0.9428     0.941634                 0.0012
        precision    0.9183     0.919463                 0.0012
        recall       0.9133     0.913333                 0.0000  (exacto)
        specificity  0.9569     0.956886                 0.0000  (exacto)
        f1_score     0.9156     0.916388                 0.0008

    Recall y specificity cuadran de forma exacta; accuracy, precision y f1_score
    se desvían 0.0012, 0.0012 y 0.0008. Una tolerancia de 1e-3 —la que pedía el
    plan original— es por tanto imposible de satisfacer para accuracy y precision,
    y no por un fallo del código: no existe ninguna matriz de enteros con n=2,570,
    900 positivos y 1,670 negativos que reproduzca a la vez accuracy=0.9428,
    precision=0.9183 y recall=0.9133. La discrepancia es un error de redondeo del
    informe.

    Se usa 0.002 para acotar la desviación por encima del máximo observado
    (0.0012) sin dejar de ser exigente: si el cálculo se rompiera de verdad, la
    diferencia sería de órdenes de magnitud mayores y el test fallaría igual. La
    discrepancia queda documentada, no tapada; ver el campo `nota_consistencia`
    del JSON y `metrics.py` como fuente de verdad del cálculo.
    """
    desglose = confusion_json["desglose"]
    derivadas = metrics_from_confusion(
        tn=desglose["true_negatives"],
        fp=desglose["false_positives"],
        fn=desglose["false_negatives"],
        tp=desglose["true_positives"],
    )
    reportadas = confusion_json["metricas_reportadas"]

    # Recall y specificity: coinciden exactamente con la precisión publicada (4 decimales).
    for nombre in ("recall", "specificity"):
        assert round(derivadas[nombre], 4) == reportadas[nombre], (
            f"{nombre} debería coincidir exactamente con el informe: "
            f"derivado {derivadas[nombre]:.6f} → {round(derivadas[nombre], 4)} "
            f"vs informe {reportadas[nombre]}"
        )

    # Accuracy, precision y f1: el informe las redondeó mal; se acota la desviación.
    for nombre in ("accuracy", "precision", "f1_score"):
        delta = abs(derivadas[nombre] - reportadas[nombre])
        assert delta <= 0.002, (
            f"{nombre} se desvía {delta:.4f} de la cifra publicada "
            f"({reportadas[nombre]}); derivado de la matriz: {derivadas[nombre]:.6f}. "
            f"Una desviación mayor a 0.002 ya no se explica por el redondeo del informe"
        )


# --------------------------------------------------------------------------- #
# Aritmética básica
# --------------------------------------------------------------------------- #


def test_metrics_from_known_confusion_matrix() -> None:
    """Matriz pequeña verificada a mano: TN=50, FP=10, FN=5, TP=35."""
    result = metrics_from_confusion(tn=50, fp=10, fn=5, tp=35)

    # accuracy = (35+50)/100 = 0.85
    assert result["accuracy"] == pytest.approx(0.85), "accuracy debería ser 85/100"
    # precision = 35/(35+10) = 0.7777...
    assert result["precision"] == pytest.approx(35 / 45), "precision debería ser 35/45"
    # recall = 35/(35+5) = 0.875
    assert result["recall"] == pytest.approx(0.875), "recall debería ser 35/40"
    # specificity = 50/(50+10) = 0.8333...
    assert result["specificity"] == pytest.approx(50 / 60), "specificity debería ser 50/60"
    # f1 = 2*35/(2*35+10+5) = 70/85
    assert result["f1_score"] == pytest.approx(70 / 85), "f1 debería ser 70/85"
    # fpr = 10/(10+50) = 0.1666...
    assert result["fpr"] == pytest.approx(10 / 60), "fpr debería ser 10/60"


def test_degenerate_all_negative_predictions_gives_zero_precision() -> None:
    """Si el modelo no predice ningún positivo, precision es 0.0 (ni NaN ni excepción).

    Es el caso degenerado que rompe una implementación ingenua: 0/0. La convención
    del proyecto es 0.0, documentada en `_safe_divide`.
    """
    result = metrics_from_confusion(tn=80, fp=0, fn=20, tp=0)

    assert result["precision"] == 0.0, "precision con cero predicciones positivas debe ser 0.0"
    assert not np.isnan(result["precision"]), "precision no puede ser NaN"
    assert result["recall"] == 0.0, "recall sin ningún TP debe ser 0.0"
    assert result["f1_score"] == 0.0, "f1 sin ningún TP debe ser 0.0"
    # Estas sí están bien definidas y deben seguir calculándose.
    assert result["accuracy"] == pytest.approx(0.8), "accuracy = 80/100 aunque no haya positivos"
    assert result["specificity"] == pytest.approx(1.0), "sin FP, la specificity es 1.0"


def test_degenerate_via_evaluate_predictions_does_not_raise() -> None:
    """El caso degenerado también se sostiene en el camino completo de evaluación."""
    y_true = np.array([0, 0, 0, 1, 1])
    # Todas las probabilidades por debajo del umbral: no se predice ningún positivo.
    y_proba = np.array([0.01, 0.02, 0.03, 0.10, 0.20])

    result = evaluate_predictions(y_true, y_proba)

    assert result["precision"] == 0.0, "precision debe degradar a 0.0, no lanzar ZeroDivisionError"
    assert result["confusion_matrix"] == [[3, 0], [2, 0]], (
        "la matriz debe reflejar 3 TN y 2 FN, sin positivos predichos"
    )


def test_single_class_present_does_not_explode() -> None:
    """Con una sola clase en `y_true`, las AUC no están definidas: se devuelven a 0.0.

    `roc_auc_score` lanzaría ValueError; el código lo previene y aun así entrega la
    matriz de confusión 2x2 completa gracias a `labels=[0, 1]`.
    """
    y_true = np.zeros(6, dtype=int)
    y_proba = np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.8])

    result = evaluate_predictions(y_true, y_proba)

    assert result["roc_auc"] == 0.0, "sin dos clases el AUC-ROC no se puede calcular: 0.0"
    assert result["pr_auc"] == 0.0, "sin dos clases el AUC-PR no se puede calcular: 0.0"
    assert result["fpr_curve"] == [], "no debe haber curva ROC con una sola clase"
    # 3 por debajo del umbral 0.52 → TN; 3 por encima → FP.
    assert result["confusion_matrix"] == [[3, 3], [0, 0]], (
        "la matriz debe seguir siendo 2x2 con 3 TN y 3 FP"
    )
    assert result["support"] == {"negativos": 6, "positivos": 0}


def test_evaluate_predictions_rejects_incompatible_shapes() -> None:
    """Formas incompatibles → ValueError, no un resultado silenciosamente erróneo."""
    y_true = np.array([0, 1, 1, 0])
    y_proba = np.array([0.1, 0.9, 0.8])

    with pytest.raises(ValueError, match="misma forma"):
        evaluate_predictions(y_true, y_proba)


def test_evaluate_predictions_rejects_empty_input() -> None:
    """Un vector vacío no es evaluable → ValueError."""
    with pytest.raises(ValueError, match="vacío"):
        evaluate_predictions(np.array([]), np.array([]))


def test_evaluate_predictions_honours_custom_threshold() -> None:
    """El umbral cambia la matriz: es el parámetro, no un valor fijo del código."""
    y_true = np.array([0, 0, 1, 1])
    y_proba = np.array([0.10, 0.55, 0.60, 0.95])

    con_052 = evaluate_predictions(y_true, y_proba, threshold=0.52)
    con_090 = evaluate_predictions(y_true, y_proba, threshold=0.90)

    # Con 0.52: 0.55 pasa a positivo (FP), ambos positivos se detectan.
    assert con_052["confusion_matrix"] == [[1, 1], [0, 2]]
    # Con 0.90: sólo 0.95 supera el umbral.
    assert con_090["confusion_matrix"] == [[2, 0], [1, 1]]
    assert con_090["threshold"] == 0.90


# --------------------------------------------------------------------------- #
# Desagregación por grupo
# --------------------------------------------------------------------------- #


def test_evaluate_by_group_with_synthetic_groups() -> None:
    """Dos grupos con desempeño conocido: uno perfecto, otro a medias.

    Grupo A: 3 positivos y 2 negativos, todos bien clasificados → F1 = 1.0.
    Grupo B: TP=1, FN=1, FP=1, TN=2 → precision = recall = F1 = 0.5, accuracy = 0.6.
    """
    y_true = np.array([1, 1, 1, 0, 0, 1, 1, 0, 0, 0])
    y_proba = np.array([0.9, 0.9, 0.9, 0.1, 0.1, 0.9, 0.1, 0.9, 0.1, 0.1])
    groups = ["A"] * 5 + ["B"] * 5

    df = evaluate_by_group(y_true, y_proba, groups)

    assert isinstance(df, pd.DataFrame)
    # Dos grupos + la fila de promedio.
    assert len(df) == 3, "se esperaban una fila por grupo más la del promedio"
    assert list(df["grupo"]) == ["A", "B", "__promedio__"], (
        "las filas deben venir ordenadas por F1 descendente, con el promedio al final"
    )

    fila_a = df[df["grupo"] == "A"].iloc[0]
    assert fila_a["f1_score"] == pytest.approx(1.0), "el grupo A está perfectamente clasificado"
    assert fila_a["accuracy"] == pytest.approx(1.0)
    assert fila_a["n_muestras"] == 5

    fila_b = df[df["grupo"] == "B"].iloc[0]
    assert fila_b["precision"] == pytest.approx(0.5), "grupo B: TP=1, FP=1 → precision 0.5"
    assert fila_b["recall"] == pytest.approx(0.5), "grupo B: TP=1, FN=1 → recall 0.5"
    assert fila_b["f1_score"] == pytest.approx(0.5)
    assert fila_b["accuracy"] == pytest.approx(0.6), "grupo B: 3 aciertos de 5"

    promedio = df[df["grupo"] == "__promedio__"].iloc[0]
    assert promedio["f1_score"] == pytest.approx(0.75), "promedio no ponderado de 1.0 y 0.5"
    assert promedio["n_muestras"] == 10, "el promedio suma las muestras de todos los grupos"


def test_evaluate_by_group_rejects_length_mismatch() -> None:
    """`groups` con longitud distinta a `y_true` → ValueError."""
    y_true = np.array([0, 1, 1, 0])
    y_proba = np.array([0.1, 0.9, 0.8, 0.2])

    with pytest.raises(ValueError, match="misma longitud"):
        evaluate_by_group(y_true, y_proba, ["A", "B"])


# --------------------------------------------------------------------------- #
# Serialización
# --------------------------------------------------------------------------- #


def test_save_metrics_serializes_numpy_types(tmp_path) -> None:
    """`save_metrics` convierte tipos de numpy: `json.dump` no los admite de fábrica.

    Sin `_to_serializable`, esto fallaría con "Object of type ndarray is not JSON
    serializable".
    """
    destino = tmp_path / "sub" / "metricas.json"
    metricas = {
        "accuracy": np.float64(0.9416),
        "n_muestras": np.int64(2570),
        "confusion_matrix": np.array([[1598, 72], [78, 822]]),
        "fpr_curve": [np.float32(0.0), np.float32(0.5), np.float32(1.0)],
        "anidado": {"pesos": np.array([0.35, 0.33, 0.32])},
    }

    ruta = save_metrics(metricas, destino)

    assert ruta.exists(), "save_metrics debe crear el archivo y los directorios intermedios"
    with ruta.open(encoding="utf-8") as fh:
        cargado = json.load(fh)

    assert cargado["accuracy"] == pytest.approx(0.9416)
    assert cargado["n_muestras"] == 2570
    assert isinstance(cargado["n_muestras"], int), "np.int64 debe salir como int nativo"
    assert cargado["confusion_matrix"] == [[1598, 72], [78, 822]], (
        "el np.ndarray debe serializarse como lista anidada"
    )
    assert cargado["fpr_curve"] == pytest.approx([0.0, 0.5, 1.0])
    assert cargado["anidado"]["pesos"] == pytest.approx([0.35, 0.33, 0.32]), (
        "los arrays anidados dentro de diccionarios también deben convertirse"
    )


def test_save_metrics_roundtrip_from_evaluate_predictions(tmp_path) -> None:
    """El resultado real de `evaluate_predictions` se serializa sin intervención manual.

    Es el caso que importa: ese diccionario trae curvas ROC/PR como listas de
    flotantes de numpy.
    """
    rng = np.random.default_rng(7)
    y_true = np.concatenate([np.zeros(30, dtype=int), np.ones(30, dtype=int)])
    y_proba = np.concatenate([rng.uniform(0.0, 0.4, 30), rng.uniform(0.6, 1.0, 30)])

    resultado = evaluate_predictions(y_true, y_proba)
    ruta = save_metrics(resultado, tmp_path / "eval.json")

    with ruta.open(encoding="utf-8") as fh:
        cargado = json.load(fh)

    assert cargado["confusion_matrix"] == [[30, 0], [0, 30]], (
        "con datos separables la clasificación debe ser perfecta"
    )
    assert cargado["roc_auc"] == pytest.approx(1.0)
