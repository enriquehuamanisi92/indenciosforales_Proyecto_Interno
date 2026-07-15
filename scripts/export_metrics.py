#!/usr/bin/env python
"""Regenera los JSON de `reports/metrics/` a partir de predicciones reales.

Estado actual
-------------
Los archivos que hay ahora en `reports/metrics/` **no** los produjo este script:
sus valores provienen de los informes ya entregados del proyecto, y cada archivo
lo declara en su campo `fuente`.

Este script existe para el día en que haya predicciones reales. Cuando existan
`data/processed/test/X.npy` e `y.npy` y un modelo entrenado en `models/`,
recalcula todas las tablas con el código de `src/evaluation/` y sobrescribe los
JSON. Hasta entonces, ejecutarlo sin `--force` no toca nada y explica qué falta.

Uso::

    python scripts/export_metrics.py            # comprueba qué se puede regenerar
    python scripts/export_metrics.py --force    # regenera (requiere datos + modelo)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Permite ejecutar el script directamente, sin instalar el paquete.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from src.config import settings  # noqa: E402
from src.evaluation.bootstrap_ci import bootstrap_metrics  # noqa: E402
from src.evaluation.metrics import evaluate_predictions, save_metrics  # noqa: E402
from src.evaluation.threshold_search import find_optimal_threshold, threshold_table  # noqa: E402

# Archivos que este script sabe regenerar a partir de (y_true, y_pred_proba).
REGENERABLE = ("test_metrics.json", "confusion_matrix.json", "umbrales.json", "bootstrap_ci.json")

# Archivos que necesitan metadatos por muestra (región, altitud, estación, FRP)
# que no están en el conjunto de prueba serializado.
NEEDS_METADATA = ("por_region.json", "por_altitud.json", "por_estacion.json", "por_intensidad.json")

# Archivos que no se derivan de predicciones: vienen de los informes.
FROM_REPORTS = ("comparacion_literatura.json", "analisis_errores.json", "benchmark_computacional.json")


def _test_set_paths() -> tuple[Path, Path]:
    """Rutas del conjunto de prueba serializado por `src/data/build_dataset.py`."""
    test_dir = settings.DATA_PROCESSED / "test"
    return test_dir / "X.npy", test_dir / "y.npy"


def check() -> bool:
    """Informa si hay datos y modelo suficientes para regenerar. No escribe nada."""
    x_path, y_path = _test_set_paths()
    predictor_ok = not settings.USE_MOCK_MODEL
    data_ok = x_path.exists() and y_path.exists()

    print("Comprobación de requisitos para regenerar las métricas\n")
    print(f"  Conjunto de prueba  {x_path}")
    print(f"                      {'ENCONTRADO' if data_ok else 'NO ENCONTRADO'}")
    print(f"  Modelo entrenado    USE_MOCK_MODEL={settings.USE_MOCK_MODEL}")
    print(f"                      {'OK' if predictor_ok else 'en modo simulación'}")
    print()

    if not data_ok:
        print("  Falta el conjunto de prueba. Generarlo con:")
        print("    python -m src.data.build_dataset")
        print()
    if not predictor_ok:
        print("  El predictor está en modo simulación. Regenerar las métricas desde")
        print("  un modelo simulado produciría números sin significado, así que el")
        print("  script se niega. Para usar el modelo real:")
        print("    1. Colocar cnn_incendios_andes.h5 en models/")
        print("    2. USE_MOCK_MODEL=false en .env")
        print()

    if data_ok and predictor_ok:
        print("  Todo listo. Ejecutar con --force para regenerar.")
        return True

    print("Los JSON vigentes en reports/metrics/ provienen de los informes del")
    print("proyecto (ver el campo 'fuente' de cada archivo) y no se han modificado.")
    return False


def regenerate() -> None:
    """Recalcula y sobrescribe los JSON regenerables."""
    from api.services.model_loader import get_predictor

    x_path, y_path = _test_set_paths()
    if not (x_path.exists() and y_path.exists()):
        raise FileNotFoundError(
            f"No se encontró el conjunto de prueba en {x_path.parent}. "
            f"Generarlo con: python -m src.data.build_dataset"
        )

    predictor = get_predictor()
    if predictor.is_simulated:
        raise RuntimeError(
            "El predictor está en modo simulación. Regenerar las métricas desde un "
            "predictor simulado produciría cifras sin significado. Configurar "
            "USE_MOCK_MODEL=false y colocar los pesos en models/."
        )

    print(f"Cargando conjunto de prueba desde {x_path.parent}...")
    x_test = np.load(x_path)
    y_test = np.load(y_path)
    print(f"  {x_test.shape[0]:,} muestras")

    print("Ejecutando inferencia...")
    y_proba = np.asarray(predictor.predict_proba(x_test)).ravel()

    print("Calculando métricas...")
    results = evaluate_predictions(y_test, y_proba)
    best_threshold, _ = find_optimal_threshold(y_test, y_proba, metric="f1")
    table = threshold_table(y_test, y_proba)
    ci = bootstrap_metrics(y_test, y_proba, n_iterations=1000)

    fuente = f"Regenerado por scripts/export_metrics.py · modelo {predictor.model_version}"

    save_metrics(
        {
            "modelo_base": {
                "accuracy": results["accuracy"],
                "precision": results["precision"],
                "recall": results["recall"],
                "specificity": results["specificity"],
                "f1_score": results["f1_score"],
                "auc_roc": results["roc_auc"],
                "auc_pr": results["pr_auc"],
                "umbral_optimo": best_threshold,
                "n_muestras": results["n_muestras"],
            },
            "fuente": fuente,
            "conjunto": "prueba independiente",
        },
        settings.METRICS_DIR / "test_metrics.json",
    )

    tn, fp, fn, tp = (
        results["confusion_matrix"][0][0],
        results["confusion_matrix"][0][1],
        results["confusion_matrix"][1][0],
        results["confusion_matrix"][1][1],
    )
    save_metrics(
        {
            "labels": ["No incendio", "Incendio"],
            "matrix": results["confusion_matrix"],
            "desglose": {
                "true_negatives": tn, "false_positives": fp,
                "false_negatives": fn, "true_positives": tp,
            },
            "n_muestras": results["n_muestras"],
            "umbral": results["threshold"],
            "metricas_derivadas": {
                k: results[k]
                for k in ("accuracy", "precision", "recall", "specificity", "f1_score", "fpr")
            },
            "fuente": fuente,
        },
        settings.METRICS_DIR / "confusion_matrix.json",
    )

    save_metrics(
        {"umbrales": table.to_dict("records"), "umbral_optimo": best_threshold, "fuente": fuente},
        settings.METRICS_DIR / "umbrales.json",
    )

    save_metrics(
        {"metricas": [{"metrica": k, **v} for k, v in ci.items() if k != "_meta"],
         **ci["_meta"], "fuente": fuente},
        settings.METRICS_DIR / "bootstrap_ci.json",
    )

    print(f"\nRegenerados {len(REGENERABLE)} archivos en {settings.METRICS_DIR}")
    print("\nNo regenerados (requieren metadatos por muestra que el conjunto de")
    print("prueba serializado no incluye — región, altitud, estación, FRP):")
    for name in NEEDS_METADATA:
        print(f"  · {name}")
    print("\nNo regenerables (provienen de los informes, no de predicciones):")
    for name in FROM_REPORTS:
        print(f"  · {name}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Regenera los JSON de métricas desde predicciones reales.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Regenera de verdad. Sin este flag sólo comprueba los requisitos.",
    )
    args = parser.parse_args()

    if not args.force:
        check()
        return 0

    try:
        regenerate()
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
