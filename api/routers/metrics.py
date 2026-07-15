"""Endpoints de métricas de evaluación.

Todos leen de `reports/metrics/*.json`, cuyos valores provienen de los informes
del proyecto. Cada archivo declara su procedencia en el campo `fuente`.

Estos endpoints no recalculan nada: sirven los resultados ya publicados. El
código que los produce a partir de predicciones reales está en
`src/evaluation/` y se ejecuta con `python scripts/export_metrics.py`.
"""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

from fastapi import APIRouter, HTTPException, status

from api.schemas import ConfusionMatrixResponse, MetricsResponse
from src.config import settings

router = APIRouter(tags=["métricas"])


@lru_cache(maxsize=16)
def _load(name: str) -> dict[str, Any]:
    """Lee un JSON de métricas por nombre de archivo (sin extensión)."""
    path = settings.METRICS_DIR / f"{name}.json"
    if not path.exists():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                f"No se encontró {path.name} en {settings.METRICS_DIR}. "
                f"Regenerar con: python scripts/export_metrics.py"
            ),
        )
    try:
        with path.open(encoding="utf-8") as fh:
            return json.load(fh)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"{path.name} tiene JSON inválido: {exc}",
        ) from exc


@router.get("/metrics", response_model=MetricsResponse, summary="Métricas globales")
def get_metrics() -> Any:
    """Métricas del modelo base, del ensemble y de la validación temporal 2023."""
    return _load("test_metrics")


@router.get("/metrics/confusion", response_model=ConfusionMatrixResponse, summary="Matriz de confusión")
def get_confusion() -> Any:
    """Matriz de confusión del conjunto de prueba (n=2,570), umbral 0.52.

    Devuelve dos juegos de métricas. `metricas_reportadas` son las cifras
    publicadas en el informe; `metricas_derivadas` son las que
    `src/evaluation/metrics.py` calcula a partir de esta misma matriz. Difieren
    hasta en 0.0012 por redondeo en el informe: el campo `nota_consistencia` lo
    explica.
    """
    return _load("confusion_matrix")


@router.get("/metrics/regions", summary="Desempeño por región")
def get_by_region() -> Any:
    """Métricas desagregadas por las cuatro regiones evaluadas."""
    return _load("por_region")


@router.get("/metrics/altitude", summary="Desempeño por altitud")
def get_by_altitude() -> Any:
    """Métricas desagregadas por rango altitudinal."""
    return _load("por_altitud")


@router.get("/metrics/season", summary="Desempeño por estación")
def get_by_season() -> Any:
    """Métricas desagregadas por estación climática."""
    return _load("por_estacion")


@router.get("/metrics/intensity", summary="Desempeño por intensidad (FRP)")
def get_by_intensity() -> Any:
    """Métricas desagregadas por rango de potencia radiativa."""
    return _load("por_intensidad")


@router.get("/metrics/thresholds", summary="Métricas por umbral")
def get_thresholds() -> Any:
    """Tabla del compromiso precision-recall según el umbral de decisión."""
    return _load("umbrales")


@router.get("/metrics/bootstrap", summary="Intervalos de confianza")
def get_bootstrap() -> Any:
    """Intervalos de confianza al 95% por bootstrapping (1,000 iteraciones)."""
    return _load("bootstrap_ci")


@router.get("/metrics/comparison", summary="Comparación con la literatura")
def get_comparison() -> Any:
    """Comparación con baselines propios y con trabajos publicados.

    Las cifras de literatura son referenciales: se obtuvieron sobre datasets
    distintos, no sobre el conjunto de prueba de este trabajo.
    """
    return _load("comparacion_literatura")


@router.get("/metrics/errors", summary="Análisis de errores")
def get_errors() -> Any:
    """Categorización de los 78 falsos negativos y los 72 falsos positivos."""
    return _load("analisis_errores")


@router.get("/metrics/benchmark", summary="Rendimiento computacional")
def get_benchmark() -> Any:
    """Latencia, throughput y memoria por plataforma de cómputo."""
    return _load("benchmark_computacional")
