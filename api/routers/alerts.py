"""Endpoints de focos de calor.

Procedencia de los datos
------------------------
Los focos que sirve este router provienen de una muestra estática en
`reports/metrics/alerts_sample.json`, para que el sistema se pueda ejecutar sin
credenciales de NASA FIRMS.

Con `FIRMS_MAP_KEY` configurada en `.env`, `src/data/download_firms.py` obtiene
los focos reales del servicio FIRMS con este mismo esquema de campos. Esa
descarga corre server-side: la MAP_KEY nunca debe llegar al navegador, y FIRMS
además no envía cabeceras CORS, así que el navegador no podría consultarlo
directamente aunque se quisiera.
"""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

from fastapi import APIRouter, HTTPException, Query, status

from api.schemas import Alert, AlertsResponse, AlertsStatsResponse, RegionStats
from src.config import settings

router = APIRouter(tags=["alertas"])

#: Un foco es crítico a partir de esta probabilidad.
CRITICAL_PROBABILITY = 0.90


@lru_cache(maxsize=1)
def _load_alerts() -> dict[str, Any]:
    """Lee la muestra de focos. Cacheado: el archivo no cambia en caliente."""
    path = settings.METRICS_DIR / "alerts_sample.json"
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró la muestra de focos en {path}. "
            f"Regenerar con: python scripts/export_metrics.py"
        )
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


@router.get("/alerts", response_model=AlertsResponse, summary="Listar focos de calor")
def list_alerts(
    region: str | None = Query(None, description="Filtrar por región exacta (ej. Junín)"),
    min_frp: float | None = Query(None, ge=0, description="FRP mínimo en megavatios"),
    min_prob: float | None = Query(None, ge=0.0, le=1.0, description="Probabilidad mínima"),
    limit: int = Query(100, ge=1, le=1000, description="Máximo de focos a devolver"),
) -> AlertsResponse:
    """Devuelve los focos detectados, ordenados por FRP descendente.

    Los filtros se combinan con AND. `criticas` cuenta los focos devueltos con
    probabilidad >= 0.90, es decir, se calcula después de filtrar.
    """
    try:
        data = _load_alerts()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc

    alerts = [Alert(**item) for item in data["alerts"]]

    if region is not None:
        # Comparación insensible a mayúsculas: "junín" y "Junín" son la misma región.
        alerts = [a for a in alerts if a.region.casefold() == region.casefold()]
    if min_frp is not None:
        alerts = [a for a in alerts if a.frp >= min_frp]
    if min_prob is not None:
        alerts = [a for a in alerts if a.probabilidad >= min_prob]

    alerts.sort(key=lambda a: a.frp, reverse=True)
    alerts = alerts[:limit]

    return AlertsResponse(
        alerts=alerts,
        total=len(alerts),
        criticas=sum(1 for a in alerts if a.probabilidad >= CRITICAL_PROBABILITY),
        last_pass=data["last_pass"],
        fuente=data["fuente"],
    )


@router.get("/alerts/stats", response_model=AlertsStatsResponse, summary="Agregados por región")
def alerts_stats() -> AlertsStatsResponse:
    """Totales de focos, FRP y probabilidad agrupados por región.

    Se declara antes que `/alerts/{alert_id}` a propósito: FastAPI resuelve las
    rutas en orden, y si el parametrizado fuera primero, "stats" se interpretaría
    como un identificador y devolvería 422.
    """
    try:
        data = _load_alerts()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc

    alerts = [Alert(**item) for item in data["alerts"]]

    regiones: list[RegionStats] = []
    for region in settings.REGIONS:
        grupo = [a for a in alerts if a.region == region]
        if not grupo:
            continue
        frps = [a.frp for a in grupo]
        regiones.append(
            RegionStats(
                region=region,
                total=len(grupo),
                criticas=sum(1 for a in grupo if a.probabilidad >= CRITICAL_PROBABILITY),
                frp_total=round(sum(frps), 2),
                frp_promedio=round(sum(frps) / len(frps), 2),
                frp_maximo=max(frps),
                probabilidad_promedio=round(sum(a.probabilidad for a in grupo) / len(grupo), 4),
            )
        )

    regiones.sort(key=lambda r: r.frp_total, reverse=True)

    return AlertsStatsResponse(
        regiones=regiones,
        total=len(alerts),
        criticas=sum(1 for a in alerts if a.probabilidad >= CRITICAL_PROBABILITY),
    )


@router.get(
    "/alerts/{alert_id}",
    response_model=Alert,
    summary="Detalle de un foco",
    responses={404: {"description": "El foco no existe"}},
)
def get_alert(alert_id: int) -> Alert:
    """Devuelve un foco por su identificador."""
    try:
        data = _load_alerts()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc

    for item in data["alerts"]:
        if item["id"] == alert_id:
            return Alert(**item)

    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND, detail=f"No existe el foco con id {alert_id}."
    )
