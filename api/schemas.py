"""Esquemas Pydantic del API.

Definen el contrato entre el backend y el frontend. Todo lo que sale del API
pasa por aquí, así que `/docs` documenta el sistema completo sin escribir una
línea de documentación aparte.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

# --------------------------------------------------------------------- Salud


class HealthResponse(BaseModel):
    """Estado del servicio."""

    status: Literal["ok", "degraded"] = Field(description="Estado general del servicio")
    model_loaded: bool = Field(description="True si el predictor se instanció correctamente")
    is_simulated: bool = Field(
        description=(
            "True si la inferencia es simulada (USE_MOCK_MODEL=true). En ese modo "
            "las probabilidades NO provienen de inferencia real sobre las bandas "
            "espectrales. Ver api/services/model_loader.py."
        )
    )
    model_version: str = Field(description="Versión del modelo en servicio")
    threshold: float = Field(description="Umbral de clasificación aplicado")
    version: str = Field(description="Versión del API")


# ----------------------------------------------------------------- Predicción


class PredictionResponse(BaseModel):
    """Resultado de clasificar una imagen."""

    probability: float = Field(ge=0.0, le=1.0, description="Probabilidad de incendio")
    label: Literal["incendio", "no_incendio"] = Field(description="Clase asignada según el umbral")
    threshold: float = Field(description="Umbral aplicado para decidir la clase")
    confidence: Literal["alta", "media", "baja"] = Field(
        description="Confianza cualitativa, según la distancia de la probabilidad al umbral"
    )
    inference_ms: float = Field(description="Tiempo de inferencia en milisegundos")
    model_version: str = Field(description="Versión del modelo que produjo la predicción")
    is_simulated: bool = Field(
        description="True si la predicción proviene del predictor simulado, no del modelo entrenado"
    )
    filename: str = Field(description="Nombre del archivo enviado")
    warnings: list[str] = Field(
        default_factory=list,
        description="Avisos sobre la imagen (bandas replicadas, reescalado, píxeles sin dato)",
    )


class BatchPredictionResponse(BaseModel):
    """Resultado de clasificar varias imágenes de una vez."""

    results: list[PredictionResponse]
    total: int = Field(description="Número de imágenes procesadas con éxito")
    errores: list[dict[str, str]] = Field(
        default_factory=list, description="Archivos que no se pudieron procesar, con su motivo"
    )


# --------------------------------------------------------------------- Alertas


class Alert(BaseModel):
    """Foco de calor detectado."""

    id: int
    region: str
    distrito: str
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    frp: float = Field(ge=0, description="Fire Radiative Power en megavatios")
    timestamp: str = Field(description="Momento de la pasada satelital (ISO 8601)")
    hora: str = Field(description="Hora local de la detección (HH:MM)")
    probabilidad: float = Field(ge=0.0, le=1.0)
    plataforma: Literal["MODIS", "VIIRS", "Sentinel-2"]
    altitud_msnm: int
    ndvi: float
    temperatura_c: float
    confianza: Literal["alta", "media", "baja"]
    daynight: Literal["D", "N"]


class AlertsResponse(BaseModel):
    """Listado de focos."""

    alerts: list[Alert]
    total: int = Field(description="Número de focos devueltos tras aplicar los filtros")
    criticas: int = Field(description="Focos con probabilidad >= 0.90")
    last_pass: str = Field(description="Última pasada satelital procesada (ISO 8601)")
    fuente: str = Field(description="Procedencia de los datos")


class RegionStats(BaseModel):
    """Agregados de una región."""

    region: str
    total: int
    criticas: int
    frp_total: float
    frp_promedio: float
    frp_maximo: float
    probabilidad_promedio: float


class AlertsStatsResponse(BaseModel):
    """Agregados por región."""

    regiones: list[RegionStats]
    total: int
    criticas: int


# --------------------------------------------------------------------- Métricas


class ModelMetrics(BaseModel):
    """Métricas escalares de un modelo."""

    accuracy: float
    precision: float
    recall: float
    f1_score: float
    specificity: float | None = None
    auc_roc: float | None = None
    auc_pr: float | None = None
    umbral_optimo: float | None = None
    n_muestras: int | None = None


class MetricsResponse(BaseModel):
    """Métricas globales del sistema."""

    modelo_base: ModelMetrics
    ensemble: dict
    ensemble_postprocesado: dict
    validacion_temporal_2023: dict
    fuente: str
    conjunto: str
    nota_consistencia: str | None = None


class ConfusionMatrixResponse(BaseModel):
    """Matriz de confusión y las métricas que se derivan de ella."""

    labels: list[str]
    matrix: list[list[int]]
    desglose: dict[str, int]
    n_muestras: int
    n_positivos: int
    n_negativos: int
    umbral: float
    metricas_reportadas: dict[str, float]
    metricas_derivadas: dict[str, float]
    fuente: str
    nota_consistencia: str


class RegionMetrics(BaseModel):
    """Desempeño en una región."""

    region: str
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    n_muestras: int


class ThresholdRow(BaseModel):
    """Una fila de la tabla de umbrales."""

    umbral: float
    precision: float
    recall: float
    f1_score: float
    accuracy: float
    fpr: float
    optimo: bool
