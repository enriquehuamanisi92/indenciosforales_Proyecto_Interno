"""Servicio de inferencia SIDIF-Andes.

Levantar con::

    uvicorn api.main:app --reload

Documentación interactiva en http://localhost:8000/docs
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routers import alerts, metrics, predict
from api.schemas import HealthResponse
from api.services.model_loader import get_predictor
from src.config import settings

DESCRIPTION = """
API del **Sistema de Detección de Incendios Forestales en los Andes del Perú**
(SIDIF-Andes).

Expone el modelo de clasificación, los focos de calor detectados y las métricas
de evaluación reportadas en los informes del proyecto.

### ⚠️ Modo simulación

Cuando `USE_MOCK_MODEL=true` (el valor por defecto de este repositorio), la
inferencia **no es real**: `api/services/model_loader.py` instancia un predictor
simulado, porque los pesos entrenados y el dataset de 10.5 TB no se distribuyen
aquí. El endpoint `GET /api/health` y cada respuesta de `POST /api/predict`
declaran esta condición en el campo `is_simulated`.

El pipeline de datos, la arquitectura de la red, el ensemble, el
post-procesamiento espacial y el cálculo de métricas son código real.
"""

TAGS_METADATA = [
    {"name": "sistema", "description": "Estado del servicio."},
    {"name": "predicción", "description": "Clasificación de imágenes satelitales."},
    {"name": "alertas", "description": "Focos de calor detectados y sus agregados."},
    {"name": "métricas", "description": "Resultados de la evaluación del modelo."},
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Precarga el predictor al arrancar.

    Sin esto, la primera petición a /predict pagaría la carga del modelo y
    parecería lentísima. Si falla, el API arranca igual y /health lo reporta:
    es preferible un servicio que sabe decir qué le pasa a uno que no arranca.
    """
    try:
        predictor = get_predictor()
        app.state.model_loaded = True
        app.state.model_error = None
        mode = "SIMULACIÓN" if predictor.is_simulated else "modelo entrenado"
        print(f"[SIDIF] Predictor cargado: {type(predictor).__name__} — modo: {mode}")
    except Exception as exc:
        app.state.model_loaded = False
        app.state.model_error = str(exc)
        print(f"[SIDIF] No se pudo cargar el predictor: {exc}")
    yield


app = FastAPI(
    title="SIDIF-Andes API",
    description=DESCRIPTION,
    version=settings.MODEL_VERSION,
    openapi_tags=TAGS_METADATA,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

app.include_router(predict.router, prefix="/api")
app.include_router(alerts.router, prefix="/api")
app.include_router(metrics.router, prefix="/api")


@app.get("/api/health", response_model=HealthResponse, tags=["sistema"])
def health() -> HealthResponse:
    """Estado del servicio y del modelo.

    `is_simulated` indica si la inferencia proviene del predictor simulado. El
    frontend lo consulta al arrancar para mostrar el distintivo de modo
    simulación.
    """
    try:
        predictor = get_predictor()
        loaded = True
        is_simulated = predictor.is_simulated
        model_version = predictor.model_version
    except Exception:
        loaded = False
        is_simulated = settings.USE_MOCK_MODEL
        model_version = settings.MODEL_VERSION

    return HealthResponse(
        status="ok" if loaded else "degraded",
        model_loaded=loaded,
        is_simulated=is_simulated,
        model_version=model_version,
        threshold=settings.CLASSIFICATION_THRESHOLD,
        version=settings.MODEL_VERSION,
    )


@app.get("/", include_in_schema=False)
def root() -> dict[str, str]:
    """Raíz: apunta a la documentación."""
    return {
        "servicio": "SIDIF-Andes API",
        "version": settings.MODEL_VERSION,
        "documentacion": "/docs",
        "salud": "/api/health",
    }
