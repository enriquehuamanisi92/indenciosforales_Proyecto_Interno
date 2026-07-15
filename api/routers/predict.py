"""Endpoints de clasificación de imágenes."""

from __future__ import annotations

import time

from fastapi import APIRouter, File, HTTPException, UploadFile, status

from api.schemas import BatchPredictionResponse, PredictionResponse
from api.services.model_loader import get_predictor
from api.services.preprocessing import ALLOWED_EXTENSIONS, MAX_UPLOAD_BYTES, prepare_upload
from src.config import settings

router = APIRouter(tags=["predicción"])

#: Máximo de archivos por lote. Cada imagen es 256×256×6 en float32 (1.5 MB en
#: memoria) y la inferencia es secuencial: un lote mayor bloquea el worker.
MAX_BATCH_SIZE = 20


def _confidence(probability: float, threshold: float) -> str:
    """Traduce la distancia al umbral en una etiqueta de confianza.

    Una probabilidad de 0.53 con umbral 0.52 es técnicamente "incendio", pero
    apenas: quien lea la respuesta merece saberlo sin tener que hacer la resta.
    """
    margin = abs(probability - threshold)
    if margin >= 0.30:
        return "alta"
    if margin >= 0.12:
        return "media"
    return "baja"


def _classify(content: bytes, filename: str) -> PredictionResponse:
    """Procesa una imagen y devuelve su predicción.

    Raises:
        ValueError: la imagen no se pudo leer o no cumple los requisitos.
    """
    tensor, warnings = prepare_upload(content, filename)
    predictor = get_predictor()

    started = time.perf_counter()
    probability = float(predictor.predict_proba(tensor)[0])
    elapsed_ms = (time.perf_counter() - started) * 1000

    threshold = settings.CLASSIFICATION_THRESHOLD
    return PredictionResponse(
        probability=round(probability, 6),
        label="incendio" if probability >= threshold else "no_incendio",
        threshold=threshold,
        confidence=_confidence(probability, threshold),
        inference_ms=round(elapsed_ms, 2),
        model_version=predictor.model_version,
        is_simulated=predictor.is_simulated,
        filename=filename,
        warnings=warnings,
    )


@router.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Clasificar una imagen",
    responses={
        400: {"description": "Imagen inválida, ilegible o con formato no admitido"},
        503: {"description": "El modelo no está disponible"},
    },
)
async def predict_one(file: UploadFile = File(..., description="GeoTIFF de 6 bandas, o PNG/JPG")):
    """Clasifica una imagen como incendio / no incendio.

    Acepta un GeoTIFF de 6 bandas (R, G, B, NIR, SWIR1, SWIR2), que es el formato
    con el que se entrenó el modelo, o un PNG/JPG, en cuyo caso las bandas
    infrarrojas se replican y la respuesta lo advierte en `warnings`.

    El campo `is_simulated` de la respuesta indica si la probabilidad proviene de
    inferencia real o del predictor simulado. Ver `api/services/model_loader.py`.

    Límites: {max_mb} MB por archivo, extensiones {exts}.
    """
    content = await file.read()
    try:
        return _classify(content, file.filename or "sin_nombre")
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except (ImportError, FileNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc


@router.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    summary="Clasificar varias imágenes",
    responses={400: {"description": "Lote vacío o demasiado grande"}},
)
async def predict_batch(files: list[UploadFile] = File(..., description="Hasta 20 imágenes")):
    """Clasifica un lote de imágenes.

    Un archivo defectuoso no invalida el lote: se procesa el resto y el archivo
    problemático aparece en `errores` con su motivo.
    """
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="No se recibió ningún archivo."
        )
    if len(files) > MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"El lote tiene {len(files)} archivos y el máximo es {MAX_BATCH_SIZE}.",
        )

    results: list[PredictionResponse] = []
    errores: list[dict[str, str]] = []

    for file in files:
        filename = file.filename or "sin_nombre"
        try:
            results.append(_classify(await file.read(), filename))
        except (ValueError, ImportError, FileNotFoundError) as exc:
            errores.append({"archivo": filename, "error": str(exc)})

    return BatchPredictionResponse(results=results, total=len(results), errores=errores)


# El docstring de predict_one se escribe con los límites reales para que /docs
# los muestre sin que haya que mantenerlos en dos sitios.
predict_one.__doc__ = (predict_one.__doc__ or "").format(
    max_mb=MAX_UPLOAD_BYTES // 1024 // 1024,
    exts=", ".join(sorted(ALLOWED_EXTENSIONS)),
)
