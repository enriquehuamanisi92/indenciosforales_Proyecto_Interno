"""Preparación de las imágenes que llegan al endpoint de predicción.

Convierte lo que suba el usuario —un GeoTIFF multibanda o un PNG/JPG cualquiera—
en el tensor `(256, 256, 6)` normalizado que espera el modelo.

Las funciones devuelven una lista de advertencias en español junto al array. El
endpoint las propaga al cliente en el campo `warnings`: si una imagen entra en
condiciones distintas a las del entrenamiento, quien la envió tiene que
enterarse, porque la predicción vale menos.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.config import settings

__all__ = ["ALLOWED_EXTENSIONS", "MAX_UPLOAD_BYTES", "load_image", "preprocess", "prepare_upload"]

#: Extensiones admitidas por el endpoint de predicción.
ALLOWED_EXTENSIONS = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}

#: Tamaño máximo aceptado (50 MB).
MAX_UPLOAD_BYTES = 50 * 1024 * 1024

# Índices de las 6 bandas esperadas: R, G, B, NIR, SWIR1, SWIR2.
_RGB_BANDS = 3


def _read_geotiff(content: bytes) -> tuple[np.ndarray, list[str]]:
    """Lee un GeoTIFF multibanda y lo devuelve como `(alto, ancho, bandas)`."""
    try:
        import rasterio
        from rasterio.io import MemoryFile
    except ImportError as exc:
        raise ImportError(
            "rasterio es necesario para leer archivos GeoTIFF. "
            "Instalar con: pip install -r requirements-geo.txt, "
            "o subir la imagen en formato PNG/JPG."
        ) from exc

    warnings: list[str] = []
    with MemoryFile(content) as memfile:
        with memfile.open() as dataset:
            # rasterio entrega (bandas, alto, ancho); el modelo espera las bandas al final.
            arr = dataset.read().astype(np.float32).transpose(1, 2, 0)
            if dataset.crs is None:
                warnings.append(
                    "El GeoTIFF no declara sistema de referencia (CRS). "
                    "La imagen se procesa igual, pero no se puede georreferenciar la detección."
                )
    return arr, warnings


def _read_pillow(content: bytes) -> tuple[np.ndarray, list[str]]:
    """Lee un PNG/JPG y lo devuelve como `(alto, ancho, bandas)`."""
    with Image.open(io.BytesIO(content)) as img:
        img = img.convert("RGB")
        arr = np.asarray(img, dtype=np.float32)
    return arr, []


def load_image(content: bytes, filename: str) -> tuple[np.ndarray, list[str]]:
    """Decodifica los bytes subidos a un array `(alto, ancho, bandas)`.

    A diferencia de la firma del plan, devuelve también las advertencias: se
    generan durante la decodificación (bandas replicadas, CRS ausente) y el
    endpoint las necesita para incluirlas en la respuesta.

    Args:
        content: bytes crudos del archivo.
        filename: nombre original, del que se deduce el formato.

    Returns:
        `(array, advertencias)`.

    Raises:
        ValueError: extensión no admitida, archivo vacío, demasiado grande o
            ilegible.
    """
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Formato '{suffix or 'desconocido'}' no admitido. "
            f"Formatos válidos: {', '.join(sorted(ALLOWED_EXTENSIONS))}."
        )
    if not content:
        raise ValueError("El archivo está vacío.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError(
            f"El archivo pesa {len(content) / 1024 / 1024:.1f} MB y el máximo es "
            f"{MAX_UPLOAD_BYTES // 1024 // 1024} MB."
        )

    try:
        if suffix in {".tif", ".tiff"}:
            return _read_geotiff(content)
        return _read_pillow(content)
    except ImportError:
        raise
    except Exception as exc:
        raise ValueError(f"No se pudo leer la imagen: {exc}") from exc


def _resize(arr: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Reescala cada banda por separado a `size` con interpolación bilineal.

    Pillow no maneja imágenes de 6 bandas, así que se procesa banda a banda en
    modo 'F' (float de 32 bits), que preserva el rango de reflectancia.
    """
    height, width = size
    if arr.shape[:2] == (height, width):
        return arr

    resized = np.empty((height, width, arr.shape[2]), dtype=np.float32)
    for band in range(arr.shape[2]):
        with Image.fromarray(arr[..., band].astype(np.float32), mode="F") as img:
            resized[..., band] = np.asarray(
                img.resize((width, height), resample=Image.BILINEAR), dtype=np.float32
            )
    return resized


def _fit_bands(arr: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Ajusta el número de bandas a las 6 que espera el modelo."""
    warnings: list[str] = []
    n_bands = arr.shape[2]

    if n_bands == settings.N_BANDS:
        return arr, warnings

    if n_bands == _RGB_BANDS:
        # Un RGB no trae NIR ni SWIR, que son justamente las bandas donde se ve
        # el fuego. Se replican para que el tensor tenga la forma correcta, pero
        # la predicción resultante no es comparable con la del entrenamiento.
        warnings.append(
            "La imagen tiene 3 bandas (RGB) y el modelo fue entrenado con 6 "
            "(R, G, B, NIR, SWIR1, SWIR2). Las bandas infrarrojas se replicaron "
            "a partir del canal rojo: la firma térmica del fuego no está presente "
            "y la probabilidad devuelta no es representativa."
        )
        red = arr[..., 0:1]
        return np.concatenate([arr, red, red, red], axis=2), warnings

    if n_bands > settings.N_BANDS:
        warnings.append(
            f"La imagen tiene {n_bands} bandas; se usaron las primeras "
            f"{settings.N_BANDS} ({', '.join(settings.BAND_NAMES)}) y se "
            f"descartaron las restantes."
        )
        return arr[..., : settings.N_BANDS], warnings

    raise ValueError(
        f"La imagen tiene {n_bands} banda(s). El modelo requiere "
        f"{settings.N_BANDS} ({', '.join(settings.BAND_NAMES)}) y sólo se admite "
        f"la conversión automática desde RGB de 3 bandas."
    )


def preprocess(arr: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Lleva un array decodificado al tensor `(1, 256, 256, 6)` normalizado.

    Pasos: valida dimensiones → ajusta bandas → reescala a 256×256 → normaliza
    a [0, 1].

    Returns:
        `(tensor, advertencias)` listo para `BasePredictor.predict_proba`.
    """
    arr = np.asarray(arr, dtype=np.float32)

    if arr.ndim == 2:
        arr = arr[..., np.newaxis]
    if arr.ndim != 3:
        raise ValueError(
            f"Se esperaba una imagen (alto, ancho, bandas); recibido un array de "
            f"{arr.ndim} dimensiones."
        )

    warnings: list[str] = []

    if arr.shape[0] < 32 or arr.shape[1] < 32:
        warnings.append(
            f"La imagen mide {arr.shape[1]}×{arr.shape[0]} px y se amplió a "
            f"{settings.INPUT_SIZE[1]}×{settings.INPUT_SIZE[0]}. Ampliar tanto una "
            f"imagen pequeña no añade detalle y degrada la predicción."
        )

    arr, band_warnings = _fit_bands(arr)
    warnings.extend(band_warnings)

    if arr.shape[:2] != settings.INPUT_SIZE:
        warnings.append(
            f"La imagen se reescaló de {arr.shape[1]}×{arr.shape[0]} a "
            f"{settings.INPUT_SIZE[1]}×{settings.INPUT_SIZE[0]} px."
        )
        arr = _resize(arr, settings.INPUT_SIZE)

    if not np.isfinite(arr).all():
        warnings.append(
            "La imagen contenía valores no finitos (NaN o infinito), "
            "probablemente píxeles sin dato; se reemplazaron por cero."
        )
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    # Normalización a [0,1]. Los enteros de 8 bits (PNG/JPG) se dividen por 255;
    # el resto se escala por su propio rango.
    maximum = float(arr.max())
    if maximum > 1.0:
        divisor = 255.0 if maximum <= 255.0 else maximum
        arr = arr / divisor
    arr = np.clip(arr, 0.0, 1.0)

    return arr[np.newaxis, ...].astype(np.float32), warnings


def prepare_upload(content: bytes, filename: str) -> tuple[np.ndarray, list[str]]:
    """Atajo que encadena `load_image` y `preprocess`."""
    arr, load_warnings = load_image(content, filename)
    tensor, prep_warnings = preprocess(arr)
    return tensor, [*load_warnings, *prep_warnings]
