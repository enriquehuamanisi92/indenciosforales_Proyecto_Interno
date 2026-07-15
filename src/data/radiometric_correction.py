"""Corrección radiométrica de escenas satelitales.

Convierte los números digitales (DN) crudos de MODIS, VIIRS y Sentinel-2 en
reflectancia comparable entre sensores y fechas. Es el primer paso de la
homogeneización descrita en el Informe de Avance N° 2:

1. **DN → reflectancia TOA** (`to_toa_reflectance`): aplica la calibración
   ganancia/offset del sensor y corrige por el ángulo de elevación solar.
2. **Sustracción del objeto oscuro** (`dark_object_subtraction`): corrección
   atmosférica de primer orden (DOS1, Chavez 1988). Asume que el píxel más
   oscuro de la escena debería valer cero y que lo que se observa por encima es
   dispersión atmosférica aditiva.
3. **Normalización** (`normalize_reflectance`): escala a [0, 1] para la entrada
   de la CNN.

`correct_scene` orquesta los tres pasos sobre un GeoTIFF y escribe el resultado.

Las funciones 1-3 son numpy puro y no requieren rasterio: se pueden probar con
arrays sintéticos. Sólo `correct_scene` toca el disco.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

# Parámetros de calibración por defecto de cada plataforma.
#
# `gain` y `offset` convierten DN a reflectancia (ρ = gain·DN + offset):
#   - MODIS (MOD09/MYD09): scale_factor documentado = 0.0001.
#   - VIIRS (VNP09):       scale_factor documentado = 0.0001.
#   - Sentinel-2 L1C:      QUANTIFICATION_VALUE = 10000 → gain = 1/10000.
#
# `sun_corrected` indica si el producto ya viene corregido por ángulo solar. Los
# L1C de Sentinel-2 entregan reflectancia TOA ya normalizada por cos(θ_z), así
# que volver a dividir por sin(elevación) sería corregir dos veces.
#
# Son valores por defecto: si el GeoTIFF trae `scale_factor`, `add_offset` o
# `SUN_ELEVATION` en sus tags, `correct_scene` usa los del archivo.
SENSOR_PARAMS: dict[str, dict[str, Any]] = {
    "modis": {"gain": 1e-4, "offset": 0.0, "sun_corrected": False},
    "viirs": {"gain": 1e-4, "offset": 0.0, "sun_corrected": False},
    "sentinel2": {"gain": 1e-4, "offset": 0.0, "sun_corrected": True},
}


def dark_object_subtraction(band: np.ndarray, percentile: float = 1.0) -> np.ndarray:
    """Resta el objeto oscuro de una banda (corrección atmosférica DOS1).

    Toma el percentil `percentile` de la banda como estimación de la dispersión
    atmosférica aditiva (bruma) y lo resta de todos los píxeles. El resultado se
    recorta a [0, ∞): por debajo de cero no hay reflectancia física.

    Los NaN (píxeles enmascarados por nube) se ignoran en el cálculo del
    percentil y se conservan como NaN en la salida.

    Args:
        band: Banda de entrada, de cualquier forma.
        percentile: Percentil a considerar objeto oscuro. Por defecto 1.0
            (percentil 1), más robusto que el mínimo absoluto frente a píxeles
            defectuosos.

    Returns:
        Banda corregida, `float32`, con la misma forma que la entrada.

    Raises:
        ValueError: si `percentile` no está en [0, 100] o si la banda está vacía.
    """
    if not 0.0 <= percentile <= 100.0:
        raise ValueError(
            f"percentile debe estar en [0, 100], se recibió: {percentile}"
        )

    array = np.asarray(band, dtype=np.float32)
    if array.size == 0:
        raise ValueError("La banda de entrada está vacía.")

    if not np.isfinite(array).any():
        # Todo NaN/inf: no hay objeto oscuro que estimar, se devuelve tal cual.
        return array.copy()

    dark_value = np.nanpercentile(array, percentile)
    corrected = array - np.float32(dark_value)

    # `np.clip` propaga los NaN, que es justo lo que se quiere.
    return np.clip(corrected, 0.0, None).astype(np.float32)


def to_toa_reflectance(
    dn: np.ndarray,
    gain: float,
    offset: float,
    sun_elevation: float,
) -> np.ndarray:
    """Convierte números digitales a reflectancia TOA corregida por ángulo solar.

    Aplica el modelo de calibración lineal estándar y la corrección por la
    geometría de iluminación:

        ρ' = gain · DN + offset          (reflectancia TOA sin corregir)
        ρ  = ρ' / sin(θ_SE)              (θ_SE = elevación solar)

    Dividir por `sin(elevación)` compensa que, con el sol bajo, la misma
    superficie recibe menos irradiancia por unidad de área y aparece más oscura.
    Sin esta corrección, escenas de la misma zona tomadas en distinta estación no
    son comparables — que es exactamente lo que necesita el compuesto quincenal.

    Args:
        dn: Números digitales crudos.
        gain: Ganancia de calibración del sensor (reflectancia por DN).
        offset: Offset aditivo de calibración.
        sun_elevation: Ángulo de elevación solar en **grados**, en (0, 90].

    Returns:
        Reflectancia TOA, `float32`, misma forma que `dn`.

    Raises:
        ValueError: si `sun_elevation` está fuera de (0, 90] o si `gain` es 0.
    """
    if gain == 0:
        raise ValueError("gain no puede ser 0: la calibración quedaría degenerada.")
    if not 0.0 < sun_elevation <= 90.0:
        raise ValueError(
            "sun_elevation debe estar en (0, 90] grados (escena diurna), "
            f"se recibió: {sun_elevation}"
        )

    array = np.asarray(dn, dtype=np.float32)
    toa_uncorrected = array * np.float32(gain) + np.float32(offset)

    solar_factor = math.sin(math.radians(sun_elevation))
    return (toa_uncorrected / np.float32(solar_factor)).astype(np.float32)


def normalize_reflectance(arr: np.ndarray) -> np.ndarray:
    """Escala un array a [0, 1] por mínimo-máximo, ignorando NaN.

    Es la normalización que espera la entrada de la CNN. Si el array es
    constante (máximo == mínimo) no hay rango que escalar y se devuelven ceros:
    así se evita la división por cero y el resultado sigue estando en [0, 1].

    Args:
        arr: Array de entrada, de cualquier forma.

    Returns:
        Array `float32` en [0, 1], misma forma. Los NaN se conservan.

    Raises:
        ValueError: si el array está vacío.
    """
    array = np.asarray(arr, dtype=np.float32)
    if array.size == 0:
        raise ValueError("El array de entrada está vacío.")

    if not np.isfinite(array).any():
        return array.copy()

    minimum = np.nanmin(array)
    maximum = np.nanmax(array)
    span = maximum - minimum

    if span <= 0 or not np.isfinite(span):
        return np.zeros_like(array, dtype=np.float32)

    return ((array - minimum) / span).astype(np.float32)


def correct_scene(
    path_in: str | Path,
    path_out: str | Path,
    sensor: str,
) -> Path:
    """Corrige radiométricamente un GeoTIFF completo y escribe el resultado.

    Encadena, banda por banda: `to_toa_reflectance` → `dark_object_subtraction`
    → `normalize_reflectance`. Preserva CRS, transform y nodata del origen; la
    salida es `float32` comprimida con DEFLATE.

    Los parámetros de calibración se toman, por orden de prioridad:
      1. de los tags del GeoTIFF (`scale_factor`, `add_offset`, `SUN_ELEVATION`,
         también aceptados por banda);
      2. de `SENSOR_PARAMS[sensor]`.

    Si el sensor está marcado como `sun_corrected` (Sentinel-2 L1C), se omite la
    corrección solar porque el producto ya la trae aplicada.

    Args:
        path_in: GeoTIFF de entrada con los DN crudos.
        path_out: Ruta del GeoTIFF de salida. Su directorio se crea si no existe.
        sensor: Uno de `SENSOR_PARAMS`: "modis", "viirs" o "sentinel2".

    Returns:
        La ruta de salida (`Path`).

    Raises:
        ImportError: si rasterio no está instalado.
        ValueError: si el sensor no está soportado o falta la elevación solar
            en un sensor que la necesita.
        FileNotFoundError: si `path_in` no existe.
    """
    try:
        import rasterio
    except ImportError as exc:
        raise ImportError(
            "rasterio es necesario para leer y escribir GeoTIFF. "
            "Instalar con: pip install -r requirements-geo.txt"
        ) from exc

    sensor_key = sensor.strip().lower()
    if sensor_key not in SENSOR_PARAMS:
        raise ValueError(
            f"Sensor no soportado: {sensor!r}. "
            f"Opciones válidas: {sorted(SENSOR_PARAMS)}"
        )

    source_path = Path(path_in)
    if not source_path.exists():
        raise FileNotFoundError(f"No existe la escena de entrada: {source_path}")

    destination = Path(path_out)
    destination.parent.mkdir(parents=True, exist_ok=True)

    params = SENSOR_PARAMS[sensor_key]

    with rasterio.open(source_path) as src:
        tags = src.tags()
        gain = float(tags.get("scale_factor", params["gain"]))
        offset = float(tags.get("add_offset", params["offset"]))

        sun_elevation: float | None = None
        if not params["sun_corrected"]:
            raw_elevation = tags.get("SUN_ELEVATION", tags.get("sun_elevation"))
            if raw_elevation is None:
                raise ValueError(
                    f"La escena {source_path.name} no declara SUN_ELEVATION en sus "
                    f"tags y el sensor {sensor_key!r} necesita corrección solar. "
                    "Añade el tag al GeoTIFF (viene en los metadatos del producto "
                    "original) o usa un producto ya corregido."
                )
            sun_elevation = float(raw_elevation)

        profile = src.profile.copy()
        profile.update(dtype="float32", compress="deflate", nodata=np.nan)

        with rasterio.open(destination, "w", **profile) as dst:
            for band_index in range(1, src.count + 1):
                band = src.read(band_index, masked=True).filled(np.nan)

                if sun_elevation is not None:
                    band = to_toa_reflectance(band, gain, offset, sun_elevation)
                else:
                    band = (
                        np.asarray(band, dtype=np.float32) * np.float32(gain)
                        + np.float32(offset)
                    )

                band = dark_object_subtraction(band)
                band = normalize_reflectance(band)

                dst.write(band.astype(np.float32), band_index)

            dst.update_tags(
                radiometric_correction="TOA + DOS1 + min-max",
                sensor=sensor_key,
                scale_factor=str(gain),
                add_offset=str(offset),
                **({"SUN_ELEVATION": str(sun_elevation)} if sun_elevation else {}),
            )

    return destination
