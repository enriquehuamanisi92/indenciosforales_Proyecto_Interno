"""Remuestreo y alineación geométrica de escenas a la grilla común de 30 m.

Las tres plataformas del proyecto llegan con resoluciones nativas distintas:

| Plataforma  | Resolución nativa | Estrategia hacia 30 m         |
|-------------|-------------------|-------------------------------|
| MODIS       | 250–500 m         | interpolación bilineal        |
| VIIRS       | 375 m             | interpolación bilineal        |
| Sentinel-2  | 10–20 m           | ajuste directo (bilineal)     |

La bilineal es la opción por defecto para datos continuos como la reflectancia:
el vecino más cercano introduce escalones artificiales en los bordes de quema y
la cúbica puede sobrepasar el rango físico (overshoot) alrededor de los focos
calientes, que son justo los píxeles que interesa no distorsionar.

Al ampliar MODIS/VIIRS de 500 m a 30 m no se crea información: se re-grilla para
que todas las fuentes compartan la misma malla y puedan apilarse en un mismo
tensor. La resolución efectiva sigue siendo la nativa.

Todo este módulo necesita rasterio, que se importa dentro de cada función.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.config import settings

# Métodos de remuestreo admitidos, mapeados a `rasterio.enums.Resampling`.
RESAMPLING_METHODS = ("nearest", "bilinear", "cubic", "average")


def resample_to_30m(
    src_path: str | Path,
    dst_path: str | Path,
    method: str = "bilinear",
) -> Path:
    """Remuestrea un GeoTIFF a la resolución objetivo del proyecto (30 m).

    Reproyecta con `rasterio.warp.reproject`. Si el CRS de origen es geográfico
    (grados), se reproyecta a la zona UTM que corresponde al centro de la escena:
    sin un CRS métrico, "30 m" no significa nada — un grado de longitud mide algo
    distinto en Cajamarca (-5°) que en Cusco (-13°).

    Args:
        src_path: GeoTIFF de entrada.
        dst_path: GeoTIFF de salida. Su directorio se crea si no existe.
        method: Uno de `RESAMPLING_METHODS`. Por defecto "bilinear".

    Returns:
        La ruta de salida (`Path`).

    Raises:
        ImportError: si rasterio (o pyproj, para el CRS UTM) no está instalado.
        ValueError: si `method` no está soportado.
        FileNotFoundError: si `src_path` no existe.
    """
    try:
        import rasterio
        from rasterio.enums import Resampling
        from rasterio.warp import calculate_default_transform, reproject
    except ImportError as exc:
        raise ImportError(
            "rasterio es necesario para remuestrear GeoTIFF. "
            "Instalar con: pip install -r requirements-geo.txt"
        ) from exc

    if method not in RESAMPLING_METHODS:
        raise ValueError(
            f"Método de remuestreo no soportado: {method!r}. "
            f"Opciones válidas: {list(RESAMPLING_METHODS)}"
        )

    source_path = Path(src_path)
    if not source_path.exists():
        raise FileNotFoundError(f"No existe la escena de entrada: {source_path}")

    destination = Path(dst_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    resampling = getattr(Resampling, method)
    target_resolution = float(settings.TARGET_RESOLUTION_M)

    with rasterio.open(source_path) as src:
        if src.crs is None:
            raise ValueError(
                f"La escena {source_path.name} no tiene CRS definido; no se puede "
                "remuestrear a una resolución métrica."
            )

        dst_crs = src.crs if src.crs.is_projected else _utm_crs_for_raster(src)

        transform, width, height = calculate_default_transform(
            src.crs,
            dst_crs,
            src.width,
            src.height,
            *src.bounds,
            resolution=(target_resolution, target_resolution),
        )

        profile = src.profile.copy()
        profile.update(
            crs=dst_crs,
            transform=transform,
            width=width,
            height=height,
            dtype="float32",
            compress="deflate",
            nodata=np.nan,
        )

        with rasterio.open(destination, "w", **profile) as dst:
            for band_index in range(1, src.count + 1):
                reproject(
                    source=rasterio.band(src, band_index),
                    destination=rasterio.band(dst, band_index),
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=transform,
                    dst_crs=dst_crs,
                    resampling=resampling,
                    src_nodata=src.nodata,
                    dst_nodata=np.nan,
                )

            dst.update_tags(
                resampled_to_m=str(int(target_resolution)),
                resampling_method=method,
            )

    return destination


def align_scenes(
    reference_path: str | Path,
    target_paths: list[str | Path],
    method: str = "bilinear",
) -> list[Path]:
    """Alinea varias escenas a la grilla exacta de una escena de referencia.

    Remuestrear cada escena a 30 m por separado no basta para apilarlas: dos
    escenas pueden tener el mismo tamaño de píxel y aun así estar desfasadas
    media celda, o cubrir extensiones distintas. Esta función fuerza a cada
    objetivo al CRS, transform, ancho y alto de la referencia, de modo que el
    píxel (i, j) sea el mismo terreno en todas.

    Las escenas resultantes se escriben junto a cada objetivo con el sufijo
    `_aligned.tif`. Si un objetivo *es* la referencia, se omite y se devuelve su
    ruta original.

    Args:
        reference_path: Escena que define la grilla (normalmente la de mayor
            resolución nativa ya remuestreada a 30 m).
        target_paths: Escenas a alinear.
        method: Uno de `RESAMPLING_METHODS`. Por defecto "bilinear".

    Returns:
        Lista de rutas alineadas, en el mismo orden que `target_paths`.

    Raises:
        ImportError: si rasterio no está instalado.
        ValueError: si `method` no está soportado o la referencia no tiene CRS.
        FileNotFoundError: si falta la referencia o algún objetivo.
    """
    try:
        import rasterio
        from rasterio.enums import Resampling
        from rasterio.warp import reproject
    except ImportError as exc:
        raise ImportError(
            "rasterio es necesario para alinear GeoTIFF. "
            "Instalar con: pip install -r requirements-geo.txt"
        ) from exc

    if method not in RESAMPLING_METHODS:
        raise ValueError(
            f"Método de remuestreo no soportado: {method!r}. "
            f"Opciones válidas: {list(RESAMPLING_METHODS)}"
        )

    reference = Path(reference_path)
    if not reference.exists():
        raise FileNotFoundError(f"No existe la escena de referencia: {reference}")

    resampling = getattr(Resampling, method)
    aligned_paths: list[Path] = []

    with rasterio.open(reference) as ref:
        if ref.crs is None:
            raise ValueError(
                f"La escena de referencia {reference.name} no tiene CRS definido."
            )

        grid = {
            "crs": ref.crs,
            "transform": ref.transform,
            "width": ref.width,
            "height": ref.height,
        }

    for target_path in target_paths:
        target = Path(target_path)
        if not target.exists():
            raise FileNotFoundError(f"No existe la escena objetivo: {target}")

        if target.resolve() == reference.resolve():
            aligned_paths.append(target)
            continue

        output = target.with_name(f"{target.stem}_aligned.tif")

        with rasterio.open(target) as src:
            if src.crs is None:
                raise ValueError(
                    f"La escena {target.name} no tiene CRS definido; no se puede "
                    "alinear."
                )

            profile = src.profile.copy()
            profile.update(
                **grid,
                dtype="float32",
                compress="deflate",
                nodata=np.nan,
            )

            with rasterio.open(output, "w", **profile) as dst:
                for band_index in range(1, src.count + 1):
                    reproject(
                        source=rasterio.band(src, band_index),
                        destination=rasterio.band(dst, band_index),
                        src_transform=src.transform,
                        src_crs=src.crs,
                        dst_transform=grid["transform"],
                        dst_crs=grid["crs"],
                        resampling=resampling,
                        src_nodata=src.nodata,
                        dst_nodata=np.nan,
                    )

                dst.update_tags(aligned_to=reference.name, resampling_method=method)

        aligned_paths.append(output)

    return aligned_paths


def _utm_crs_for_raster(src) -> object:
    """Devuelve el CRS UTM (WGS84) que corresponde al centro de un ráster geográfico.

    Se usa cuando la escena viene en coordenadas geográficas y hace falta un CRS
    métrico para poder hablar de píxeles de 30 m.
    """
    try:
        from pyproj.aoi import AreaOfInterest
        from pyproj.database import query_utm_crs_info
    except ImportError as exc:
        raise ImportError(
            "pyproj es necesario para determinar la zona UTM de una escena en "
            "coordenadas geográficas. Instalar con: pip install -r requirements-geo.txt"
        ) from exc

    from rasterio.crs import CRS
    from rasterio.warp import transform_bounds

    west, south, east, north = transform_bounds(src.crs, "EPSG:4326", *src.bounds)

    utm_candidates = query_utm_crs_info(
        datum_name="WGS 84",
        area_of_interest=AreaOfInterest(
            west_lon_degree=west,
            south_lat_degree=south,
            east_lon_degree=east,
            north_lat_degree=north,
        ),
    )

    if not utm_candidates:
        raise ValueError(
            "No se pudo determinar una zona UTM para la extensión "
            f"({west:.4f}, {south:.4f}, {east:.4f}, {north:.4f}). "
            "Reproyecta la escena a un CRS métrico antes de remuestrear."
        )

    return CRS.from_epsg(int(utm_candidates[0].code))
