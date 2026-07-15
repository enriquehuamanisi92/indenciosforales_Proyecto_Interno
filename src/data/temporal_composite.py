"""Compuestos temporales por mediana y enmascaramiento de nubes.

En los Andes peruanos ninguna escena individual sirve: la nubosidad es
persistente y en la estación húmeda puede tapar semanas enteras de una zona.
La estrategia del Informe de Avance N° 2 es el compuesto quincenal por mediana:

1. Se enmascaran los píxeles nubosos de cada escena (`apply_cloud_mask`), que
   pasan a ser NaN.
2. Se apilan todas las escenas de la ventana y se toma la **mediana por píxel**
   ignorando los NaN (`median_composite`).

La mediana, y no la media, porque es robusta: basta con que un píxel esté libre
de nubes en más de la mitad de las escenas de la ventana para que el valor
compuesto sea el de la superficie y no el de una nube residual que la máscara
dejó pasar. La media se contaminaría con ese único valor alto.

La ventana es de `settings.COMPOSITE_DAYS` días (15). Es el compromiso del
informe: suficientemente larga para juntar escenas libres de nube,
suficientemente corta para que una quema no se diluya en la mediana.
"""

from __future__ import annotations

import datetime as dt
import re
import warnings
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from src.config import settings

# Especificación de las máscaras de nube por plataforma.
#
# Cada entrada declara la banda de calidad esperada y los campos de bits que se
# interpretan. Referencias:
#   - MODIS  : MOD09 User Guide — `state_1km`, tabla de bits 0-1 (cloud state),
#              bit 2 (cloud shadow), bits 8-9 (cirrus), bit 10 (internal cloud).
#   - VIIRS  : VIIRS Surface Reflectance User Guide (VNP09) — `QF1`,
#              bits 2-3 (Cloud Detection Results & Confidence Indicator).
#   - Sentinel-2 : Sentinel-2 L1C — banda `QA60`, bit 10 (nubes opacas),
#              bit 11 (cirrus).
CLOUD_MASK_SPECS: dict[str, dict[str, Any]] = {
    "modis": {
        "qa_band": "state_1km",
        # (bit_inicial, longitud, valores_que_indican_nube)
        "fields": [
            ("cloud_state", 0, 2, {1, 2}),  # 1 = nuboso, 2 = mixto
            ("cloud_shadow", 2, 1, {1}),
            ("cirrus", 8, 2, {2, 3}),  # 2 = medio, 3 = alto
            ("internal_cloud", 10, 1, {1}),
        ],
    },
    "viirs": {
        "qa_band": "QF1",
        "fields": [
            # 0 = confident clear, 1 = probably clear,
            # 2 = probably cloudy, 3 = confident cloudy
            ("cloud_confidence", 2, 2, {2, 3}),
        ],
    },
    "sentinel2": {
        "qa_band": "QA60",
        "fields": [
            ("opaque_clouds", 10, 1, {1}),
            ("cirrus_clouds", 11, 1, {1}),
        ],
    },
}

# Patrones de fecha reconocidos en los nombres de archivo de las escenas.
_DATE_PATTERNS: tuple[tuple[str, str], ...] = (
    # MODIS/VIIRS: A2022123 -> año 2022, día juliano 123
    (r"A(\d{4})(\d{3})", "julian"),
    # ISO: 2022-05-03
    (r"(\d{4})-(\d{2})-(\d{2})", "iso"),
    # Compacto: 20220503 (Sentinel-2 lo usa en el nombre del producto)
    (r"(?<!\d)(\d{4})(\d{2})(\d{2})(?!\d)", "compact"),
)


def apply_cloud_mask(
    arr: np.ndarray,
    qa_band: np.ndarray,
    sensor: str,
) -> np.ndarray:
    """Enmascara con NaN los píxeles nubosos de una escena, según su banda QA.

    Interpreta los bits de calidad de la plataforma indicada (ver
    `CLOUD_MASK_SPECS`) y marca como NaN todo píxel señalado como nube, sombra de
    nube o cirrus. Los píxeles enmascarados no se descartan: quedan como NaN para
    que `median_composite` los ignore al calcular la mediana.

    Función numpy pura: no requiere rasterio.

    Args:
        arr: Reflectancia de la escena. Forma `(alto, ancho)` o `(alto, ancho, bandas)`.
        qa_band: Banda de calidad entera, forma `(alto, ancho)`. Debe coincidir
            con las dimensiones espaciales de `arr`.
        sensor: Uno de `CLOUD_MASK_SPECS`: "modis", "viirs" o "sentinel2".

    Returns:
        Copia `float32` de `arr` con NaN en los píxeles nubosos. Si `arr` tiene
        varias bandas, la máscara se aplica a todas por igual (la nube tapa el
        píxel completo, no una banda suelta).

    Raises:
        ValueError: si el sensor no está soportado, si las formas no encajan o
            si `arr` no es 2-D ni 3-D.
    """
    sensor_key = sensor.strip().lower()
    if sensor_key not in CLOUD_MASK_SPECS:
        raise ValueError(
            f"Sensor no soportado: {sensor!r}. "
            f"Opciones válidas: {sorted(CLOUD_MASK_SPECS)}"
        )

    array = np.asarray(arr, dtype=np.float32)
    if array.ndim not in (2, 3):
        raise ValueError(
            "arr debe tener forma (alto, ancho) o (alto, ancho, bandas), "
            f"se recibió forma {array.shape}"
        )

    qa = np.asarray(qa_band)
    if qa.ndim != 2:
        raise ValueError(
            f"qa_band debe ser 2-D (alto, ancho), se recibió forma {qa.shape}"
        )
    if array.shape[:2] != qa.shape:
        raise ValueError(
            f"Las dimensiones espaciales de arr {array.shape[:2]} no coinciden con "
            f"las de qa_band {qa.shape}."
        )

    # Los bits sólo tienen sentido sobre enteros: se convierte sin perder valores.
    qa_int = qa.astype(np.int64)
    if np.any(qa_int < 0):
        raise ValueError("qa_band no puede tener valores negativos.")

    cloudy = np.zeros(qa.shape, dtype=bool)
    for _name, start_bit, length, cloud_values in CLOUD_MASK_SPECS[sensor_key]["fields"]:
        field = _extract_bits(qa_int, start_bit, length)
        cloudy |= np.isin(field, list(cloud_values))

    masked = array.copy()
    if masked.ndim == 2:
        masked[cloudy] = np.nan
    else:
        masked[cloudy, :] = np.nan

    return masked


def median_composite(
    scene_paths: Sequence[str | Path | np.ndarray],
    output_path: str | Path | None = None,
) -> np.ndarray:
    """Compone varias escenas en una sola tomando la mediana por píxel.

    Apila las escenas de la ventana temporal y calcula la mediana a lo largo del
    eje de escenas, ignorando los NaN que dejó `apply_cloud_mask`. Un píxel
    nuboso en todas las escenas de la ventana no tiene mediana posible y queda
    como NaN — es un hueco honesto, no un valor inventado.

    Args:
        scene_paths: Escenas de la ventana. Pueden ser rutas de GeoTIFF (requiere
            rasterio) o directamente arrays de numpy ya cargados — así el núcleo
            del compuesto se puede probar sin dependencias geoespaciales. Todas
            deben tener la misma forma; usa `resample.align_scenes` si no la
            tienen.
        output_path: Si se indica, además escribe el compuesto como GeoTIFF,
            heredando el perfil de la primera escena. Requiere que las entradas
            sean rutas y que rasterio esté instalado.

    Returns:
        El compuesto como array `float32`, con la forma de las escenas de entrada.

    Raises:
        ValueError: si no hay escenas o si sus formas no coinciden.
        ImportError: si se pasan rutas (o `output_path`) sin rasterio instalado.
    """
    if len(scene_paths) == 0:
        raise ValueError("Se necesita al menos una escena para componer.")

    arrays, profile = _load_scenes(scene_paths, need_profile=output_path is not None)

    shapes = {a.shape for a in arrays}
    if len(shapes) > 1:
        raise ValueError(
            "Todas las escenas deben tener la misma forma para poder apilarlas; "
            f"se recibieron: {sorted(shapes)}. Alinéalas antes con "
            "resample.align_scenes()."
        )

    stack = np.stack(arrays, axis=0)

    # `nanmedian` emite "All-NaN slice encountered" por cada píxel que está
    # nublado en TODAS las escenas de la ventana. Ese caso es esperado y el NaN
    # que devuelve es justo el valor que se quiere propagar (hueco declarado, no
    # dato inventado). Sin silenciarlo, una escena muy nubosa llena la consola de
    # avisos. Se silencia sólo ese aviso y sólo aquí.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="All-NaN slice encountered", category=RuntimeWarning
        )
        composite = np.nanmedian(stack, axis=0)

    composite = np.asarray(composite, dtype=np.float32)

    if output_path is not None:
        _write_composite(composite, profile, Path(output_path), n_scenes=len(arrays))

    return composite


def build_biweekly_composites(
    input_dir: str | Path,
    output_dir: str | Path,
    start_date: str | dt.date,
    end_date: str | dt.date,
) -> list[Path]:
    """Genera los compuestos por mediana de cada ventana de 15 días del período.

    Recorre los GeoTIFF de `input_dir`, extrae la fecha de adquisición del nombre
    de archivo (formatos ISO `2022-05-03`, compacto `20220503` o juliano MODIS
    `A2022123`), los agrupa en ventanas consecutivas de `settings.COMPOSITE_DAYS`
    días desde `start_date` y compone cada grupo con `median_composite`.

    Las ventanas sin ninguna escena se omiten: no se escribe un compuesto vacío.

    Args:
        input_dir: Directorio con las escenas ya corregidas y alineadas.
        output_dir: Directorio de salida. Se crea si no existe.
        start_date: Inicio del período, `date` o cadena ISO `YYYY-MM-DD`.
        end_date: Fin del período (inclusive), `date` o cadena ISO.

    Returns:
        Lista de rutas de los compuestos escritos, ordenada por fecha de inicio
        de ventana. Cada archivo se llama `composite_<inicio>_<fin>.tif`.

    Raises:
        ValueError: si el rango de fechas es inválido o si ninguna escena del
            directorio tiene una fecha reconocible.
        FileNotFoundError: si `input_dir` no existe.
        ImportError: si rasterio no está instalado.
    """
    source_dir = Path(input_dir)
    if not source_dir.is_dir():
        raise FileNotFoundError(f"No existe el directorio de entrada: {source_dir}")

    start = _coerce_date(start_date, "start_date")
    end = _coerce_date(end_date, "end_date")
    if start > end:
        raise ValueError(
            f"start_date ({start.isoformat()}) debe ser anterior o igual a "
            f"end_date ({end.isoformat()})."
        )

    destination_dir = Path(output_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)

    scenes = sorted(
        list(source_dir.glob("*.tif")) + list(source_dir.glob("*.tiff"))
    )
    dated_scenes: list[tuple[dt.date, Path]] = []
    undated: list[str] = []

    for scene in scenes:
        scene_date = _parse_date_from_name(scene.name)
        if scene_date is None:
            undated.append(scene.name)
        elif start <= scene_date <= end:
            dated_scenes.append((scene_date, scene))

    if not dated_scenes:
        raise ValueError(
            f"Ninguna escena de {source_dir} tiene una fecha reconocible dentro de "
            f"[{start.isoformat()}, {end.isoformat()}]. Formatos aceptados en el "
            "nombre: 2022-05-03, 20220503 o A2022123. "
            + (f"Sin fecha reconocible: {undated[:5]}" if undated else "")
        )

    window = dt.timedelta(days=settings.COMPOSITE_DAYS)
    outputs: list[Path] = []
    window_start = start

    while window_start <= end:
        window_end = min(window_start + window - dt.timedelta(days=1), end)

        group = [
            path
            for scene_date, path in dated_scenes
            if window_start <= scene_date <= window_end
        ]

        if group:
            output = destination_dir / (
                f"composite_{window_start.isoformat()}_{window_end.isoformat()}.tif"
            )
            median_composite(group, output)
            outputs.append(output)

        window_start = window_end + dt.timedelta(days=1)

    return outputs


def _extract_bits(qa: np.ndarray, start_bit: int, length: int) -> np.ndarray:
    """Extrae un campo de `length` bits a partir de `start_bit` de la banda QA."""
    mask = (1 << length) - 1
    return (qa >> start_bit) & mask


def _load_scenes(
    scenes: Iterable[str | Path | np.ndarray],
    need_profile: bool,
) -> tuple[list[np.ndarray], dict[str, Any] | None]:
    """Carga las escenas a memoria; devuelve los arrays y el perfil de la primera.

    Acepta arrays ya cargados (camino sin rasterio) o rutas de GeoTIFF.
    """
    arrays: list[np.ndarray] = []
    profile: dict[str, Any] | None = None
    rasterio = None

    for index, scene in enumerate(scenes):
        if isinstance(scene, np.ndarray):
            if need_profile:
                raise ValueError(
                    "Para escribir el compuesto en disco se necesitan rutas de "
                    "GeoTIFF (de donde heredar CRS y transform), no arrays sueltos."
                )
            arrays.append(np.asarray(scene, dtype=np.float32))
            continue

        if rasterio is None:
            try:
                import rasterio as _rasterio
            except ImportError as exc:
                raise ImportError(
                    "rasterio es necesario para leer escenas desde disco. "
                    "Instalar con: pip install -r requirements-geo.txt "
                    "(o pasa arrays de numpy ya cargados)."
                ) from exc
            rasterio = _rasterio

        path = Path(scene)
        if not path.exists():
            raise FileNotFoundError(f"No existe la escena: {path}")

        with rasterio.open(path) as src:
            # (bandas, alto, ancho) -> (alto, ancho, bandas) para que coincida con
            # la convención de numpy que usa el resto del pipeline.
            data = src.read(masked=True).filled(np.nan)
            data = np.moveaxis(data, 0, -1).astype(np.float32)
            if data.shape[-1] == 1:
                data = data[:, :, 0]
            arrays.append(data)

            if index == 0:
                profile = src.profile.copy()

    return arrays, profile


def _write_composite(
    composite: np.ndarray,
    profile: dict[str, Any] | None,
    output_path: Path,
    n_scenes: int,
) -> None:
    """Escribe el compuesto como GeoTIFF heredando el perfil de la primera escena."""
    import rasterio  # ya validado en _load_scenes al leer las rutas

    if profile is None:
        raise ValueError(
            "No hay perfil geoespacial disponible para escribir el compuesto."
        )

    data = composite if composite.ndim == 3 else composite[:, :, np.newaxis]
    bands = np.moveaxis(data, -1, 0)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    profile = dict(profile)
    profile.update(
        count=bands.shape[0],
        dtype="float32",
        compress="deflate",
        nodata=np.nan,
    )

    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(bands.astype(np.float32))
        dst.update_tags(
            composite_method="median",
            composite_days=str(settings.COMPOSITE_DAYS),
            n_scenes=str(n_scenes),
        )


def _coerce_date(value: str | dt.date, field_name: str) -> dt.date:
    """Normaliza una fecha ISO o un `date`/`datetime` a `datetime.date`."""
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    if isinstance(value, str):
        try:
            return dt.date.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(
                f"{field_name} debe ser una fecha ISO 'YYYY-MM-DD', "
                f"se recibió: {value!r}"
            ) from exc
    raise ValueError(
        f"{field_name} debe ser una fecha o una cadena ISO, se recibió: {value!r}"
    )


def _parse_date_from_name(name: str) -> dt.date | None:
    """Extrae la fecha de adquisición del nombre de un archivo de escena.

    Devuelve `None` si el nombre no contiene ninguna fecha reconocible.
    """
    for pattern, kind in _DATE_PATTERNS:
        match = re.search(pattern, name)
        if match is None:
            continue

        try:
            if kind == "julian":
                year, day_of_year = int(match.group(1)), int(match.group(2))
                if not 1 <= day_of_year <= 366:
                    continue
                return dt.date(year, 1, 1) + dt.timedelta(days=day_of_year - 1)

            year, month, day = (int(g) for g in match.groups())
            return dt.date(year, month, day)
        except ValueError:
            # Coincidencia numérica que no es una fecha válida: se sigue probando.
            continue

    return None
