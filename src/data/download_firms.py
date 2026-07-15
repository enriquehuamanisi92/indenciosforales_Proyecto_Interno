"""Descarga de focos de calor activos desde NASA FIRMS.

FIRMS (Fire Information for Resource Management System) publica los focos de
calor detectados por MODIS y VIIRS con pocas horas de latencia. Este módulo
consulta el endpoint de área en formato CSV y devuelve un `DataFrame`.

Endpoint::

    https://firms.modaps.eosdis.nasa.gov/api/area/csv/{key}/{source}/{area}/{days}

⚠️ SEGURIDAD — LA MAP_KEY ES SERVER-SIDE
----------------------------------------
La MAP_KEY de FIRMS es una credencial personal asociada a la cuenta del
proyecto y sujeta a cuota (límite de transacciones por intervalo). Este módulo
está pensado para ejecutarse **exclusivamente en el servidor**: como tarea
programada, como CLI del operador o desde el API.

La clave **nunca** debe viajar al navegador: ni incrustada en el bundle del
frontend, ni en una variable `VITE_*`, ni en la respuesta de un endpoint, ni en
una URL que el cliente pueda ver en la pestaña de red. El frontend consume los
focos ya normalizados a través de `/api/alerts`; jamás habla con FIRMS
directamente. Cualquier clave que llegue al navegador se considera filtrada y
debe rotarse en https://firms.modaps.eosdis.nasa.gov/api/map_key/

La clave se lee de `settings.FIRMS_MAP_KEY`, que a su vez sale del `.env`
(no versionado). `.env.example` la deja vacía a propósito.

Uso como CLI::

    python -m src.data.download_firms --days 3 --source VIIRS_SNPP_NRT \\
        --output data/raw/firms/focos.csv
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import pandas as pd
import requests

from src.config import settings

# Plantilla del endpoint de área de FIRMS (formato CSV).
FIRMS_AREA_CSV_URL = (
    "https://firms.modaps.eosdis.nasa.gov/api/area/csv/{key}/{source}/{area}/{days}"
)

# Columnas de interés del CSV de FIRMS. El endpoint devuelve algunas más
# (satellite, instrument, version, track, scan...) que no usa el pipeline.
EXPECTED_COLUMNS = [
    "latitude",
    "longitude",
    "bright_ti4",
    "frp",
    "acq_date",
    "acq_time",
    "confidence",
    "daynight",
]

# La API acepta como máximo 10 días por consulta.
MAX_DAYS = 10

# Tiempo máximo de espera de la petición, en segundos.
REQUEST_TIMEOUT_S = 60


class FirmsAPIError(RuntimeError):
    """Error devuelto por la API de FIRMS (HTTP no-200 o respuesta inválida)."""


def fetch_firms_csv(
    map_key: str | None,
    area: str,
    days: int = 1,
    source: str = "VIIRS_SNPP_NRT",
) -> pd.DataFrame:
    """Descarga los focos de calor de un área y los devuelve como `DataFrame`.

    Args:
        map_key: MAP_KEY de FIRMS. Credencial server-side (ver docstring del
            módulo). Si es `None` o está vacía se lanza `ValueError`.
        area: Bounding box `"oeste,sur,este,norte"` en grados decimales.
            Por defecto el proyecto usa `settings.FIRMS_AREA` (Perú).
        days: Número de días hacia atrás desde hoy. Entre 1 y 10.
        source: Fuente de datos. Valores habituales: `VIIRS_SNPP_NRT`,
            `VIIRS_NOAA20_NRT`, `MODIS_NRT`, `MODIS_SP`.

    Returns:
        `DataFrame` con las columnas de `EXPECTED_COLUMNS` (las que la fuente
        provea), tipado numérico en latitude/longitude/frp/bright_ti4 y una
        columna `acq_datetime` construida a partir de `acq_date` + `acq_time`.
        Si no hay focos en el período devuelve un `DataFrame` vacío con las
        columnas esperadas.

    Raises:
        ValueError: si falta la MAP_KEY, o si `area`/`days` son inválidos.
        FirmsAPIError: si la API responde con HTTP != 200 o con un cuerpo que
            no es un CSV de focos (p. ej. "Invalid MAP_KEY").
    """
    if not map_key or not str(map_key).strip():
        raise ValueError(
            "Falta la MAP_KEY de FIRMS. Solicítala en "
            "https://firms.modaps.eosdis.nasa.gov/api/map_key/ y colócala en el "
            "archivo .env como FIRMS_MAP_KEY=<tu_clave>. "
            "Es una credencial server-side: nunca la expongas en el frontend."
        )

    if not isinstance(days, int) or isinstance(days, bool):
        raise ValueError(f"days debe ser un entero, se recibió: {days!r}")
    if not 1 <= days <= MAX_DAYS:
        raise ValueError(
            f"days debe estar entre 1 y {MAX_DAYS} (límite de la API de FIRMS), "
            f"se recibió: {days}"
        )

    _validate_area(area)

    url = FIRMS_AREA_CSV_URL.format(
        key=str(map_key).strip(), source=source, area=area, days=days
    )

    try:
        response = requests.get(url, timeout=REQUEST_TIMEOUT_S)
    except requests.RequestException as exc:
        raise FirmsAPIError(
            f"No se pudo contactar con la API de FIRMS (fuente={source}, "
            f"días={days}): {exc}"
        ) from exc

    if response.status_code != 200:
        # Se omite la URL en el mensaje: lleva la MAP_KEY incrustada.
        raise FirmsAPIError(
            f"La API de FIRMS respondió HTTP {response.status_code} "
            f"(fuente={source}, área={area}, días={days}). "
            f"Cuerpo: {response.text[:300]!r}"
        )

    text = response.text

    # FIRMS devuelve los errores de credencial/cuota con HTTP 200 y un cuerpo
    # de texto plano que no es un CSV. Hay que detectarlo a mano.
    _raise_if_error_body(text, source=source)

    frame = pd.read_csv(io.StringIO(text))

    if "latitude" not in frame.columns:
        raise FirmsAPIError(
            "La respuesta de FIRMS no tiene el formato esperado: no se encontró "
            f"la columna 'latitude'. Columnas recibidas: {list(frame.columns)}"
        )

    return _normalize_frame(frame)


def _validate_area(area: str) -> None:
    """Valida que `area` sea un bounding box "oeste,sur,este,norte" coherente."""
    if not isinstance(area, str) or not area.strip():
        raise ValueError(
            "area debe ser una cadena 'oeste,sur,este,norte' en grados decimales, "
            f"se recibió: {area!r}"
        )

    parts = [p.strip() for p in area.split(",")]
    if len(parts) != 4:
        raise ValueError(
            "area debe tener exactamente 4 valores 'oeste,sur,este,norte', "
            f"se recibieron {len(parts)}: {area!r}"
        )

    try:
        west, south, east, north = (float(p) for p in parts)
    except ValueError as exc:
        raise ValueError(
            f"area contiene valores no numéricos: {area!r}"
        ) from exc

    if not (-180.0 <= west <= 180.0 and -180.0 <= east <= 180.0):
        raise ValueError(f"Las longitudes de area deben estar en [-180, 180]: {area!r}")
    if not (-90.0 <= south <= 90.0 and -90.0 <= north <= 90.0):
        raise ValueError(f"Las latitudes de area deben estar en [-90, 90]: {area!r}")
    if west >= east:
        raise ValueError(f"En area, oeste debe ser menor que este: {area!r}")
    if south >= north:
        raise ValueError(f"En area, sur debe ser menor que norte: {area!r}")


def _raise_if_error_body(text: str, source: str) -> None:
    """Detecta los errores que FIRMS devuelve con HTTP 200 y cuerpo de texto."""
    head = text.lstrip()[:400]
    lowered = head.lower()

    error_markers = (
        "invalid map_key",
        "invalid mapkey",
        "transaction limit",
        "you have exceeded",
        "unauthorized",
        "error",
    )
    looks_like_csv = head.startswith("country_id") or head.startswith("latitude")

    if not looks_like_csv and any(marker in lowered for marker in error_markers):
        raise FirmsAPIError(
            f"FIRMS rechazó la consulta (fuente={source}). Respuesta: {head!r}. "
            "Revisa que la MAP_KEY sea válida y que no se haya superado la cuota "
            "de transacciones."
        )

    if not head.strip():
        raise FirmsAPIError(
            f"FIRMS devolvió una respuesta vacía (fuente={source})."
        )


def _normalize_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Selecciona las columnas de interés, tipa los numéricos y añade la fecha-hora."""
    available = [c for c in EXPECTED_COLUMNS if c in frame.columns]
    result = frame.loc[:, available].copy()

    # Las fuentes MODIS traen `brightness` en vez de `bright_ti4`; se homogeneiza
    # para que el resto del pipeline vea siempre el mismo nombre de columna.
    if "bright_ti4" not in result.columns and "brightness" in frame.columns:
        result["bright_ti4"] = pd.to_numeric(frame["brightness"], errors="coerce")

    for column in ("latitude", "longitude", "frp", "bright_ti4"):
        if column in result.columns:
            result[column] = pd.to_numeric(result[column], errors="coerce")

    # Faltantes: se garantiza el contrato de columnas aunque la fuente no las traiga.
    for column in EXPECTED_COLUMNS:
        if column not in result.columns:
            result[column] = pd.Series(dtype="object")

    if "acq_date" in result.columns and "acq_time" in result.columns:
        # acq_time viene como HHMM sin ceros a la izquierda (p. ej. 32 -> 00:32).
        times = result["acq_time"].astype(str).str.zfill(4)
        result["acq_datetime"] = pd.to_datetime(
            result["acq_date"].astype(str) + " " + times,
            format="%Y-%m-%d %H%M",
            errors="coerce",
        )

    return result.loc[:, EXPECTED_COLUMNS + ["acq_datetime"]]


def _build_parser() -> argparse.ArgumentParser:
    """Define la interfaz de línea de comandos."""
    parser = argparse.ArgumentParser(
        prog="python -m src.data.download_firms",
        description=(
            "Descarga focos de calor activos de NASA FIRMS para el área "
            "configurada. Requiere FIRMS_MAP_KEY en el .env (credencial "
            "server-side: no debe exponerse al navegador)."
        ),
    )
    parser.add_argument(
        "--days",
        type=int,
        default=1,
        help=f"Días hacia atrás desde hoy, entre 1 y {MAX_DAYS} (por defecto: 1).",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=settings.FIRMS_SOURCE,
        help=f"Fuente FIRMS (por defecto: {settings.FIRMS_SOURCE}).",
    )
    parser.add_argument(
        "--area",
        type=str,
        default=settings.FIRMS_AREA,
        help=(
            "Bounding box 'oeste,sur,este,norte' en grados decimales "
            f"(por defecto: {settings.FIRMS_AREA})."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Ruta del CSV de salida. Si se omite, se imprime un resumen por "
            "consola sin escribir nada."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Punto de entrada del CLI. Devuelve el código de salida del proceso."""
    args = _build_parser().parse_args(argv)

    try:
        frame = fetch_firms_csv(
            map_key=settings.FIRMS_MAP_KEY,
            area=args.area,
            days=args.days,
            source=args.source,
        )
    except (ValueError, FirmsAPIError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Focos descargados: {len(frame)} (fuente={args.source}, días={args.days})")

    if not frame.empty and frame["frp"].notna().any():
        print(
            f"FRP — mín: {frame['frp'].min():.1f} MW · "
            f"máx: {frame['frp'].max():.1f} MW · "
            f"media: {frame['frp'].mean():.1f} MW"
        )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(args.output, index=False)
        print(f"Guardado en: {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
