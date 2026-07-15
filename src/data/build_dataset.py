"""Construcción del dataset final: apilado de bandas, parcheo y partición.

Último eslabón del pipeline. Toma las escenas ya corregidas
(`radiometric_correction`), remuestreadas a 30 m (`resample`) y compuestas por
quincena (`temporal_composite`), y produce los `.npy` que consume el
entrenamiento:

    escena 6-banda  →  stack_bands   →  (alto, ancho, 6)
                    →  extract_patches → (n, 256, 256, 6)
                    →  split_dataset  → train / val / test
                    →  save_split     → X.npy + y.npy

`stack_bands`, `extract_patches`, `split_dataset` y `save_split` son numpy puro:
sólo se toca rasterio si a `stack_bands` se le pasan rutas de GeoTIFF.

Partición del dataset (Informe de Avance N° 2)::

    Conjunto       Imágenes  Con incendio  Sin incendio
    Entrenamiento    12,000       4,200        7,800
    Validación        2,570         900        1,670
    Prueba            2,570         900        1,670
    Total            17,140       6,000       11,140

Ver `_allocate_counts` para la política de redondeo que reproduce exactamente
esos tamaños a partir de `settings.SPLIT_RATIOS`.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import settings

# Nombres de los conjuntos, en el mismo orden que `settings.SPLIT_RATIOS`.
SPLIT_NAMES = ("train", "val", "test")

# Política de redondeo de los tamaños de partición (ver `_allocate_counts`).
SPLIT_ROUNDING_STEP = 10
SPLIT_ROUNDING_MIN_SAMPLES = 1_000


def stack_bands(band_paths: list[str | Path | np.ndarray]) -> np.ndarray:
    """Apila las 6 bandas de una escena en un único array `(alto, ancho, 6)`.

    El orden de `band_paths` **es** el orden de las bandas del tensor de entrada
    del modelo: debe coincidir con `settings.BAND_NAMES`
    (R, G, B, NIR, SWIR1, SWIR2). Un orden distinto entrena un modelo que
    interpreta SWIR como si fuera rojo.

    Args:
        band_paths: Las `settings.N_BANDS` bandas de la escena, en orden. Cada
            elemento puede ser un array 2-D ya cargado, una ruta `.npy` o una
            ruta de GeoTIFF (esto último requiere rasterio).

    Returns:
        Array `float32` de forma `(alto, ancho, settings.N_BANDS)`. Con escenas
        ya recortadas al tamaño de entrada del modelo, eso es 256×256×6.

    Raises:
        ValueError: si no se reciben exactamente `settings.N_BANDS` bandas, si
            alguna no es 2-D o si no todas comparten la misma forma.
        FileNotFoundError: si alguna ruta no existe.
        ImportError: si se pasan GeoTIFF y rasterio no está instalado.
    """
    if len(band_paths) != settings.N_BANDS:
        raise ValueError(
            f"Se esperaban {settings.N_BANDS} bandas "
            f"({', '.join(settings.BAND_NAMES)}), se recibieron {len(band_paths)}."
        )

    bands: list[np.ndarray] = []
    for position, source in enumerate(band_paths):
        band = _read_band(source)

        if band.ndim != 2:
            raise ValueError(
                f"La banda {settings.BAND_NAMES[position]} debe ser 2-D "
                f"(alto, ancho), se recibió forma {band.shape}."
            )
        bands.append(band)

    shapes = {band.shape for band in bands}
    if len(shapes) > 1:
        raise ValueError(
            "Todas las bandas deben tener la misma forma para apilarse; se "
            f"recibieron: {sorted(shapes)}. Alinéalas antes con "
            "resample.align_scenes()."
        )

    return np.stack(bands, axis=-1).astype(np.float32)


def extract_patches(
    scene: np.ndarray,
    patch_size: int = settings.INPUT_SIZE[0],
    stride: int = settings.INPUT_SIZE[0],
) -> np.ndarray:
    """Recorta una escena en parches cuadrados con ventana deslizante.

    Los parches incompletos del borde derecho e inferior se descartan: rellenar
    con ceros metería superficie inexistente en la entrada del modelo. Con
    `stride == patch_size` (por defecto) los parches son disjuntos y teselan la
    escena; con `stride < patch_size` se solapan, lo que aumenta el número de
    muestras a costa de correlación entre ellas.

    Args:
        scene: Escena `(alto, ancho, bandas)` o `(alto, ancho)`.
        patch_size: Lado del parche en píxeles. Por defecto 256
            (`settings.INPUT_SIZE`).
        stride: Paso de la ventana en píxeles. Por defecto 256.

    Returns:
        Array de forma `(n, patch_size, patch_size, bandas)` — o
        `(n, patch_size, patch_size)` si la escena es 2-D. Si la escena es más
        pequeña que un parche, `n` vale 0.

    Raises:
        ValueError: si `patch_size` o `stride` no son positivos, o si `scene` no
            es 2-D ni 3-D.
    """
    array = np.asarray(scene)
    if array.ndim not in (2, 3):
        raise ValueError(
            "scene debe tener forma (alto, ancho) o (alto, ancho, bandas), "
            f"se recibió forma {array.shape}"
        )
    if patch_size < 1:
        raise ValueError(f"patch_size debe ser >= 1, se recibió: {patch_size}")
    if stride < 1:
        raise ValueError(f"stride debe ser >= 1, se recibió: {stride}")

    height, width = array.shape[:2]
    rows = range(0, height - patch_size + 1, stride)
    columns = range(0, width - patch_size + 1, stride)

    patches = [
        array[row : row + patch_size, column : column + patch_size]
        for row in rows
        for column in columns
    ]

    if not patches:
        empty_shape = (0, patch_size, patch_size) + (
            (array.shape[2],) if array.ndim == 3 else ()
        )
        return np.empty(empty_shape, dtype=array.dtype)

    return np.stack(patches, axis=0)


def split_dataset(
    patches: np.ndarray,
    labels: np.ndarray,
    ratios: tuple[float, float, float] = settings.SPLIT_RATIOS,
    stratify: bool = True,
    seed: int = settings.SPLIT_SEED,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Parte el dataset en entrenamiento / validación / prueba.

    Con `stratify=True` el reparto se hace **dentro de cada clase**, de modo que
    la proporción incendio/no-incendio de los tres conjuntos sea la del dataset
    completo. Importa: las clases están desbalanceadas (6,000 vs 11,140) y una
    partición ciega puede dejar el conjunto de prueba con una proporción de
    incendios distinta a la de entrenamiento, lo que sesga las métricas.

    Los tamaños se redondean según la política descrita en `_allocate_counts`.
    Sobre las 17,140 muestras del proyecto y con `settings.SPLIT_RATIOS`
    (0.70, 0.15, 0.15) devuelve exactamente 12,000 / 2,570 / 2,570 — la tabla
    del Informe N° 2, también en su desglose por clase (4,200/7,800 ·
    900/1,670 · 900/1,670).

    El orden de las muestras dentro de cada conjunto queda barajado: si las
    clases salieran agrupadas, los primeros lotes del generador serían de una
    sola clase.

    Args:
        patches: Muestras `(n, ...)`. Sólo se indexa por el primer eje, así que
            sirve cualquier array alineado con `labels`.
        labels: Etiquetas `(n,)`.
        ratios: Proporciones (train, val, test). Deben sumar 1.0.
        stratify: Si es `True` reparte por clase; si no, sobre el conjunto entero.
        seed: Semilla del barajado, para que la partición sea reproducible.

    Returns:
        Dict `{"train": (X, y), "val": (X, y), "test": (X, y)}`.

    Raises:
        ValueError: si `patches` y `labels` no tienen la misma longitud, si
            `ratios` no son tres valores no negativos que sumen 1.0, o si el
            dataset está vacío.
    """
    features = np.asarray(patches)
    targets = np.asarray(labels).ravel()

    if len(features) != len(targets):
        raise ValueError(
            f"patches y labels deben tener la misma longitud: {len(features)} != "
            f"{len(targets)}"
        )
    if len(features) == 0:
        raise ValueError("El dataset está vacío: no hay nada que partir.")

    if len(ratios) != 3:
        raise ValueError(
            f"ratios debe tener 3 valores (train, val, test), se recibieron "
            f"{len(ratios)}: {ratios}"
        )
    if any(r < 0 for r in ratios):
        raise ValueError(f"Las proporciones no pueden ser negativas: {ratios}")
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(
            f"Las proporciones deben sumar 1.0, suman {sum(ratios):.6f}: {ratios}"
        )

    rng = np.random.default_rng(seed)
    split_indices: dict[str, list[np.ndarray]] = {name: [] for name in SPLIT_NAMES}

    if stratify:
        groups = [np.flatnonzero(targets == value) for value in np.unique(targets)]
    else:
        groups = [np.arange(len(targets))]

    for group in groups:
        shuffled = group.copy()
        rng.shuffle(shuffled)

        counts = _allocate_counts(len(shuffled), ratios)
        offset = 0
        for name, count in zip(SPLIT_NAMES, counts):
            split_indices[name].append(shuffled[offset : offset + count])
            offset += count

    result: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name in SPLIT_NAMES:
        indices = (
            np.concatenate(split_indices[name])
            if split_indices[name]
            else np.empty(0, dtype=int)
        )
        rng.shuffle(indices)
        result[name] = (features[indices], targets[indices])

    return result


def save_split(X: np.ndarray, y: np.ndarray, output_dir: str | Path) -> dict[str, Path]:
    """Guarda un conjunto como `X.npy` + `y.npy` en `output_dir`.

    Se usa `.npy` y no un formato de imagen porque hay que preservar 6 bandas en
    `float32`: PNG/JPEG no pueden. El array resultante se puede volver a abrir
    con `np.load(..., mmap_mode="r")`, que es como lo lee `MultibandGenerator`
    sin cargar el dataset entero en RAM.

    Args:
        X: Parches `(n, alto, ancho, bandas)`.
        y: Etiquetas `(n,)`.
        output_dir: Directorio de destino, típicamente
            `data/processed/{train,val,test}`. Se crea si no existe.

    Returns:
        Dict `{"X": ruta_X, "y": ruta_y}`.

    Raises:
        ValueError: si `X` e `y` no tienen la misma longitud.
    """
    features = np.asarray(X)
    targets = np.asarray(y).ravel()

    if len(features) != len(targets):
        raise ValueError(
            f"X e y deben tener la misma longitud: {len(features)} != {len(targets)}"
        )

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    paths = {"X": destination / "X.npy", "y": destination / "y.npy"}
    np.save(paths["X"], features.astype(np.float32))
    np.save(paths["y"], targets.astype(np.uint8))

    return paths


def _allocate_counts(n: int, ratios: tuple[float, float, float]) -> list[int]:
    """Reparte `n` muestras entre los conjuntos, conservando el total exacto.

    Dos políticas, según el tamaño del grupo:

    - **Grupos grandes** (`n >= SPLIT_ROUNDING_MIN_SAMPLES`): los tamaños se
      redondean a la decena más cercana (`SPLIT_ROUNDING_STEP`) y el último
      conjunto absorbe el resto. Es la convención del Informe N° 2, que declara
      los conjuntos en cifras redondas; sobre 11,140 no-incendios da
      7,800 / 1,670 / 1,670 en vez del 7,798 / 1,671 / 1,671 estrictamente
      proporcional. El sesgo máximo es de media decena por conjunto — a esta
      escala, irrelevante para las métricas.
    - **Grupos pequeños** (y como respaldo si el redondeo produjera un conjunto
      vacío o un resto negativo): método del resto mayor (Hamilton), que reparte
      lo más cerca posible de la proporción exacta sin perder ni inventar
      muestras.

    En ambos casos `sum(resultado) == n`, siempre.
    """
    if n <= 0:
        return [0, 0, 0]

    raw = [n * ratio for ratio in ratios]

    if n >= SPLIT_ROUNDING_MIN_SAMPLES:
        rounded = [
            int(round(value / SPLIT_ROUNDING_STEP)) * SPLIT_ROUNDING_STEP
            for value in raw[:-1]
        ]
        remainder = n - sum(rounded)
        candidate = rounded + [remainder]

        wrong_sign = any(count < 0 for count in candidate)
        lost_a_split = any(
            count == 0 and ratio > 0 for count, ratio in zip(candidate, ratios)
        )
        if not wrong_sign and not lost_a_split:
            return candidate

    # Resto mayor (Hamilton).
    floors = [int(np.floor(value)) for value in raw]
    leftover = n - sum(floors)
    order = sorted(range(len(raw)), key=lambda i: raw[i] - floors[i], reverse=True)

    for position in range(leftover):
        floors[order[position % len(order)]] += 1

    return floors


def _read_band(source: str | Path | np.ndarray) -> np.ndarray:
    """Carga una banda desde un array en memoria, un `.npy` o un GeoTIFF."""
    if isinstance(source, np.ndarray):
        return np.asarray(source, dtype=np.float32)

    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"No existe la banda: {path}")

    if path.suffix.lower() == ".npy":
        return np.load(path).astype(np.float32)

    try:
        import rasterio
    except ImportError as exc:
        raise ImportError(
            f"rasterio es necesario para leer bandas en GeoTIFF ({path.name}). "
            "Instalar con: pip install -r requirements-geo.txt "
            "(o pasa arrays de numpy / archivos .npy)."
        ) from exc

    with rasterio.open(path) as src:
        return src.read(1, masked=True).filled(np.nan).astype(np.float32)


def _name_tokens(stem: str) -> set[str]:
    """Trocea el nombre de un archivo en tokens en minúscula.

    Separadores: `_`, `-`, `.` y espacios.
    """
    return {token for token in re.split(r"[_\-.\s]+", stem.lower()) if token}


def _collect_scene_bands(scene_dir: Path) -> list[Path]:
    """Localiza los 6 archivos de banda de una escena, en el orden de BAND_NAMES.

    Busca, para cada nombre de `settings.BAND_NAMES`, el archivo del directorio
    que lo lleve como **token** del nombre, separado por `_`, `-`, `.` o espacio
    (p. ej. `SWIR1` en `escena_2022-08-01_SWIR1.tif`). La comparación es por
    token y no por subcadena: `R` está contenido en `NIR` y en `SWIR1`, así que
    buscar subcadenas asignaría la misma banda tres veces.
    """
    candidates = sorted(
        path
        for path in scene_dir.iterdir()
        if path.suffix.lower() in (".tif", ".tiff", ".npy")
    )

    band_paths: list[Path] = []
    for band_name in settings.BAND_NAMES:
        matches = [
            path
            for path in candidates
            if band_name.lower() in _name_tokens(path.stem)
        ]
        if not matches:
            raise ValueError(
                f"En {scene_dir} no se encontró ningún archivo para la banda "
                f"{band_name!r}. Se esperan {settings.N_BANDS} archivos, uno por "
                f"banda: {', '.join(settings.BAND_NAMES)}."
            )
        if len(matches) > 1:
            raise ValueError(
                f"En {scene_dir} hay {len(matches)} archivos que coinciden con la "
                f"banda {band_name!r}: {[m.name for m in matches]}. El nombre debe "
                "ser inequívoco."
            )
        band_paths.append(matches[0])

    return band_paths


def _build_parser() -> argparse.ArgumentParser:
    """Define la interfaz de línea de comandos."""
    parser = argparse.ArgumentParser(
        prog="python -m src.data.build_dataset",
        description=(
            "Construye el dataset de entrenamiento a partir de escenas compuestas. "
            "Cada escena es un subdirectorio de --input-dir con un archivo por "
            f"banda ({', '.join(settings.BAND_NAMES)}); --labels indica qué "
            "escenas contienen incendio."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Formato de --labels (CSV):\n"
            "  scene_id,label\n"
            "  junin_2022-08-01,1\n"
            "  cusco_2022-08-01,0\n"
        ),
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=settings.DATA_INTERIM / "composites",
        help="Directorio con un subdirectorio por escena (por defecto: %(default)s).",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        required=True,
        help="CSV con las columnas scene_id,label (1 = incendio, 0 = no incendio).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=settings.DATA_PROCESSED,
        help="Directorio de salida (por defecto: %(default)s).",
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        default=settings.INPUT_SIZE[0],
        help="Lado del parche en píxeles (por defecto: %(default)s).",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=settings.INPUT_SIZE[0],
        help="Paso de la ventana en píxeles (por defecto: %(default)s).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=settings.SPLIT_SEED,
        help="Semilla de la partición (por defecto: %(default)s).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Punto de entrada del CLI. Devuelve el código de salida del proceso."""
    args = _build_parser().parse_args(argv)

    if not args.input_dir.is_dir():
        print(
            f"Error: no existe el directorio de entrada: {args.input_dir}",
            file=sys.stderr,
        )
        return 1
    if not args.labels.is_file():
        print(f"Error: no existe el CSV de etiquetas: {args.labels}", file=sys.stderr)
        return 1

    labels_frame = pd.read_csv(args.labels)
    missing_columns = {"scene_id", "label"} - set(labels_frame.columns)
    if missing_columns:
        print(
            f"Error: al CSV de etiquetas le faltan las columnas: "
            f"{sorted(missing_columns)}",
            file=sys.stderr,
        )
        return 1

    label_by_scene = dict(
        zip(labels_frame["scene_id"].astype(str), labels_frame["label"].astype(int))
    )

    all_patches: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    scene_dirs = sorted(path for path in args.input_dir.iterdir() if path.is_dir())
    if not scene_dirs:
        print(
            f"Error: {args.input_dir} no contiene ningún subdirectorio de escena.",
            file=sys.stderr,
        )
        return 1

    for scene_dir in scene_dirs:
        if scene_dir.name not in label_by_scene:
            print(f"  Aviso: {scene_dir.name} no está en el CSV; se omite.")
            continue

        try:
            band_paths = _collect_scene_bands(scene_dir)
            scene = stack_bands(band_paths)
        except (ValueError, ImportError, FileNotFoundError) as exc:
            print(f"Error procesando {scene_dir.name}: {exc}", file=sys.stderr)
            return 1

        patches = extract_patches(scene, args.patch_size, args.stride)
        if len(patches) == 0:
            print(
                f"  Aviso: {scene_dir.name} ({scene.shape[0]}×{scene.shape[1]}) es "
                f"menor que un parche de {args.patch_size}px; se omite."
            )
            continue

        all_patches.append(patches)
        all_labels.append(
            np.full(len(patches), label_by_scene[scene_dir.name], dtype=np.uint8)
        )
        print(f"  {scene_dir.name}: {len(patches)} parches")

    if not all_patches:
        print("Error: no se extrajo ningún parche.", file=sys.stderr)
        return 1

    X = np.concatenate(all_patches, axis=0)
    y = np.concatenate(all_labels, axis=0)
    print(f"\nTotal: {len(X)} parches · {int(y.sum())} con incendio")

    splits = split_dataset(X, y, stratify=True, seed=args.seed)

    for name, (split_x, split_y) in splits.items():
        paths = save_split(split_x, split_y, args.output_dir / name)
        print(
            f"{name:>5}: {len(split_x):>6} parches "
            f"({int(split_y.sum())} con incendio) -> {paths['X'].parent}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
