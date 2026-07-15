"""Aumento de datos para parches multiespectrales de 256×256×6.

El Informe de Avance N° 1 ya lo señala: `ImageDataGenerator.flow_from_directory`
de Keras **no sirve para 6 bandas**. Carga las imágenes con PIL, que sólo maneja
1, 3 o 4 canales, así que SWIR1 y SWIR2 —las bandas que más información aportan
sobre una superficie quemada— se perderían por el camino.

La solución es doble:

- **Funciones sueltas** (`rotate_90`, `flip_horizontal`, `adjust_brightness`...):
  numpy puro, operan sobre `(alto, ancho, bandas)` con cualquier número de
  bandas y se pueden probar sin TensorFlow instalado.
- **`MultibandGenerator`**: un `keras.utils.Sequence` propio que sirve lotes
  desde arrays `.npy` ya construidos por `build_dataset` y aplica esas
  transformaciones al vuelo.

`build_image_data_generator` se conserva porque los notebooks lo usan como
referencia sobre subconjuntos RGB (3 bandas), pero **no es el camino de
entrenamiento del modelo**: ese es `MultibandGenerator`.

Sobre las transformaciones elegidas: todas son invariancias reales del problema.
Un incendio sigue siendo un incendio rotado 90° o reflejado — las escenas
satelitales no tienen "arriba". El brillo y el contraste simulan la variación de
iluminación entre estaciones y ángulos solares; el ruido gaussiano, el ruido
radiométrico del sensor. No se usan deformaciones de perspectiva ni recortes:
alterarían la escala del píxel, que en un producto de 30 m es información física.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.config import settings

# Rango del factor de brillo y de contraste (Informe de Avance N° 1).
BRIGHTNESS_RANGE = (0.8, 1.2)
CONTRAST_RANGE = (0.8, 1.2)

# Desviación estándar del ruido gaussiano, en unidades de reflectancia
# normalizada [0, 1]. 1% del rango: perceptible para el modelo, muy por debajo de
# la señal térmica de una quema.
NOISE_SIGMA = 0.01

# Construida bajo demanda por `__getattr__` para no importar keras al importar
# el módulo (ver nota al final del archivo).
_MULTIBAND_GENERATOR_CLASS: type | None = None


def rotate_90(arr: np.ndarray, k: int = 1) -> np.ndarray:
    """Rota el parche `k` × 90° en sentido antihorario sobre el plano espacial.

    Args:
        arr: Parche `(alto, ancho, bandas)` o `(alto, ancho)`.
        k: Número de cuartos de vuelta. 1 → 90°, 2 → 180°, 3 → 270°.

    Returns:
        Parche rotado, mismo dtype. Con `k` par la forma se conserva; con `k`
        impar y un parche no cuadrado, alto y ancho se intercambian.

    Raises:
        ValueError: si `arr` no es 2-D ni 3-D.
    """
    _validate_patch(arr)
    # axes=(0, 1) fija la rotación al plano espacial: el eje de bandas no se toca.
    return np.rot90(arr, k=k, axes=(0, 1))


def flip_horizontal(arr: np.ndarray) -> np.ndarray:
    """Refleja el parche sobre el eje vertical (izquierda ↔ derecha)."""
    _validate_patch(arr)
    return np.flip(arr, axis=1)


def flip_vertical(arr: np.ndarray) -> np.ndarray:
    """Refleja el parche sobre el eje horizontal (arriba ↔ abajo)."""
    _validate_patch(arr)
    return np.flip(arr, axis=0)


def adjust_brightness(arr: np.ndarray, factor: float) -> np.ndarray:
    """Escala la reflectancia del parche por `factor` y recorta a [0, 1].

    Simula la variación de iluminación entre fechas y ángulos solares.

    Args:
        arr: Parche normalizado en [0, 1].
        factor: Multiplicador. El rango del proyecto es `BRIGHTNESS_RANGE`
            (0.8–1.2), pero se admite cualquier valor no negativo.

    Returns:
        Parche `float32` en [0, 1].

    Raises:
        ValueError: si `factor` es negativo o si `arr` no es 2-D ni 3-D.
    """
    _validate_patch(arr)
    if factor < 0:
        raise ValueError(f"factor de brillo no puede ser negativo: {factor}")

    return np.clip(np.asarray(arr, dtype=np.float32) * np.float32(factor), 0.0, 1.0)


def adjust_contrast(arr: np.ndarray, factor: float) -> np.ndarray:
    """Ajusta el contraste del parche alrededor de su media, y recorta a [0, 1].

    Aplica `salida = media + factor · (entrada − media)`, con la media calculada
    **por banda**: cada banda espectral tiene su propio nivel base y usar una
    media global desplazaría unas bandas respecto de otras, alterando los índices
    espectrales (NDVI, NBR) que dan la señal de quema.

    Args:
        arr: Parche normalizado en [0, 1].
        factor: 1.0 no cambia nada; <1 aplana el contraste, >1 lo realza. El
            rango del proyecto es `CONTRAST_RANGE` (0.8–1.2).

    Returns:
        Parche `float32` en [0, 1].

    Raises:
        ValueError: si `factor` es negativo o si `arr` no es 2-D ni 3-D.
    """
    _validate_patch(arr)
    if factor < 0:
        raise ValueError(f"factor de contraste no puede ser negativo: {factor}")

    array = np.asarray(arr, dtype=np.float32)

    if array.ndim == 3:
        mean = np.nanmean(array, axis=(0, 1), keepdims=True)
    else:
        mean = np.nanmean(array)

    adjusted = mean + (array - mean) * np.float32(factor)
    return np.clip(adjusted, 0.0, 1.0).astype(np.float32)


def add_gaussian_noise(
    arr: np.ndarray,
    sigma: float = NOISE_SIGMA,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Suma ruido gaussiano de media 0 al parche y recorta a [0, 1].

    Modela el ruido radiométrico del sensor. Es aumento de datos: perturba la
    entrada para que el modelo no se aferre a valores exactos de reflectancia.

    Args:
        arr: Parche normalizado en [0, 1].
        sigma: Desviación estándar del ruido, en unidades de reflectancia.
        rng: Generador de numpy. Pásalo para obtener resultados reproducibles;
            si es `None` se crea uno nuevo.

    Returns:
        Parche `float32` en [0, 1].

    Raises:
        ValueError: si `sigma` es negativo o si `arr` no es 2-D ni 3-D.
    """
    _validate_patch(arr)
    if sigma < 0:
        raise ValueError(f"sigma no puede ser negativo: {sigma}")

    array = np.asarray(arr, dtype=np.float32)
    if sigma == 0:
        return array.copy()

    generator = rng if rng is not None else np.random.default_rng()
    noise = generator.normal(loc=0.0, scale=sigma, size=array.shape)

    return np.clip(array + noise.astype(np.float32), 0.0, 1.0).astype(np.float32)


def augment_patch(
    arr: np.ndarray,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Aplica una combinación aleatoria de las transformaciones a un parche.

    Es la función que `MultibandGenerator` usa por muestra. La política:

    - una rotación de 0/90/180/270° (elegida uniformemente),
    - flip horizontal con probabilidad 1/2,
    - flip vertical con probabilidad 1/2,
    - brillo con factor uniforme en `BRIGHTNESS_RANGE`,
    - contraste con factor uniforme en `CONTRAST_RANGE`,
    - ruido gaussiano de `NOISE_SIGMA`.

    Los factores de brillo y contraste siempre se aplican: su rango incluye el
    1.0 (sin cambio), así que muestrear de él ya cubre el caso neutro.

    Args:
        arr: Parche `(alto, ancho, bandas)` normalizado en [0, 1].
        rng: Generador de numpy. Pásalo para reproducibilidad.

    Returns:
        Parche aumentado, `float32`, con la forma original (las rotaciones de 90°
        y 270° sólo cambian la forma si el parche no es cuadrado; los del
        proyecto son 256×256).
    """
    _validate_patch(arr)
    generator = rng if rng is not None else np.random.default_rng()

    patch = np.asarray(arr, dtype=np.float32)

    patch = rotate_90(patch, k=int(generator.integers(0, 4)))

    if generator.random() < 0.5:
        patch = flip_horizontal(patch)
    if generator.random() < 0.5:
        patch = flip_vertical(patch)

    patch = adjust_brightness(patch, float(generator.uniform(*BRIGHTNESS_RANGE)))
    patch = adjust_contrast(patch, float(generator.uniform(*CONTRAST_RANGE)))
    patch = add_gaussian_noise(patch, sigma=NOISE_SIGMA, rng=generator)

    # `rot90` y `flip` devuelven vistas; se materializa para no arrastrar
    # referencias al array original dentro del lote.
    return np.ascontiguousarray(patch, dtype=np.float32)


def build_image_data_generator(**overrides: Any):
    """Devuelve un `ImageDataGenerator` de Keras con la configuración del informe.

    ⚠️ Sólo para exploración con 3 bandas (RGB) en los notebooks. Para entrenar el
    modelo de 6 bandas usa `MultibandGenerator`: `flow_from_directory` carga las
    imágenes con PIL y no puede representar SWIR1 ni SWIR2.

    Args:
        **overrides: Argumentos que se pasan tal cual a `ImageDataGenerator`,
            sobrescribiendo los del proyecto.

    Returns:
        Una instancia de `keras.preprocessing.image.ImageDataGenerator`.

    Raises:
        ImportError: si TensorFlow/Keras no está instalado.
    """
    keras = _import_keras()

    config: dict[str, Any] = {
        "rotation_range": 90,
        "horizontal_flip": True,
        "vertical_flip": True,
        "brightness_range": list(BRIGHTNESS_RANGE),
        "fill_mode": "reflect",
    }
    config.update(overrides)

    return keras.preprocessing.image.ImageDataGenerator(**config)


def _validate_patch(arr: np.ndarray) -> None:
    """Comprueba que el parche tenga forma (alto, ancho) o (alto, ancho, bandas)."""
    array = np.asarray(arr)
    if array.ndim not in (2, 3):
        raise ValueError(
            "El parche debe tener forma (alto, ancho) o (alto, ancho, bandas), "
            f"se recibió forma {array.shape}"
        )
    if array.size == 0:
        raise ValueError("El parche está vacío.")


def _import_keras():
    """Importa keras de forma diferida, con un mensaje claro si falta."""
    try:
        from tensorflow import keras
    except ImportError as exc:
        raise ImportError(
            "TensorFlow/Keras es necesario para el generador de entrenamiento. "
            "Instalar con: pip install -r requirements.txt"
        ) from exc
    return keras


def _build_multiband_generator_class() -> type:
    """Define `MultibandGenerator` heredando de `keras.utils.Sequence`.

    La clase se construye dentro de una función porque su clase base vive en
    keras: declararla a nivel de módulo obligaría a importar TensorFlow sólo por
    hacer `import src.data.augmentation`, y el resto del pipeline (y los tests)
    funcionan sin él. `__getattr__` del módulo llama a esta función la primera vez
    que alguien accede al nombre `MultibandGenerator`, así que desde fuera se usa
    exactamente igual que una clase normal:

        from src.data.augmentation import MultibandGenerator
    """
    keras = _import_keras()

    class MultibandGenerator(keras.utils.Sequence):
        """Generador de lotes para parches de 256×256×6, con aumento al vuelo.

        Sustituye a `flow_from_directory`, que no soporta 6 bandas. Sirve los
        parches desde un array en memoria o desde un `.npy` mapeado a disco — el
        dataset completo (17,140 × 256 × 256 × 6 en float32) no cabe en RAM, así
        que `mmap_mode="r"` es el modo de uso normal.

        Args:
            X: Parches `(n, alto, ancho, bandas)`, o ruta a un `.npy` con esa
                forma. Se espera reflectancia normalizada en [0, 1].
            y: Etiquetas `(n,)` binarias (1 = incendio), o ruta a un `.npy`.
            batch_size: Tamaño de lote. Por defecto `settings.BATCH_SIZE`.
            augment: Si es `True` aplica `augment_patch` a cada muestra. Debe ser
                `False` en validación y prueba: aumentar ahí mediría el
                desempeño sobre imágenes que no existen.
            shuffle: Si es `True` baraja el orden de las muestras en cada época.
            seed: Semilla del generador aleatorio. Por defecto
                `settings.SPLIT_SEED`.

        Raises:
            ValueError: si `X` e `y` no tienen la misma longitud, si `X` no es
                4-D o si su número de bandas no es `settings.N_BANDS`.
        """

        def __init__(
            self,
            X: np.ndarray | str | Path,
            y: np.ndarray | str | Path,
            batch_size: int = settings.BATCH_SIZE,
            augment: bool = True,
            shuffle: bool = True,
            seed: int = settings.SPLIT_SEED,
        ) -> None:
            super().__init__()

            self.X = _load_array(X, mmap=True)
            self.y = np.asarray(_load_array(y, mmap=False)).ravel()

            if self.X.ndim != 4:
                raise ValueError(
                    "X debe tener forma (n, alto, ancho, bandas), "
                    f"se recibió forma {self.X.shape}"
                )
            if self.X.shape[-1] != settings.N_BANDS:
                raise ValueError(
                    f"X debe tener {settings.N_BANDS} bandas "
                    f"({', '.join(settings.BAND_NAMES)}), "
                    f"se recibieron {self.X.shape[-1]}."
                )
            if len(self.X) != len(self.y):
                raise ValueError(
                    f"X e y deben tener la misma longitud: {len(self.X)} != "
                    f"{len(self.y)}"
                )
            if batch_size < 1:
                raise ValueError(f"batch_size debe ser >= 1, se recibió: {batch_size}")

            self.batch_size = int(batch_size)
            self.augment = bool(augment)
            self.shuffle = bool(shuffle)
            self.rng = np.random.default_rng(seed)
            self.indices = np.arange(len(self.X))

            if self.shuffle:
                self.rng.shuffle(self.indices)

        def __len__(self) -> int:
            """Número de lotes por época (el último puede ser parcial)."""
            return int(np.ceil(len(self.indices) / self.batch_size))

        def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray]:
            """Devuelve el lote `index` como `(X_lote, y_lote)`."""
            if index < 0 or index >= len(self):
                raise IndexError(
                    f"Índice de lote fuera de rango: {index} (hay {len(self)} lotes)."
                )

            start = index * self.batch_size
            batch_indices = self.indices[start : start + self.batch_size]

            batch_x = np.asarray(self.X[batch_indices], dtype=np.float32)
            batch_y = np.asarray(self.y[batch_indices], dtype=np.float32)

            if self.augment:
                batch_x = np.stack(
                    [augment_patch(patch, rng=self.rng) for patch in batch_x]
                )

            return batch_x, batch_y

        def on_epoch_end(self) -> None:
            """Rebaraja el orden de las muestras al terminar cada época."""
            if self.shuffle:
                self.rng.shuffle(self.indices)

    return MultibandGenerator


def _load_array(source: np.ndarray | str | Path, mmap: bool) -> np.ndarray:
    """Carga un array desde memoria o desde un `.npy` (opcionalmente mapeado)."""
    if isinstance(source, np.ndarray):
        return source

    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"No existe el archivo de datos: {path}")

    return np.load(path, mmap_mode="r" if mmap else None)


def __getattr__(name: str) -> Any:
    """Resuelve `MultibandGenerator` la primera vez que se accede (PEP 562).

    Permite que `import src.data.augmentation` funcione sin TensorFlow instalado,
    aunque la clase herede de `keras.utils.Sequence`.
    """
    if name == "MultibandGenerator":
        global _MULTIBAND_GENERATOR_CLASS
        if _MULTIBAND_GENERATOR_CLASS is None:
            _MULTIBAND_GENERATOR_CLASS = _build_multiband_generator_class()
        return _MULTIBAND_GENERATOR_CLASS

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BRIGHTNESS_RANGE",
    "CONTRAST_RANGE",
    "NOISE_SIGMA",
    "MultibandGenerator",
    "add_gaussian_noise",
    "adjust_brightness",
    "adjust_contrast",
    "augment_patch",
    "build_image_data_generator",
    "flip_horizontal",
    "flip_vertical",
    "rotate_90",
]
