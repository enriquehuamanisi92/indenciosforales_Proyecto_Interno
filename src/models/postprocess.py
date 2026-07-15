"""Post-procesamiento espacial de los mapas de predicción (Anexo 7.4, Informe N° 3).

Un incendio real ocupa varios píxeles contiguos: a 30 m de resolución, una detección
de un solo píxel aislado en medio de terreno negativo es casi siempre un falso
positivo (suelo desnudo muy reflectante, actividad geotérmica, reflejo especular en
agua). El filtro de coherencia espacial 3×3 reclasifica esas detecciones aisladas.

Según el Informe N° 3, el filtro lleva los falsos positivos de 72 a 43 (−40.3%) y la
especificidad de 95.69% a 97.12%, a cambio de 6 falsos negativos más (+7.7%).

Módulo numpy/scipy puro: no importa TensorFlow. Opera sobre el mapa de probabilidades
que produce el modelo (o el ensemble), no sobre el modelo mismo.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import generic_filter

# Tamaño de ventana por defecto: 3×3, el del informe.
DEFAULT_WINDOW_SIZE = 3


def _reclassify_window(window: np.ndarray) -> float:
    """Decide el valor del píxel central a partir de su vecindad aplanada.

    `generic_filter` entrega la ventana ya aplanada, así que el píxel central es el
    elemento del medio. La regla:

    - Central negativo → se queda negativo (el filtro nunca crea detecciones nuevas).
    - Central positivo sin ningún otro positivo en la ventana → aislado, se reclasifica
      a 0.
    - Central positivo con al menos un vecino positivo → se conserva.

    Los píxeles fuera del mapa entran como 0 (`mode='constant'`, `cval=0`), de modo que
    un positivo aislado en el borde se detecta igual que uno del interior.
    """
    center = window[window.size // 2]
    if center <= 0:
        return 0.0
    # window.sum() > 1 ⇔ hay al menos un positivo además del central.
    return 1.0 if window.sum() > 1 else 0.0


def spatial_coherence_filter(
    prediction_map: np.ndarray,
    window_size: int = DEFAULT_WINDOW_SIZE,
    threshold: float = 0.5,
) -> np.ndarray:
    """Elimina las detecciones aisladas de un mapa de predicción.

    Binariza `prediction_map` con `threshold` y recorre el mapa con una ventana
    `window_size × window_size` (`scipy.ndimage.generic_filter`, `mode='constant'`,
    `cval=0`). Un píxel positivo que no tiene ningún otro positivo en su vecindad se
    reclasifica como negativo. Los bloques compactos sobreviven intactos: cada uno de
    sus píxeles, incluidos los de los bordes y las esquinas del bloque, tiene al menos
    un vecino positivo que lo sostiene.

    Criterio y idempotencia
    -----------------------
    La regla exacta es "positivo sin ningún vecino positivo", que es el caso extremo
    de una vecindad mayoritariamente negativa (8 de 9 celdas negativas, o 9 de 9 en
    los bordes). Se descartó una regla de mayoría estricta —eliminar todo positivo con
    menos de la mitad de la ventana positiva— porque erosiona el contorno de los
    bloques compactos: la esquina de un bloque sólido sólo tiene 3 vecinos positivos y
    la mayoría la borraría, dejando el bloque mordido y, al reaplicar el filtro,
    erosionándolo otra vez. Esa regla no sería idempotente ni respetaría el requisito
    de que un bloque compacto sobreviva intacto.

    Con la regla implementada el filtro SÍ es idempotente. Si un píxel A sobrevive es
    porque tiene un vecino positivo B; pero entonces B también tiene un vecino positivo
    (el propio A) y tampoco se elimina. Es decir, ningún píxel eliminado sostenía a un
    superviviente, así que la segunda pasada no encuentra nada nuevo que borrar:
    `f(f(x)) == f(x)`.

    Args:
        prediction_map: mapa 2-D de probabilidades en [0,1] (o ya binarizado).
        window_size: lado de la ventana de vecindad. Debe ser impar y ≥ 3.
        threshold: umbral de binarización. Por defecto 0.5; para replicar el sistema
            en producción se usa `settings.CLASSIFICATION_THRESHOLD` (0.52).

    Returns:
        Mapa binario `uint8` de la misma forma que la entrada, con las detecciones
        aisladas ya reclasificadas a 0.

    Raises:
        ValueError: si el mapa no es 2-D, si `window_size` es par o menor que 3, o si
            `threshold` está fuera de (0,1).
    """
    prediction_map = np.asarray(prediction_map, dtype=float)

    if prediction_map.ndim != 2:
        raise ValueError(
            f"`prediction_map` debe ser un mapa 2-D, recibió {prediction_map.ndim} "
            f"dimensiones: {prediction_map.shape}"
        )
    if window_size < 3 or window_size % 2 == 0:
        raise ValueError(
            f"`window_size` debe ser impar y mayor o igual a 3 para tener un píxel central, "
            f"recibió {window_size}"
        )
    if not 0.0 < threshold < 1.0:
        raise ValueError(f"`threshold` debe estar en (0,1), recibió {threshold}")

    binary = (prediction_map >= threshold).astype(float)

    # cval=0: fuera del mapa no hay incendio. Así los bordes se evalúan con la misma
    # regla que el interior, sin tratamiento especial.
    filtered = generic_filter(
        binary,
        _reclassify_window,
        size=window_size,
        mode="constant",
        cval=0.0,
    )

    return filtered.astype(np.uint8)
