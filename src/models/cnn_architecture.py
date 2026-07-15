"""Arquitectura de la red convolucional de detección de incendios.

Implementa exactamente las 19 capas de la Tabla 8 del Informe de Avance N° 2.
La entrada es un parche multiespectral de 256×256×6 (R, G, B, NIR, SWIR1, SWIR2)
y la salida una probabilidad escalar de presencia de incendio.

TensorFlow/Keras se importa DENTRO de las funciones, no a nivel de módulo: así el
resto del sistema (API, evaluación, ensemble, post-procesamiento) puede importarse
y ejecutarse en entornos donde TensorFlow no está instalado.

--------------------------------------------------------------------------------
Conteo de parámetros — configuración base (filtros 32/64/128/256, entrada 256×256×6)
--------------------------------------------------------------------------------
Calculado a mano a partir de la tabla del informe. Fórmulas:
  Conv2D  : k·k·C_in·F + F          (3×3, padding='same', bias)
  BatchNorm: 4·C  (2·C entrenables γ, β + 2·C no entrenables μ, σ²)
  Dense   : N_in·N_out + N_out

  #   Capa                  Salida          Parámetros
  --  --------------------  --------------  -----------
   1  InputLayer            256×256×6                 0
   2  Conv2D(32, 3×3)       256×256×32            1,760   = 3·3·6·32 + 32
   3  BatchNormalization    256×256×32              128   = 4·32
   4  MaxPooling2D(2×2)     128×128×32                0
   5  Conv2D(64, 3×3)       128×128×64           18,496   = 3·3·32·64 + 64
   6  BatchNormalization    128×128×64              256   = 4·64
   7  MaxPooling2D(2×2)     64×64×64                  0
   8  Conv2D(128, 3×3)      64×64×128            73,856   = 3·3·64·128 + 128
   9  BatchNormalization    64×64×128               512   = 4·128
  10  MaxPooling2D(2×2)     32×32×128                 0
  11  Conv2D(256, 3×3)      32×32×256           295,168   = 3·3·128·256 + 256
  12  BatchNormalization    32×32×256             1,024   = 4·256
  13  MaxPooling2D(2×2)     16×16×256                 0
  14  Flatten               65,536                    0   = 16·16·256
  15  Dense(512, ReLU)      512              33,554,944   = 65,536·512 + 512
  16  Dropout(0.5)          512                       0
  17  Dense(128, ReLU)      128                  65,664   = 512·128 + 128
  18  Dropout(0.5)          128                       0
  19  Dense(1, sigmoid)     1                       129   = 128·1 + 1
  --  --------------------  --------------  -----------
      TOTAL                                   34,011,937
      Entrenables                             34,010,977
      No entrenables (medias/varianzas BN)           960   = 2·(32+64+128+256)

DISCREPANCIA DOCUMENTADA (no se corrige la arquitectura para taparla):
  El PLAN.md afirma "~8.4M parámetros en la capa densa". La tabla de 19 capas da
  33,554,944 (~33.5M) en la Dense de 512, no 8.4M. El valor 8.4M correspondería a
  un Flatten de 16,384 = 8·8·256 (8,388,608 + 512 = 8,389,120 ≈ 8.4M), es decir a
  CINCO bloques de pooling (256→128→64→32→16→8) o a una entrada de 128×128. Con los
  cuatro bloques que declara la tabla, el Flatten es 65,536 y la aritmética no da
  8.4M. Se respeta la tabla de 19 capas, que es la especificación normativa.

--------------------------------------------------------------------------------
Conteo de parámetros — configuración óptima (filtros 64/128/256/512)
--------------------------------------------------------------------------------
  Conv2D(64)   :   3,520   |  BN:   256
  Conv2D(128)  :  73,856   |  BN:   512
  Conv2D(256)  : 295,168   |  BN: 1,024
  Conv2D(512)  : 1,180,160 |  BN: 2,048
  Flatten      : 131,072 = 16·16·512
  Dense(512)   : 67,109,376  = 131,072·512 + 512
  Dense(128)   : 65,664
  Dense(1)     : 129
  TOTAL        : 68,731,713   (entrenables 68,729,793; no entrenables 1,920)
"""

from __future__ import annotations

from typing import Any, Sequence

from src.config import settings

# Número de capas de la arquitectura canónica (Tabla 8, Informe N° 2).
#
# OJO: la tabla cuenta la capa de entrada como capa #1. Keras NO la incluye en
# `model.layers` (la Sequential la trata como especificación de entrada, no como
# capa), de modo que `len(model.layers)` devuelve 18 y `model.summary()` lista 18
# filas. Son las mismas 19 capas de la tabla; sólo cambia la convención de conteo.
N_LAYERS = 19


def _require_keras() -> Any:
    """Importa Keras bajo demanda, con un mensaje claro si no está instalado."""
    try:
        from tensorflow import keras
    except ImportError as exc:
        raise ImportError(
            "TensorFlow es necesario para construir el modelo. "
            "Instalar con: pip install -r requirements.txt"
        ) from exc
    return keras


def build_cnn(
    input_shape: tuple[int, int, int] | None = None,
    filters: Sequence[int] = (32, 64, 128, 256),
    dense_units: Sequence[int] = (512, 128),
    dropout: Sequence[float] = (0.5, 0.5),
) -> Any:
    """Construye la CNN de 19 capas de la Tabla 8 del Informe de Avance N° 2.

    La red son cuatro bloques `Conv2D → BatchNormalization → MaxPooling2D` seguidos
    de un clasificador denso `Flatten → Dense → Dropout → Dense → Dropout → Dense`.
    Todas las convoluciones son 3×3 con `padding='same'` y activación ReLU, de modo
    que sólo el pooling reduce la resolución espacial (256 → 128 → 64 → 32 → 16).

    Args:
        input_shape: forma del parche de entrada. Por defecto `settings.input_shape`,
            es decir (256, 256, 6).
        filters: número de filtros de los cuatro bloques convolucionales.
        dense_units: neuronas de las dos capas densas ocultas.
        dropout: tasas de las dos capas de dropout.

    Returns:
        Un `keras.Model` sin compilar con exactamente 19 capas.

    Raises:
        ImportError: si TensorFlow no está instalado.
        ValueError: si las longitudes de `filters`, `dense_units` o `dropout` no son
            las que exige la arquitectura de 19 capas.
    """
    keras = _require_keras()

    if input_shape is None:
        input_shape = settings.input_shape

    filters = tuple(filters)
    dense_units = tuple(dense_units)
    dropout = tuple(dropout)

    # La cuenta de 19 capas depende de estas longitudes: 1 entrada + 4 bloques de 3
    # capas + Flatten + 2×(Dense+Dropout) + Dense de salida = 19.
    if len(filters) != 4:
        raise ValueError(
            f"`filters` debe tener 4 elementos (4 bloques convolucionales), "
            f"recibió {len(filters)}: {filters}"
        )
    if len(dense_units) != 2:
        raise ValueError(
            f"`dense_units` debe tener 2 elementos (2 densas ocultas), "
            f"recibió {len(dense_units)}: {dense_units}"
        )
    if len(dropout) != 2:
        raise ValueError(
            f"`dropout` debe tener 2 elementos (2 capas de dropout), "
            f"recibió {len(dropout)}: {dropout}"
        )
    if len(input_shape) != 3:
        raise ValueError(
            f"`input_shape` debe ser (alto, ancho, bandas), recibió {input_shape}"
        )
    for rate in dropout:
        if not 0.0 <= rate < 1.0:
            raise ValueError(f"Las tasas de dropout deben estar en [0,1), recibió {rate}")

    layers = keras.layers
    model = keras.Sequential(name="sidif_cnn")

    # Capa 1 — Entrada: 256×256×6
    model.add(layers.InputLayer(input_shape=input_shape, name="entrada"))

    # Capas 2–13 — Cuatro bloques Conv2D → BatchNormalization → MaxPooling2D.
    # Cada bloque divide a la mitad la resolución espacial: 256→128→64→32→16.
    for index, n_filters in enumerate(filters, start=1):
        model.add(
            layers.Conv2D(
                n_filters,
                (3, 3),
                padding="same",
                activation="relu",
                name=f"conv{index}",
            )
        )
        model.add(layers.BatchNormalization(name=f"bn{index}"))
        model.add(layers.MaxPooling2D((2, 2), name=f"pool{index}"))

    # Capa 14 — Flatten: 16×16×256 = 65,536 con la configuración base.
    model.add(layers.Flatten(name="flatten"))

    # Capas 15–18 — Clasificador denso con dropout.
    model.add(layers.Dense(dense_units[0], activation="relu", name="dense1"))
    model.add(layers.Dropout(dropout[0], name="dropout1"))
    model.add(layers.Dense(dense_units[1], activation="relu", name="dense2"))
    model.add(layers.Dropout(dropout[1], name="dropout2"))

    # Capa 19 — Salida: una neurona sigmoide (probabilidad de incendio).
    model.add(layers.Dense(1, activation="sigmoid", name="salida"))

    return model


def compile_model(model: Any, learning_rate: float | None = None) -> Any:
    """Compila el modelo con la configuración del informe.

    Optimizador Adam, pérdida `binary_crossentropy` y las métricas reportadas:
    accuracy, precision, recall y AUC-ROC.

    Args:
        model: modelo devuelto por `build_cnn`.
        learning_rate: tasa de aprendizaje. Por defecto `settings.LEARNING_RATE` (1e-4).

    Returns:
        El mismo modelo, ya compilado.

    Raises:
        ImportError: si TensorFlow no está instalado.
    """
    keras = _require_keras()

    if learning_rate is None:
        learning_rate = settings.LEARNING_RATE

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
            keras.metrics.AUC(name="auc"),
        ],
    )
    return model


def build_optimal_cnn() -> Any:
    """Construye y compila la variante con los hiperparámetros óptimos.

    Corresponde al experimento #143 de la búsqueda de hiperparámetros (187
    experimentos, F1=0.9387 en validación): filtros 64/128/256/512, dropout 0.4/0.3
    y learning rate 5e-4. Los valores se leen de `settings.OPTIMAL_HPARAMS`, no se
    redefinen aquí.

    Reutiliza `build_cnn`: es la misma arquitectura de 19 capas, sólo cambian los
    hiperparámetros.

    Returns:
        Un `keras.Model` compilado con la configuración óptima.

    Raises:
        ImportError: si TensorFlow no está instalado.
    """
    hparams = settings.OPTIMAL_HPARAMS

    model = build_cnn(
        input_shape=settings.input_shape,
        filters=tuple(hparams["filters"]),
        dense_units=(512, 128),
        dropout=(hparams["dropout_1"], hparams["dropout_2"]),
    )
    return compile_model(model, learning_rate=hparams["learning_rate"])
