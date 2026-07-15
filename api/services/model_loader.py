"""Carga del modelo de inferencia.

⚠️ MODO SIMULACIÓN
==================
Si `settings.USE_MOCK_MODEL` es True (por defecto), se instancia `MockCNN` en
lugar de cargar los pesos reales. `MockCNN` reproduce la distribución de
probabilidades reportada en el Anexo 8.1 del Informe de Avance N° 3, pero NO
ejecuta inferencia real sobre las bandas espectrales.

Este es el ÚNICO punto del sistema donde hay simulación. El pipeline de datos
(`src/data/`), la arquitectura CNN (`src/models/cnn_architecture.py`), el
ensemble (`src/models/ensemble.py`), el post-procesamiento
(`src/models/postprocess.py`) y la evaluación (`src/evaluation/`) son
implementaciones reales y funcionales.

Para usar el modelo real:
  1. Colocar `cnn_incendios_andes.h5` en `models/`
  2. `USE_MOCK_MODEL=false` en `.env`
No se requiere ningún otro cambio de código.

El resto del sistema nunca sabe qué predictor le tocó: todos implementan
`BasePredictor`. El API expone la bandera vía `is_simulated` en `/api/health` y
en cada respuesta de `/api/predict`, de modo que el modo simulación es visible
para quien consuma el servicio.
"""

from __future__ import annotations

import hashlib
import time
from abc import ABC, abstractmethod
from functools import lru_cache
from pathlib import Path

import numpy as np

from src.config import settings

__all__ = [
    "BasePredictor",
    "KerasPredictor",
    "MockCNN",
    "EnsemblePredictor",
    "get_predictor",
]


class BasePredictor(ABC):
    """Interfaz común de todo predictor del sistema.

    Cualquier implementación debe aceptar un lote `(n, 256, 256, 6)` y devolver
    `(n,)` probabilidades en [0, 1].
    """

    #: True si las probabilidades no provienen de inferencia real.
    is_simulated: bool = False

    #: Versión reportada en las respuestas del API.
    model_version: str = settings.MODEL_VERSION

    @abstractmethod
    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Devuelve la probabilidad de incendio de cada imagen del lote."""

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Alias de `predict_proba`, por compatibilidad con la API de Keras."""
        return self.predict_proba(x)

    def predict_label(self, x: np.ndarray, threshold: float | None = None) -> np.ndarray:
        """Aplica el umbral de decisión y devuelve etiquetas binarias."""
        if threshold is None:
            threshold = settings.CLASSIFICATION_THRESHOLD
        return (self.predict_proba(x) >= threshold).astype(int)

    @staticmethod
    def _validate_input(x: np.ndarray) -> np.ndarray:
        """Normaliza el lote de entrada y valida su forma.

        Acepta una imagen suelta `(256, 256, 6)` y le añade la dimensión de lote.
        """
        arr = np.asarray(x, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[np.newaxis, ...]
        if arr.ndim != 4:
            raise ValueError(
                f"Se esperaba un lote (n, alto, ancho, bandas) o una imagen "
                f"(alto, ancho, bandas); recibido un array de {arr.ndim} dimensiones."
            )
        if arr.shape[-1] != settings.N_BANDS:
            raise ValueError(
                f"El modelo espera {settings.N_BANDS} bandas "
                f"({', '.join(settings.BAND_NAMES)}); recibidas {arr.shape[-1]}."
            )
        return arr


class KerasPredictor(BasePredictor):
    """Predictor real: carga los pesos entrenados y delega en Keras."""

    is_simulated = False

    def __init__(self, model_path: str | Path | None = None) -> None:
        self.model_path = Path(model_path or settings.MODEL_PATH)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"No se encontró el modelo en {self.model_path}. "
                f"Colocar el archivo .h5 en {settings.MODELS_DIR} o establecer "
                f"USE_MOCK_MODEL=true en .env para operar en modo simulación."
            )
        # TensorFlow se importa aquí y no a nivel de módulo: en modo simulación
        # el API arranca sin tenerlo instalado.
        try:
            from tensorflow import keras
        except ImportError as exc:
            raise ImportError(
                "TensorFlow es necesario para cargar el modelo real. "
                "Instalar con: pip install -r requirements.txt"
            ) from exc

        self._model = keras.models.load_model(self.model_path)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        arr = self._validate_input(x)
        return np.asarray(self._model.predict(arr, verbose=0)).ravel().astype(float)


class MockCNN(BasePredictor):
    """Predictor simulado. NO ejecuta inferencia sobre las bandas espectrales.

    Existe para que el sistema completo —API, frontend, tests de integración— se
    pueda ejecutar sin los 10.5 TB de imágenes ni los pesos entrenados.

    Cómo genera la probabilidad
    ---------------------------
    1. Calcula dos estadísticos reales de la imagen: la media de la banda SWIR1 y
       el NDVI aproximado `(NIR - R) / (NIR + R)`. Un incendio activo eleva la
       reflectancia SWIR y deprime el NDVI, así que el criterio va en la
       dirección física correcta, pero es una heurística de dos números, no una
       red convolucional.
    2. Elige la clase con esa heurística y muestrea la probabilidad de una
       distribución Beta ajustada al histograma del Anexo 8.1:
         - no incendio: Beta(2, 18)  → media ≈ 0.10, cola hasta ≈ 0.25
         - incendio:    Beta(22, 3)  → media ≈ 0.88, rango ≈ 0.75–1.00
    3. Siembra el generador con un hash del contenido de la imagen, de modo que
       la misma imagen devuelve siempre la misma probabilidad. Sin esto, recargar
       la página cambiaría el resultado y la simulación sería evidente por el
       motivo equivocado: no por estar declarada, sino por ser incoherente.
    """

    is_simulated = True

    # Parámetros de las Beta, ajustados al histograma del Anexo 8.1.
    _BETA_NO_FIRE = (2.0, 18.0)
    _BETA_FIRE = (22.0, 3.0)

    # Umbral de la heurística sobre el índice compuesto SWIR/NDVI.
    _HEURISTIC_CUTOFF = 0.42

    # Latencia de referencia del Informe N° 3 para una RTX 3080 (ms/imagen).
    _REFERENCE_LATENCY_S = 0.047

    def __init__(self, simulate_latency: bool = True) -> None:
        self.simulate_latency = simulate_latency

    @staticmethod
    def _fire_index(image: np.ndarray) -> float:
        """Índice compuesto en [0, 1]: alto = firma espectral compatible con fuego.

        Bandas por posición: 0=R, 1=G, 2=B, 3=NIR, 4=SWIR1, 5=SWIR2.
        """
        red = image[..., 0].astype(np.float64)
        nir = image[..., 3].astype(np.float64)
        swir1 = image[..., 4].astype(np.float64)

        denominator = nir + red
        ndvi = np.divide(
            nir - red, denominator, out=np.zeros_like(denominator), where=denominator != 0
        ).mean()

        swir_mean = float(np.clip(swir1.mean(), 0.0, 1.0))

        # NDVI llega en [-1, 1]; se remapea a [0, 1] y se invierte, porque poca
        # vegetación empuja hacia incendio.
        vegetation_penalty = 1.0 - (float(ndvi) + 1.0) / 2.0
        return float(np.clip(0.6 * swir_mean + 0.4 * vegetation_penalty, 0.0, 1.0))

    @staticmethod
    def _seed_from(image: np.ndarray) -> int:
        """Semilla determinista derivada del contenido de la imagen.

        Se usa SHA-256 y no el `hash()` de Python: `hash()` de un `bytes` está
        aleatorizado por proceso (PYTHONHASHSEED), así que la misma imagen daría
        una probabilidad distinta después de reiniciar el servicio. Con SHA-256 el
        resultado es estable entre reinicios y entre máquinas.
        """
        # Se cuantiza antes de hashear: dos lecturas de la misma imagen con
        # ruido de coma flotante deben producir la misma semilla.
        quantized = np.round(np.asarray(image, dtype=np.float64), 6)
        digest = hashlib.sha256(quantized.tobytes()).digest()
        return int.from_bytes(digest[:4], "big")

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        arr = self._validate_input(x)

        if self.simulate_latency:
            time.sleep(self._REFERENCE_LATENCY_S * arr.shape[0])

        probabilities = np.empty(arr.shape[0], dtype=float)
        for i, image in enumerate(arr):
            rng = np.random.default_rng(self._seed_from(image))
            index = self._fire_index(image)
            alpha, beta = (
                self._BETA_FIRE if index >= self._HEURISTIC_CUTOFF else self._BETA_NO_FIRE
            )
            probabilities[i] = float(np.clip(rng.beta(alpha, beta), 0.0, 1.0))

        return probabilities


class EnsemblePredictor(BasePredictor):
    """Combina varios predictores por votación ponderada.

    Es el ensemble del Informe N° 3: tres modelos entrenados con las semillas
    42, 137 y 256, combinados con pesos 0.35 / 0.33 / 0.32.
    """

    def __init__(
        self,
        predictors: list[BasePredictor],
        weights: list[float] | tuple[float, ...] | None = None,
    ) -> None:
        if not predictors:
            raise ValueError("EnsemblePredictor requiere al menos un predictor.")

        weights = list(weights if weights is not None else settings.ENSEMBLE_WEIGHTS)
        if len(weights) != len(predictors):
            raise ValueError(
                f"El número de pesos ({len(weights)}) debe coincidir con el de "
                f"predictores ({len(predictors)})."
            )
        total = sum(weights)
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Los pesos deben sumar 1.0; suman {total:.4f}: {weights}")

        self.predictors = predictors
        self.weights = weights
        # El ensemble es simulado si cualquiera de sus miembros lo es.
        self.is_simulated = any(p.is_simulated for p in predictors)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        arr = self._validate_input(x)
        stacked = np.stack([p.predict_proba(arr) for p in self.predictors], axis=0)
        return np.average(stacked, axis=0, weights=self.weights)


@lru_cache(maxsize=1)
def get_predictor() -> BasePredictor:
    """Devuelve el predictor configurado. Cacheado: se instancia una sola vez.

    Elige según `settings.USE_MOCK_MODEL`. El resto del sistema llama a esta
    función y no necesita saber qué implementación recibió.
    """
    if settings.USE_MOCK_MODEL:
        return MockCNN()
    return KerasPredictor(settings.MODEL_PATH)
