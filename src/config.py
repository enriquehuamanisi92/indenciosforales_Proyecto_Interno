"""Configuración central del sistema SIDIF-Andes.

Única fuente de verdad de los parámetros del proyecto. Todo módulo que necesite
una ruta, un hiperparámetro o una credencial la lee de aquí, nunca la define por
su cuenta.

Los valores se leen del archivo `.env` (ver `.env.example`). Los que no estén
definidos toman el valor por defecto declarado en `Settings`, que corresponde a
la configuración reportada en el Informe de Avance N° 2.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

from pydantic import field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

# Raíz del repositorio: este archivo vive en <raíz>/src/config.py
ROOT_DIR = Path(__file__).resolve().parent.parent


def _split_csv(value: Any) -> Any:
    """Convierte "a,b,c" en ["a", "b", "c"].

    Las variables de entorno son siempre texto plano. Sin esto, pydantic-settings
    intentaría interpretar el valor como JSON y fallaría.
    """
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return value


class Settings(BaseSettings):
    """Parámetros del sistema. Instanciar vía el singleton `settings`."""

    model_config = SettingsConfigDict(
        env_file=ROOT_DIR / ".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    # ------------------------------------------------------------------ Rutas
    ROOT: Path = ROOT_DIR
    DATA_RAW: Path = ROOT_DIR / "data" / "raw"
    DATA_INTERIM: Path = ROOT_DIR / "data" / "interim"
    DATA_PROCESSED: Path = ROOT_DIR / "data" / "processed"
    MODELS_DIR: Path = ROOT_DIR / "models"
    REPORTS_DIR: Path = ROOT_DIR / "reports"
    METRICS_DIR: Path = ROOT_DIR / "reports" / "metrics"
    FIGURES_DIR: Path = ROOT_DIR / "reports" / "figures"

    # ------------------------------------------------------------- Inferencia
    # Ver api/services/model_loader.py — único punto de simulación del sistema.
    USE_MOCK_MODEL: bool = True

    MODEL_PATH: Path = ROOT_DIR / "models" / "cnn_incendios_andes.h5"
    ENSEMBLE_PATHS: Annotated[list[str], NoDecode] = [
        "models/model_seed42.h5",
        "models/model_seed137.h5",
        "models/model_seed256.h5",
    ]
    ENSEMBLE_WEIGHTS: Annotated[list[float], NoDecode] = [0.35, 0.33, 0.32]
    ENSEMBLE_SEEDS: tuple[int, int, int] = (42, 137, 256)

    # Umbral óptimo hallado por barrido sobre el conjunto de validación.
    # Ver src/evaluation/threshold_search.py y la Tabla 5 del Anexo 1.
    CLASSIFICATION_THRESHOLD: float = 0.52

    MODEL_VERSION: str = "2.4.1"

    # ------------------------------------------------------------------ Datos
    INPUT_SIZE: tuple[int, int] = (256, 256)
    N_BANDS: int = 6
    BAND_NAMES: list[str] = ["R", "G", "B", "NIR", "SWIR1", "SWIR2"]
    TARGET_RESOLUTION_M: int = 30
    COMPOSITE_DAYS: int = 15

    # Tamaños de los conjuntos (Tabla del dataset, Informe N° 2).
    SPLIT_RATIOS: tuple[float, float, float] = (0.70, 0.15, 0.15)
    SPLIT_SEED: int = 42

    # ----------------------------------------------------------- Entrenamiento
    EPOCHS: int = 50
    BATCH_SIZE: int = 32
    LEARNING_RATE: float = 1e-4
    EARLY_STOPPING_PATIENCE: int = 10

    # Resultado de la búsqueda de hiperparámetros: 187 experimentos,
    # 3,742 horas de GPU. Mejor configuración: experimento #143 (F1=0.9387 val).
    OPTIMAL_HPARAMS: dict[str, Any] = {
        "learning_rate": 0.0005,
        "batch_size": 64,
        "dropout_1": 0.4,
        "dropout_2": 0.3,
        "filters": (64, 128, 256, 512),
        "early_stopping_patience": 15,
    }

    # --------------------------------------------------------------- Regiones
    REGIONS: list[str] = ["Junín", "Cusco", "Ayacucho", "Cajamarca"]

    # ------------------------------------------------------------------ FIRMS
    # La MAP_KEY es server-side. Nunca debe exponerse al navegador.
    FIRMS_MAP_KEY: str | None = None
    FIRMS_AREA: str = "-82,-19,-68,0"
    FIRMS_SOURCE: str = "VIIRS_SNPP_NRT"

    # -------------------------------------------------------------------- API
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    CORS_ORIGINS: Annotated[list[str], NoDecode] = ["http://localhost:5173"]

    # -------------------------------------------------------------- Validadores
    _split_paths = field_validator("ENSEMBLE_PATHS", mode="before")(_split_csv)
    _split_origins = field_validator("CORS_ORIGINS", mode="before")(_split_csv)

    @field_validator("ENSEMBLE_WEIGHTS", mode="before")
    @classmethod
    def _parse_weights(cls, value: Any) -> Any:
        parsed = _split_csv(value)
        if isinstance(parsed, list):
            return [float(w) for w in parsed]
        return parsed

    @field_validator("ENSEMBLE_WEIGHTS")
    @classmethod
    def _weights_must_sum_to_one(cls, value: list[float]) -> list[float]:
        total = sum(value)
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"ENSEMBLE_WEIGHTS debe sumar 1.0, suma {total:.4f}: {value}"
            )
        return value

    @field_validator("CLASSIFICATION_THRESHOLD")
    @classmethod
    def _threshold_in_range(cls, value: float) -> float:
        if not 0.0 < value < 1.0:
            raise ValueError(f"CLASSIFICATION_THRESHOLD debe estar en (0,1), got {value}")
        return value

    # -------------------------------------------------------------- Utilidades
    @property
    def ensemble_model_paths(self) -> list[Path]:
        """Rutas del ensemble resueltas contra la raíz del repositorio."""
        return [self.ROOT / p for p in self.ENSEMBLE_PATHS]

    @property
    def input_shape(self) -> tuple[int, int, int]:
        """Forma de entrada del modelo: (256, 256, 6)."""
        return (*self.INPUT_SIZE, self.N_BANDS)

    def firms_bbox(self) -> tuple[float, float, float, float]:
        """FIRMS_AREA como tupla (oeste, sur, este, norte)."""
        west, south, east, north = (float(v) for v in self.FIRMS_AREA.split(","))
        return west, south, east, north


settings = Settings()
