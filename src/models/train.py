"""Entrenamiento de la CNN y del ensemble de tres modelos.

Contiene el bucle de entrenamiento con los callbacks del informe y la rutina que
entrena los tres modelos del ensemble sobre subconjuntos solapados al 80%.

Igual que `cnn_architecture`, TensorFlow/Keras se importa dentro de las funciones
para que el módulo pueda importarse sin TensorFlow instalado.

CLI:
    python -m src.models.train --epochs 50 --output models/

Espera los `.npy` que produce `src/data/build_dataset.py`:
    data/processed/train/X.npy · data/processed/train/y.npy
    data/processed/val/X.npy   · data/processed/val/y.npy
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.config import settings
from src.models.cnn_architecture import build_cnn, compile_model

# Parámetros de ReduceLROnPlateau. La paciencia se fija a la mitad de la del early
# stopping para que el recorte de learning rate ocurra antes de cortar por completo.
_REDUCE_LR_FACTOR = 0.5
_REDUCE_LR_MIN_LR = 1e-7


def _require_keras() -> Any:
    """Importa Keras bajo demanda, con un mensaje claro si no está instalado."""
    try:
        from tensorflow import keras
    except ImportError as exc:
        raise ImportError(
            "TensorFlow es necesario para entrenar el modelo. "
            "Instalar con: pip install -r requirements.txt"
        ) from exc
    return keras


def _default_callbacks(
    checkpoint_path: Path,
    log_path: Path,
    patience: int,
) -> list[Any]:
    """Arma los cuatro callbacks del protocolo de entrenamiento del informe.

    - EarlyStopping: corta cuando `val_loss` deja de mejorar y restaura los mejores pesos.
    - ModelCheckpoint: guarda sólo el mejor modelo según `val_loss`.
    - ReduceLROnPlateau: recorta el learning rate a la mitad al estancarse.
    - CSVLogger: deja la traza de cada época en disco para reproducir las curvas.
    """
    keras = _require_keras()

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    return [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            save_best_only=True,
            monitor="val_loss",
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=_REDUCE_LR_FACTOR,
            patience=max(1, patience // 2),
            min_lr=_REDUCE_LR_MIN_LR,
            verbose=1,
        ),
        keras.callbacks.CSVLogger(str(log_path), append=False),
    ]


def train(
    model: Any,
    train_gen: Any,
    val_gen: Any,
    epochs: int | None = None,
    callbacks: list[Any] | None = None,
) -> Any:
    """Entrena un modelo ya compilado.

    Args:
        model: modelo compilado (ver `cnn_architecture.compile_model`).
        train_gen: generador/`keras.utils.Sequence` de entrenamiento, o una tupla
            `(X, y)` de arrays numpy.
        val_gen: lo mismo para validación.
        epochs: número de épocas. Por defecto `settings.EPOCHS` (50).
        callbacks: lista de callbacks. Si es None se usan los cuatro por defecto
            (early stopping, checkpoint, reducción de LR y log CSV).

    Returns:
        El objeto `History` devuelto por `model.fit`.

    Raises:
        ImportError: si TensorFlow no está instalado.
    """
    _require_keras()

    if epochs is None:
        epochs = settings.EPOCHS

    if callbacks is None:
        callbacks = _default_callbacks(
            checkpoint_path=settings.MODELS_DIR / "cnn_incendios_andes.h5",
            log_path=settings.MODELS_DIR / "training_log.csv",
            patience=settings.EARLY_STOPPING_PATIENCE,
        )

    # Se aceptan tanto arrays `(X, y)` como generadores: `fit` los trata distinto.
    if isinstance(train_gen, (tuple, list)) and len(train_gen) == 2:
        x_train, y_train = train_gen
        return model.fit(
            x_train,
            y_train,
            validation_data=tuple(val_gen) if val_gen is not None else None,
            epochs=epochs,
            batch_size=settings.BATCH_SIZE,
            callbacks=callbacks,
            verbose=1,
        )

    return model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1,
    )


def _overlapping_subsets(
    n_samples: int,
    seeds: Sequence[int],
    overlap: float,
) -> list[np.ndarray]:
    """Genera los índices de los subconjuntos solapados del ensemble.

    Cada modelo recibe un subconjunto de tamaño `s` formado por dos partes:

    - un NÚCLEO común de `overlap`·s muestras, idéntico para los tres modelos;
    - una porción PRIVADA de (1−`overlap`)·s muestras, disjunta entre modelos.

    Así el solapamiento por pares es exactamente `overlap` (0.8), que es lo que pide
    el protocolo, y ningún modelo ve muestras repetidas.

    El tamaño `s` sale de exigir que las muestras usadas quepan en el conjunto:

        núcleo + k·privadas = s·overlap + k·s·(1−overlap) ≤ n
        ⇒  s = n / (overlap + k·(1−overlap))

    Con n=12,000, overlap=0.8 y k=3 modelos: s = 12,000/1.4 = 8,571 muestras por
    modelo, de las cuales 6,857 son compartidas (80%) y 1,714 privadas (20%).

    El reparto se sortea con `settings.SPLIT_SEED`, así que es reproducible entre
    corridas; las semillas de los modelos (42, 137, 256) diversifican la
    inicialización de pesos, no el reparto.
    """
    n_models = len(seeds)
    if not 0.0 <= overlap < 1.0:
        raise ValueError(f"`overlap` debe estar en [0,1), recibió {overlap}")
    if n_models == 0:
        raise ValueError("Se necesita al menos una semilla para entrenar el ensemble")

    # Tamaño de subconjunto que hace que el solape sea exactamente `overlap` sin
    # reutilizar muestras entre las porciones privadas.
    subset_size = int(n_samples // (overlap + n_models * (1.0 - overlap)))
    n_core = int(round(overlap * subset_size))
    n_private = subset_size - n_core

    # Redondear puede pasarse por una muestra; se ajusta hasta que quepa.
    while n_core + n_models * n_private > n_samples and subset_size > n_models:
        subset_size -= 1
        n_core = int(round(overlap * subset_size))
        n_private = subset_size - n_core

    if subset_size < 1 or (n_private < 1 and overlap > 0.0):
        raise ValueError(
            f"Hay muy pocas muestras ({n_samples}) para repartir {n_models} "
            f"subconjuntos con solapamiento {overlap}"
        )

    shuffled = np.random.default_rng(settings.SPLIT_SEED).permutation(n_samples)
    core = shuffled[:n_core]

    subsets: list[np.ndarray] = []
    for index in range(n_models):
        start = n_core + index * n_private
        private = shuffled[start : start + n_private]
        subsets.append(np.sort(np.concatenate([core, private])).astype(int))

    return subsets


def train_ensemble(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    seeds: Sequence[int] = settings.ENSEMBLE_SEEDS,
    overlap: float = 0.8,
    output_dir: Path | None = None,
    epochs: int | None = None,
) -> dict[int, Any]:
    """Entrena los tres modelos del ensemble sobre subconjuntos solapados al 80%.

    Cada modelo se entrena con su propia semilla (42, 137, 256) sobre un subconjunto
    distinto del conjunto de entrenamiento, y se guarda como `model_seed{N}.h5` en
    `output_dir`. La validación es la misma para los tres, para que las curvas sean
    comparables.

    Args:
        x_train, y_train: conjunto de entrenamiento completo.
        x_val, y_val: conjunto de validación.
        seeds: semillas de los modelos. Por defecto `settings.ENSEMBLE_SEEDS`.
        overlap: fracción de muestras compartidas entre los subconjuntos (0.8).
        output_dir: destino de los `.h5`. Por defecto `settings.MODELS_DIR`.
        epochs: épocas por modelo. Por defecto `settings.EPOCHS`.

    Returns:
        Un dict `{semilla: History}` con el historial de cada modelo.

    Raises:
        ImportError: si TensorFlow no está instalado.
        ValueError: si `overlap` está fuera de [0,1) o faltan muestras.
    """
    keras = _require_keras()

    if output_dir is None:
        output_dir = settings.MODELS_DIR
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    x_train = np.asarray(x_train)
    y_train = np.asarray(y_train)

    if len(x_train) != len(y_train):
        raise ValueError(
            f"x_train e y_train deben tener el mismo largo: "
            f"{len(x_train)} vs {len(y_train)}"
        )

    subsets = _overlapping_subsets(len(x_train), seeds, overlap)

    histories: dict[int, Any] = {}
    for seed, subset in zip(seeds, subsets):
        # La semilla fija la inicialización de pesos y el barajado de Keras, además
        # del subconjunto: dos fuentes de diversidad para el ensemble.
        keras.utils.set_random_seed(seed)

        model = compile_model(build_cnn(input_shape=settings.input_shape))

        callbacks = _default_callbacks(
            checkpoint_path=output_dir / f"model_seed{seed}.h5",
            log_path=output_dir / f"training_log_seed{seed}.csv",
            patience=settings.EARLY_STOPPING_PATIENCE,
        )

        histories[seed] = train(
            model,
            (x_train[subset], y_train[subset]),
            (x_val, y_val),
            epochs=epochs,
            callbacks=callbacks,
        )

    return histories


def _load_split(name: str) -> tuple[np.ndarray, np.ndarray]:
    """Carga un split (`train`, `val` o `test`) desde `data/processed/`."""
    split_dir = settings.DATA_PROCESSED / name
    x_path, y_path = split_dir / "X.npy", split_dir / "y.npy"
    if not x_path.exists() or not y_path.exists():
        raise FileNotFoundError(
            f"No se encontró el split '{name}' en {split_dir}. "
            f"Generarlo primero con: python -m src.data.build_dataset"
        )
    return np.load(x_path), np.load(y_path)


def main() -> None:
    """Punto de entrada de la CLI de entrenamiento."""
    parser = argparse.ArgumentParser(
        description="Entrena la CNN de detección de incendios de SIDIF-Andes."
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=settings.EPOCHS,
        help=f"Número de épocas (por defecto {settings.EPOCHS}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=settings.MODELS_DIR,
        help="Directorio donde guardar los modelos entrenados.",
    )
    parser.add_argument(
        "--ensemble",
        action="store_true",
        help="Entrena los tres modelos del ensemble en lugar de un modelo único.",
    )
    parser.add_argument(
        "--optimal",
        action="store_true",
        help="Usa los hiperparámetros óptimos (experimento #143) en el modelo único.",
    )
    args = parser.parse_args()

    x_train, y_train = _load_split("train")
    x_val, y_val = _load_split("val")

    if args.ensemble:
        train_ensemble(
            x_train,
            y_train,
            x_val,
            y_val,
            output_dir=args.output,
            epochs=args.epochs,
        )
        return

    if args.optimal:
        from src.models.cnn_architecture import build_optimal_cnn

        model = build_optimal_cnn()
    else:
        model = compile_model(build_cnn(input_shape=settings.input_shape))

    model.summary()

    output_dir = Path(args.output)
    callbacks = _default_callbacks(
        checkpoint_path=output_dir / "cnn_incendios_andes.h5",
        log_path=output_dir / "training_log.csv",
        patience=settings.EARLY_STOPPING_PATIENCE,
    )
    train(model, (x_train, y_train), (x_val, y_val), epochs=args.epochs, callbacks=callbacks)


if __name__ == "__main__":
    main()
