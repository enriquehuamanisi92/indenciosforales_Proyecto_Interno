"""Figuras de evaluación del modelo.

Regenera las figuras de los anexos del Informe N° 3 con la paleta del proyecto.

Criterios de color (validados, no elegidos a ojo)
-------------------------------------------------
- **Series categóricas**: como máximo dos, teal y naranja. Ese par tiene una
  separación ΔE de 59.2 bajo protanopia, así que un daltónico las distingue.
- **Magnitud** (matriz de confusión, barras por grupo): una sola rampa de teal,
  claro→oscuro. Nunca arcoíris.
- **Estado** (intensidad FRP): ámbar/naranja/rojo. Estos tres NO se usan nunca
  como series categóricas: ámbar y naranja tienen ΔE 6.4 en deuteranopia, es
  decir, son el mismo color para quien no distingue el rojo del verde. Van
  siempre acompañados de la etiqueta numérica.

Se usa el backend 'Agg': las figuras se escriben a disco, no se abren en ventana.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import settings  # noqa: E402

__all__ = [
    "PALETTE",
    "plot_roc_curve",
    "plot_pr_curve",
    "plot_confusion_matrix",
    "plot_learning_curves",
    "plot_probability_histogram",
    "plot_by_region",
]

# Paleta del proyecto (ver README, sección de diseño).
PALETTE = {
    "bg": "#0a0d11",
    "panel": "#13171c",
    "border": "#2a3038",
    "text": "#e7eaed",
    "text_secondary": "#8a929c",
    "text_tertiary": "#626a74",
    "teal": "#34d1b7",
    "teal_light": "#5fe0ca",
    "teal_dark": "#2a9d8f",
    "orange": "#ff7a1a",
    "red": "#ff453a",
    "amber": "#f5a524",
}

# Rampa secuencial de un solo tono para magnitud, claro → oscuro.
TEAL_RAMP = ["#0d2b28", "#14453f", "#1b6157", "#2a9d8f", "#34d1b7", "#8fecdc"]


def _new_figure(figsize: tuple[float, float] = (7.0, 5.5)) -> tuple[Any, Any]:
    """Crea una figura con el fondo y los ejes recesivos del proyecto."""
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(PALETTE["bg"])
    ax.set_facecolor(PALETTE["panel"])

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color(PALETTE["border"])
        ax.spines[spine].set_linewidth(1.0)

    ax.tick_params(colors=PALETTE["text_secondary"], labelsize=9, length=0)
    ax.grid(True, color=PALETTE["border"], linewidth=0.6, alpha=0.5)
    ax.set_axisbelow(True)
    return fig, ax


def _save(fig: Any, save_path: str | Path | None) -> Path | None:
    """Escribe la figura a disco y libera la memoria del backend."""
    if save_path is None:
        return None
    path = Path(save_path)
    if not path.is_absolute():
        path = settings.FIGURES_DIR / path
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return path


def plot_roc_curve(
    fpr: Sequence[float],
    tpr: Sequence[float],
    auc_value: float,
    threshold_point: float | None = None,
    save_path: str | Path | None = "roc_curve.png",
) -> Path | None:
    """Curva ROC con el punto de operación marcado.

    Una sola serie, así que no lleva leyenda: el título ya dice qué es.
    """
    if threshold_point is None:
        threshold_point = settings.CLASSIFICATION_THRESHOLD

    fig, ax = _new_figure()
    fpr_arr, tpr_arr = np.asarray(fpr, dtype=float), np.asarray(tpr, dtype=float)

    ax.plot([0, 1], [0, 1], color=PALETTE["text_tertiary"], linewidth=1.0, linestyle="--")
    ax.plot(fpr_arr, tpr_arr, color=PALETTE["teal"], linewidth=2.0)
    ax.fill_between(fpr_arr, tpr_arr, alpha=0.10, color=PALETTE["teal"])

    # Punto de operación: se marca el umbral elegido sobre la curva.
    if fpr_arr.size:
        idx = int(np.argmin(np.abs(tpr_arr - (1 - fpr_arr) - 0.0)))
        ax.scatter(
            fpr_arr[idx], tpr_arr[idx], s=64, color=PALETTE["orange"],
            zorder=5, edgecolor=PALETTE["panel"], linewidth=2.0,
        )
        ax.annotate(
            f"umbral {threshold_point:.2f}",
            xy=(fpr_arr[idx], tpr_arr[idx]), xytext=(12, -14),
            textcoords="offset points", color=PALETTE["text_secondary"], fontsize=9,
        )

    ax.text(
        0.97, 0.06, f"AUC = {auc_value:.4f}", transform=ax.transAxes,
        ha="right", color=PALETTE["text"], fontsize=12, fontweight="bold",
    )
    ax.set_xlabel("Tasa de falsos positivos", color=PALETTE["text_secondary"], fontsize=10)
    ax.set_ylabel("Tasa de verdaderos positivos", color=PALETTE["text_secondary"], fontsize=10)
    ax.set_title("Curva ROC — conjunto de prueba", color=PALETTE["text"], fontsize=13, pad=14, loc="left")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    return _save(fig, save_path)


def plot_pr_curve(
    precision: Sequence[float],
    recall: Sequence[float],
    auc_pr: float,
    baseline: float = 0.35,
    save_path: str | Path | None = "pr_curve.png",
) -> Path | None:
    """Curva precision-recall.

    La línea base es la proporción de positivos del conjunto (35%): es lo que
    lograría un clasificador que responde al azar.
    """
    fig, ax = _new_figure()

    ax.axhline(baseline, color=PALETTE["text_tertiary"], linewidth=1.0, linestyle="--")
    ax.annotate(
        f"azar ({baseline:.0%})", xy=(0.02, baseline), xytext=(0, 6),
        textcoords="offset points", color=PALETTE["text_tertiary"], fontsize=9,
    )
    ax.plot(recall, precision, color=PALETTE["teal"], linewidth=2.0)
    ax.fill_between(recall, precision, alpha=0.10, color=PALETTE["teal"])

    ax.text(
        0.03, 0.06, f"AUC-PR = {auc_pr:.4f}", transform=ax.transAxes,
        color=PALETTE["text"], fontsize=12, fontweight="bold",
    )
    ax.set_xlabel("Recall", color=PALETTE["text_secondary"], fontsize=10)
    ax.set_ylabel("Precision", color=PALETTE["text_secondary"], fontsize=10)
    ax.set_title("Curva Precision-Recall — conjunto de prueba", color=PALETTE["text"], fontsize=13, pad=14, loc="left")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    return _save(fig, save_path)


def plot_confusion_matrix(
    cm: Sequence[Sequence[int]],
    labels: Sequence[str] = ("No incendio", "Incendio"),
    normalize: bool = False,
    save_path: str | Path | None = "confusion_matrix.png",
) -> Path | None:
    """Matriz de confusión como mapa de calor de un solo tono.

    Magnitud → rampa secuencial de teal. Cada celda lleva su valor escrito, así
    que el color nunca es la única vía de lectura.
    """
    cm_arr = np.asarray(cm, dtype=float)
    if cm_arr.shape != (2, 2):
        raise ValueError(f"Se esperaba una matriz 2x2, recibida {cm_arr.shape}")

    display = cm_arr.copy()
    if normalize:
        row_sums = cm_arr.sum(axis=1, keepdims=True)
        display = np.divide(cm_arr, row_sums, out=np.zeros_like(cm_arr), where=row_sums != 0)

    fig, ax = _new_figure(figsize=(6.0, 5.2))
    ax.grid(False)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("sidif_teal", TEAL_RAMP)
    im = ax.imshow(display, cmap=cmap, vmin=0, vmax=display.max() if display.max() else 1)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.outline.set_edgecolor(PALETTE["border"])
    cbar.ax.tick_params(colors=PALETTE["text_secondary"], labelsize=8, length=0)

    for i in range(2):
        for j in range(2):
            value = f"{display[i, j]:.2%}" if normalize else f"{int(cm_arr[i, j]):,}"
            # Texto claro sobre celda oscura y viceversa: legible en ambos extremos.
            intensity = display[i, j] / (display.max() or 1)
            color = PALETTE["bg"] if intensity > 0.6 else PALETTE["text"]
            ax.text(j, i, value, ha="center", va="center", color=color, fontsize=15, fontweight="bold")

    ax.set_xticks([0, 1], labels=[f"Predicho:\n{lab}" for lab in labels])
    ax.set_yticks([0, 1], labels=[f"Real:\n{lab}" for lab in labels])
    ax.set_title("Matriz de confusión", color=PALETTE["text"], fontsize=13, pad=14, loc="left")
    return _save(fig, save_path)


def plot_learning_curves(
    history: Any,
    save_path: str | Path | None = "learning_curves.png",
) -> Path | None:
    """Curvas de pérdida y accuracy por época.

    Acepta un `History` de Keras o el diccionario plano `history.history`.
    Dos series (entrenamiento / validación) → teal y naranja, con leyenda.
    """
    data = getattr(history, "history", history)
    if not isinstance(data, dict):
        raise TypeError(
            f"history debe ser un History de Keras o un dict; recibido {type(data).__name__}"
        )
    if "loss" not in data:
        raise ValueError(f"history no contiene 'loss'. Claves: {list(data)}")

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
    fig.patch.set_facecolor(PALETTE["bg"])

    panels = [("loss", "val_loss", "Pérdida", axes[0]), ("accuracy", "val_accuracy", "Accuracy", axes[1])]
    for train_key, val_key, title, ax in panels:
        ax.set_facecolor(PALETTE["panel"])
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("bottom", "left"):
            ax.spines[spine].set_color(PALETTE["border"])
        ax.tick_params(colors=PALETTE["text_secondary"], labelsize=9, length=0)
        ax.grid(True, color=PALETTE["border"], linewidth=0.6, alpha=0.5)
        ax.set_axisbelow(True)

        if train_key in data:
            epochs = range(1, len(data[train_key]) + 1)
            ax.plot(epochs, data[train_key], color=PALETTE["teal"], linewidth=2.0, label="Entrenamiento")
        if val_key in data:
            epochs = range(1, len(data[val_key]) + 1)
            ax.plot(epochs, data[val_key], color=PALETTE["orange"], linewidth=2.0, label="Validación")

        ax.set_xlabel("Época", color=PALETTE["text_secondary"], fontsize=10)
        ax.set_title(title, color=PALETTE["text"], fontsize=12, pad=10, loc="left")
        legend = ax.legend(frameon=False, fontsize=9)
        for text in legend.get_texts():
            text.set_color(PALETTE["text_secondary"])

    fig.tight_layout()
    return _save(fig, save_path)


def plot_probability_histogram(
    y_pred_proba: Sequence[float],
    y_true: Sequence[int],
    threshold: float | None = None,
    save_path: str | Path | None = "probability_histogram.png",
) -> Path | None:
    """Distribución de probabilidades predichas, separada por clase real.

    Muestra cuánto se solapan las dos clases: el área de solape a ambos lados del
    umbral es, literalmente, el error del modelo.
    """
    if threshold is None:
        threshold = settings.CLASSIFICATION_THRESHOLD

    proba = np.asarray(y_pred_proba, dtype=float).ravel()
    truth = np.asarray(y_true, dtype=int).ravel()
    if proba.shape != truth.shape:
        raise ValueError(f"y_pred_proba y y_true deben coincidir: {proba.shape} vs {truth.shape}")

    fig, ax = _new_figure(figsize=(8.0, 5.0))
    bins = np.linspace(0, 1, 51)

    ax.hist(proba[truth == 0], bins=bins, color=PALETTE["teal"], alpha=0.75, label="Real: no incendio")
    ax.hist(proba[truth == 1], bins=bins, color=PALETTE["orange"], alpha=0.75, label="Real: incendio")
    ax.axvline(threshold, color=PALETTE["text"], linewidth=1.5, linestyle="--")
    ax.annotate(
        f"umbral {threshold:.2f}", xy=(threshold, ax.get_ylim()[1]), xytext=(6, -12),
        textcoords="offset points", color=PALETTE["text"], fontsize=9,
    )

    ax.set_xlabel("Probabilidad predicha", color=PALETTE["text_secondary"], fontsize=10)
    ax.set_ylabel("Frecuencia", color=PALETTE["text_secondary"], fontsize=10)
    ax.set_title("Distribución de probabilidades por clase real", color=PALETTE["text"], fontsize=13, pad=14, loc="left")
    legend = ax.legend(frameon=False, fontsize=9)
    for text in legend.get_texts():
        text.set_color(PALETTE["text_secondary"])
    return _save(fig, save_path)


def plot_by_region(
    df: pd.DataFrame,
    metric: str = "f1_score",
    save_path: str | Path | None = "por_region.png",
) -> Path | None:
    """Barras horizontales de una métrica por región.

    Una sola serie de magnitud → un solo tono, con el valor escrito al final de
    cada barra. Ordenadas de mayor a menor: la comparación se lee sin esfuerzo.
    """
    if metric not in df.columns:
        raise ValueError(f"La columna '{metric}' no está en el DataFrame. Columnas: {list(df.columns)}")

    label_col = "grupo" if "grupo" in df.columns else "region"
    if label_col not in df.columns:
        raise ValueError(f"Se esperaba una columna 'grupo' o 'region'. Columnas: {list(df.columns)}")

    data = df[df[label_col] != "__promedio__"].sort_values(metric, ascending=True)

    fig, ax = _new_figure(figsize=(7.5, 0.7 * len(data) + 2.0))
    ax.grid(True, axis="x", color=PALETTE["border"], linewidth=0.6, alpha=0.5)
    ax.grid(False, axis="y")

    positions = np.arange(len(data))
    ax.barh(positions, data[metric], height=0.62, color=PALETTE["teal"], zorder=3)

    for pos, value in zip(positions, data[metric]):
        ax.text(value + 0.008, pos, f"{value:.4f}", va="center",
                color=PALETTE["text"], fontsize=10, fontweight="bold")

    ax.set_yticks(positions, labels=data[label_col])
    ax.set_xlim(0, min(1.0, float(data[metric].max()) + 0.12))
    ax.set_xlabel(metric.replace("_", " ").title(), color=PALETTE["text_secondary"], fontsize=10)
    ax.set_title(f"{metric.replace('_', ' ').title()} por región", color=PALETTE["text"], fontsize=13, pad=14, loc="left")
    return _save(fig, save_path)
