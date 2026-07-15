"""Tests del filtro de coherencia espacial (`src/models/postprocess.py`).

Comprueban la regla real del filtro sobre mapas construidos a mano: una detección
positiva sin ningún vecino positivo se reclasifica a 0; un bloque compacto
sobrevive intacto.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.models.postprocess import spatial_coherence_filter


def test_isolated_pixel_is_reclassified_to_zero() -> None:
    """Un píxel positivo rodeado de ceros es un falso positivo → se elimina.

    Es el caso que justifica el filtro (Anexo 7.4): a 30 m de resolución un
    incendio real nunca ocupa un único píxel.
    """
    mapa = np.zeros((7, 7))
    mapa[3, 3] = 1.0

    resultado = spatial_coherence_filter(mapa)

    assert resultado[3, 3] == 0, "el píxel aislado debía reclasificarse a 0"
    assert resultado.sum() == 0, "no debía quedar ninguna detección en el mapa"


def test_multiple_isolated_pixels_all_removed() -> None:
    """Varios positivos aislados, todos separados entre sí → todos se eliminan.

    Están a distancia > 1 en ambos ejes, así que ninguno es vecino de otro dentro
    de la ventana 3x3.
    """
    mapa = np.zeros((9, 9))
    for fila, columna in [(1, 1), (1, 5), (5, 1), (5, 5), (7, 7)]:
        mapa[fila, columna] = 1.0

    resultado = spatial_coherence_filter(mapa)

    assert resultado.sum() == 0, (
        f"los 5 positivos aislados debían desaparecer, quedaron {int(resultado.sum())}"
    )


def test_compact_block_survives_intact() -> None:
    """Un bloque compacto de positivos sobrevive completo, sin erosionarse.

    Cada píxel del bloque —incluidas sus esquinas— tiene al menos un vecino
    positivo, así que la regla no debe tocar ninguno.
    """
    mapa = np.zeros((10, 10))
    mapa[3:7, 3:7] = 1.0  # bloque 4x4 = 16 píxeles

    resultado = spatial_coherence_filter(mapa)

    assert resultado.sum() == 16, (
        f"el bloque 4x4 debía sobrevivir con sus 16 píxeles, quedaron {int(resultado.sum())}"
    )
    np.testing.assert_array_equal(
        resultado[3:7, 3:7],
        np.ones((4, 4), dtype=np.uint8),
        err_msg="el interior del bloque compacto no debe alterarse",
    )
    assert resultado[:3, :].sum() == 0, "el filtro no debe crear detecciones nuevas"


def test_smallest_surviving_group_is_a_pair() -> None:
    """Dos positivos adyacentes se sostienen mutuamente: es el grupo mínimo que sobrevive.

    Distingue la regla implementada ("sin ningún vecino positivo") de una regla de
    mayoría, que borraría también los pares.
    """
    mapa = np.zeros((6, 6))
    mapa[2, 2] = 1.0
    mapa[2, 3] = 1.0

    resultado = spatial_coherence_filter(mapa)

    assert resultado[2, 2] == 1, "el par debe sobrevivir: cada uno es vecino del otro"
    assert resultado[2, 3] == 1, "el par debe sobrevivir: cada uno es vecino del otro"
    assert resultado.sum() == 2, "no debía sobrevivir nada más que el par"


def test_diagonal_neighbour_counts_as_support() -> None:
    """La ventana 3x3 incluye las diagonales: un vecino en diagonal sostiene al píxel."""
    mapa = np.zeros((6, 6))
    mapa[2, 2] = 1.0
    mapa[3, 3] = 1.0  # diagonal inmediata

    resultado = spatial_coherence_filter(mapa)

    assert resultado.sum() == 2, "los vecinos diagonales cuentan dentro de la ventana 3x3"


def test_isolated_pixel_at_map_corner_is_removed() -> None:
    """Un positivo aislado en la esquina se elimina igual que uno del interior.

    Es lo que garantiza `mode='constant', cval=0`: fuera del mapa no hay incendio,
    así que la esquina se evalúa con la misma regla, sin tratamiento especial.
    """
    mapa = np.zeros((5, 5))
    mapa[0, 0] = 1.0

    resultado = spatial_coherence_filter(mapa)

    assert resultado[0, 0] == 0, (
        "el positivo de la esquina no tiene vecinos reales: debía eliminarse. "
        "Si sobrevive, el relleno del borde no es 0"
    )


def test_isolated_pixels_on_every_border_are_removed() -> None:
    """Las cuatro esquinas y los cuatro bordes se tratan igual que el interior."""
    mapa = np.zeros((7, 7))
    for fila, columna in [(0, 0), (0, 6), (6, 0), (6, 6), (0, 3), (3, 0), (3, 6), (6, 3)]:
        mapa[fila, columna] = 1.0

    resultado = spatial_coherence_filter(mapa)

    assert resultado.sum() == 0, (
        f"los 8 positivos aislados del borde debían eliminarse, quedaron "
        f"{int(resultado.sum())}"
    )


def test_block_touching_map_border_survives() -> None:
    """Un bloque compacto pegado al borde no se erosiona por el relleno de ceros."""
    mapa = np.zeros((6, 6))
    mapa[0:2, 0:2] = 1.0  # bloque 2x2 en la esquina superior izquierda

    resultado = spatial_coherence_filter(mapa)

    assert resultado.sum() == 4, (
        "el bloque 2x2 de la esquina debía sobrevivir entero: cada píxel tiene "
        "3 vecinos positivos"
    )


def test_filter_is_idempotent() -> None:
    """Aplicar el filtro dos veces da lo mismo que aplicarlo una: `f(f(x)) == f(x)`.

    Si un píxel sobrevive es porque tiene un vecino positivo que también sobrevive
    (se sostienen mutuamente), así que la segunda pasada no encuentra nada nuevo
    que borrar. Un filtro de mayoría no cumpliría esto: erosionaría los bloques en
    cada pasada.
    """
    rng = np.random.default_rng(42)
    mapa = rng.random((30, 30))

    una_vez = spatial_coherence_filter(mapa)
    dos_veces = spatial_coherence_filter(una_vez.astype(float))

    np.testing.assert_array_equal(
        dos_veces, una_vez, err_msg="el filtro no es idempotente: la segunda pasada cambió el mapa"
    )
    # Un mapa aleatorio con umbral 0.5 tiene detecciones de sobra: si el filtro
    # las borrase todas, la comparación de arriba pasaría por vacuidad.
    assert una_vez.sum() > 0, "el mapa de prueba debe conservar detecciones tras filtrar"


def test_idempotence_on_mixed_map() -> None:
    """Idempotencia sobre un mapa con un bloque compacto y ruido aislado a la vez."""
    mapa = np.zeros((12, 12))
    mapa[2:6, 2:6] = 1.0  # bloque que debe sobrevivir
    mapa[9, 9] = 1.0  # ruido que debe desaparecer
    mapa[0, 11] = 1.0  # ruido en el borde

    una_vez = spatial_coherence_filter(mapa)
    dos_veces = spatial_coherence_filter(una_vez.astype(float))

    assert una_vez.sum() == 16, "sólo debía sobrevivir el bloque 4x4"
    np.testing.assert_array_equal(dos_veces, una_vez, err_msg="el filtro debe ser idempotente")


def test_threshold_binarizes_before_filtering() -> None:
    """El mapa se binariza con `threshold` antes de aplicar la regla de vecindad.

    Un bloque de probabilidades 0.6 sobrevive con umbral 0.5 y desaparece con
    umbral 0.7: el filtro opera sobre la binarización, no sobre la probabilidad.
    """
    mapa = np.zeros((8, 8))
    mapa[3:5, 3:5] = 0.6

    con_05 = spatial_coherence_filter(mapa, threshold=0.5)
    con_07 = spatial_coherence_filter(mapa, threshold=0.7)

    assert con_05.sum() == 4, "con umbral 0.5 el bloque de 0.6 es positivo y sobrevive"
    assert con_07.sum() == 0, "con umbral 0.7 el bloque de 0.6 ni siquiera es positivo"


def test_output_is_binary_uint8() -> None:
    """La salida es un mapa binario `uint8`, no probabilidades."""
    mapa = np.zeros((6, 6))
    mapa[2:4, 2:4] = 0.83

    resultado = spatial_coherence_filter(mapa)

    assert resultado.dtype == np.uint8, f"se esperaba uint8, se obtuvo {resultado.dtype}"
    assert set(np.unique(resultado)).issubset({0, 1}), "la salida sólo puede contener 0 y 1"
    assert resultado.shape == mapa.shape, "el filtro no debe cambiar la forma del mapa"


def test_filter_never_creates_new_detections() -> None:
    """El filtro sólo puede quitar detecciones, nunca añadirlas.

    Todo píxel positivo de la salida tenía que ser positivo en la entrada
    binarizada. Se usa un mapa disperso (umbral 0.9 → ~10% de positivos) para
    garantizar que haya detecciones aisladas que eliminar.
    """
    rng = np.random.default_rng(11)
    mapa = rng.random((25, 25))
    binario = (mapa >= 0.9).astype(np.uint8)

    resultado = spatial_coherence_filter(mapa, threshold=0.9)

    assert np.all(resultado <= binario), (
        "hay píxeles positivos en la salida que no lo eran en la entrada binarizada"
    )
    assert resultado.sum() < binario.sum(), (
        "en un mapa aleatorio debe eliminarse al menos alguna detección aislada"
    )


@pytest.mark.parametrize("window_size", [2, 4, 1, 0])
def test_invalid_window_size_raises(window_size: int) -> None:
    """`window_size` par o menor que 3 no define un píxel central → ValueError."""
    with pytest.raises(ValueError, match="window_size"):
        spatial_coherence_filter(np.zeros((5, 5)), window_size=window_size)


@pytest.mark.parametrize("threshold", [0.0, 1.0, -0.2, 1.5])
def test_invalid_threshold_raises(threshold: float) -> None:
    """`threshold` fuera de (0,1) → ValueError."""
    with pytest.raises(ValueError, match="threshold"):
        spatial_coherence_filter(np.zeros((5, 5)), threshold=threshold)


def test_non_2d_map_raises() -> None:
    """El filtro es espacial: exige un mapa 2-D."""
    with pytest.raises(ValueError, match="2-D"):
        spatial_coherence_filter(np.zeros((4, 4, 6)))

    with pytest.raises(ValueError, match="2-D"):
        spatial_coherence_filter(np.zeros(10))
