"""Tests del ensemble ponderado.

Cubren las dos implementaciones que existen en el sistema:

- `src/models/ensemble.py` — `ensemble_predict` / `optimize_weights`, que operan
  sobre cualquier objeto con `.predict(X)`.
- `api/services/model_loader.py` — la clase `EnsemblePredictor`, que combina
  predictores del API.

Los modelos de prueba son dobles con salidas fijas y conocidas: así la
combinación ponderada se puede verificar a mano y el test comprueba la
aritmética del ensemble, no la calidad de ningún modelo.
"""

from __future__ import annotations

import numpy as np
import pytest

from api.services.model_loader import BasePredictor, EnsemblePredictor
from src.config import settings
from src.models.ensemble import ensemble_predict, optimize_weights


class ConstantModel:
    """Doble de modelo: devuelve siempre la misma probabilidad para cada muestra.

    Tiene `.predict(X)`, que es lo único que `ensemble_predict` exige.
    """

    def __init__(self, value: float) -> None:
        self.value = value

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), self.value, dtype=float)


class KerasShapedModel:
    """Doble que devuelve `(n, 1)`, como hace `keras.Model.predict`."""

    def __init__(self, value: float) -> None:
        self.value = value

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full((len(X), 1), self.value, dtype=float)


class OracleModel:
    """Doble que clasifica perfectamente: devuelve la etiqueta real como probabilidad."""

    def __init__(self, y: np.ndarray) -> None:
        self.y = np.asarray(y, dtype=float)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.y.copy()


class ConstantPredictor(BasePredictor):
    """Doble de `BasePredictor` para probar `EnsemblePredictor` del API."""

    def __init__(self, value: float, is_simulated: bool = False) -> None:
        self.value = value
        self.is_simulated = is_simulated

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        arr = self._validate_input(x)
        return np.full(arr.shape[0], self.value, dtype=float)


def _batch(n: int = 2) -> np.ndarray:
    """Lote válido `(n, 256, 256, 6)` para los predictores del API."""
    return np.zeros((n, *settings.INPUT_SIZE, settings.N_BANDS), dtype=np.float32)


# --------------------------------------------------------------------------- #
# src/models/ensemble.py — ensemble_predict
# --------------------------------------------------------------------------- #


def test_weighted_combination_matches_manual_calculation() -> None:
    """Tres modelos con salidas conocidas: la media ponderada calculada a mano.

    0.35·0.90 + 0.33·0.60 + 0.32·0.30 = 0.315 + 0.198 + 0.096 = 0.609
    """
    modelos = [ConstantModel(0.90), ConstantModel(0.60), ConstantModel(0.30)]
    X = np.zeros((4, 3))

    resultado = ensemble_predict(modelos, X, weights=(0.35, 0.33, 0.32))

    assert resultado.shape == (4,), "debe salir una probabilidad por muestra"
    esperado = 0.35 * 0.90 + 0.33 * 0.60 + 0.32 * 0.30
    assert esperado == pytest.approx(0.609)
    np.testing.assert_allclose(
        resultado,
        np.full(4, 0.609),
        err_msg="la combinación ponderada no coincide con el cálculo manual",
    )


def test_weighted_combination_with_per_sample_outputs() -> None:
    """La ponderación se aplica muestra a muestra, no al promedio del lote."""

    class VaryingModel:
        def __init__(self, values: list[float]) -> None:
            self.values = np.asarray(values, dtype=float)

        def predict(self, X: np.ndarray) -> np.ndarray:
            return self.values.copy()

    modelos = [
        VaryingModel([1.0, 0.0, 0.5]),
        VaryingModel([0.0, 1.0, 0.5]),
    ]
    X = np.zeros((3, 2))

    resultado = ensemble_predict(modelos, X, weights=(0.75, 0.25))

    esperado = np.array(
        [
            0.75 * 1.0 + 0.25 * 0.0,  # 0.75
            0.75 * 0.0 + 0.25 * 1.0,  # 0.25
            0.75 * 0.5 + 0.25 * 0.5,  # 0.50
        ]
    )
    np.testing.assert_allclose(resultado, esperado, err_msg="la ponderación por muestra falla")


def test_equal_weights_reduce_to_plain_average() -> None:
    """Con pesos iguales el ensemble es la media aritmética simple."""
    modelos = [ConstantModel(0.2), ConstantModel(0.5), ConstantModel(0.8)]
    X = np.zeros((2, 3))

    resultado = ensemble_predict(modelos, X, weights=(1 / 3, 1 / 3, 1 / 3))

    np.testing.assert_allclose(resultado, np.full(2, 0.5), atol=1e-12)


def test_ensemble_output_stays_in_unit_interval() -> None:
    """Con pesos que suman 1 y probabilidades en [0,1], la salida sigue en [0,1].

    Es lo que permite umbralizar el resultado con `CLASSIFICATION_THRESHOLD`.
    """
    modelos = [ConstantModel(0.0), ConstantModel(1.0), ConstantModel(0.73)]
    X = np.zeros((5, 3))

    resultado = ensemble_predict(modelos, X, weights=(0.35, 0.33, 0.32))

    assert np.all(resultado >= 0.0) and np.all(resultado <= 1.0), (
        f"la probabilidad combinada se salió de [0,1]: {resultado}"
    )


def test_accepts_keras_shaped_output() -> None:
    """Una salida `(n, 1)` —la de Keras— se aplana y se combina igual."""
    modelos = [KerasShapedModel(0.8), KerasShapedModel(0.4)]
    X = np.zeros((3, 3))

    resultado = ensemble_predict(modelos, X, weights=(0.5, 0.5))

    assert resultado.shape == (3,), "la salida (n,1) debe aplanarse a (n,)"
    np.testing.assert_allclose(resultado, np.full(3, 0.6))


@pytest.mark.parametrize("weights", [(0.5, 0.3, 0.1), (0.5, 0.5, 0.5), (0.0, 0.0, 0.0)])
def test_weights_not_summing_to_one_raise(weights: tuple[float, ...]) -> None:
    """Pesos que no suman 1.0 → ValueError: la salida no sería una probabilidad."""
    modelos = [ConstantModel(0.5) for _ in range(3)]

    with pytest.raises(ValueError, match="sumar 1.0"):
        ensemble_predict(modelos, np.zeros((2, 3)), weights=weights)


def test_negative_weight_raises() -> None:
    """Un peso negativo no tiene sentido en una votación → ValueError."""
    modelos = [ConstantModel(0.5) for _ in range(3)]

    with pytest.raises(ValueError, match="no pueden ser negativos"):
        ensemble_predict(modelos, np.zeros((2, 3)), weights=(1.2, -0.1, -0.1))


def test_weight_count_must_match_model_count() -> None:
    """Distinto número de pesos que de modelos → ValueError."""
    modelos = [ConstantModel(0.5) for _ in range(3)]

    with pytest.raises(ValueError, match="debe coincidir"):
        ensemble_predict(modelos, np.zeros((2, 3)), weights=(0.5, 0.5))

    with pytest.raises(ValueError, match="debe coincidir"):
        ensemble_predict(modelos, np.zeros((2, 3)), weights=(0.25, 0.25, 0.25, 0.25))


def test_object_without_predict_raises_type_error() -> None:
    """Un objeto sin `.predict` no sirve como modelo → TypeError, no AttributeError."""
    modelos = [ConstantModel(0.5), "no soy un modelo", ConstantModel(0.5)]

    with pytest.raises(TypeError, match="predict"):
        ensemble_predict(modelos, np.zeros((2, 3)), weights=(0.35, 0.33, 0.32))


def test_models_returning_different_lengths_raise() -> None:
    """Si los modelos no coinciden en número de predicciones, la combinación no existe."""

    class ShortModel:
        def predict(self, X: np.ndarray) -> np.ndarray:
            return np.full(len(X) - 1, 0.5)

    modelos = [ConstantModel(0.5), ShortModel()]

    with pytest.raises(ValueError, match="distinto número de predicciones"):
        ensemble_predict(modelos, np.zeros((4, 3)), weights=(0.5, 0.5))


def test_weights_sum_tolerance_accepts_floating_point_noise() -> None:
    """La suma se compara con tolerancia: 0.1·10 no da exactamente 1.0 en binario."""
    modelos = [ConstantModel(0.5) for _ in range(3)]

    # 0.35 + 0.33 + 0.32 no suma exactamente 1.0 en coma flotante.
    resultado = ensemble_predict(modelos, np.zeros((2, 3)), weights=(0.35, 0.33, 0.32))

    np.testing.assert_allclose(resultado, np.full(2, 0.5), atol=1e-9)


# --------------------------------------------------------------------------- #
# src/models/ensemble.py — optimize_weights
# --------------------------------------------------------------------------- #


def test_optimize_weights_finds_the_known_optimum() -> None:
    """Escenario con óptimo deducible a mano.

    Dos modelos: uno perfecto (devuelve la etiqueta real) y otro constante en 0.30.
    La probabilidad combinada de una muestra positiva es

        0.30 + 0.70·w_perfecto        (w_constante = 1 − w_perfecto)

    y supera el umbral 0.52 cuando w_perfecto >= 0.22/0.70 = 0.3143. Las muestras
    negativas nunca pasan del 0.30 del modelo constante, así que no generan falsos
    positivos con ningún peso. Por tanto el F1 vale 0.0 por debajo de ese punto y
    1.0 a partir de él.

    La búsqueda recorre el símplex con paso 0.01 y se queda con la primera
    combinación que alcanza el máximo, así que el resultado esperado es el primer
    punto del grid por encima de 0.3143: w = (0.32, 0.68).
    """
    y_val = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    X_val = np.zeros((8, 3))
    modelos = [OracleModel(y_val), ConstantModel(0.30)]

    pesos = optimize_weights(modelos, X_val, y_val)

    assert pesos == (0.32, 0.68), (
        f"el óptimo del grid debía ser (0.32, 0.68), se obtuvo {pesos}"
    )
    assert sum(pesos) == pytest.approx(1.0), "los pesos óptimos deben sumar 1.0"

    # Y esos pesos, aplicados, efectivamente clasifican sin error.
    combinada = ensemble_predict(modelos, X_val, weights=pesos)
    predicho = (combinada >= settings.CLASSIFICATION_THRESHOLD).astype(int)
    np.testing.assert_array_equal(
        predicho, y_val, err_msg="los pesos óptimos deberían clasificar perfectamente"
    )


def test_optimize_weights_discards_a_useless_model() -> None:
    """Un modelo que sólo aporta ruido recibe un peso pequeño frente al que acierta.

    El modelo 0 es perfecto; el modelo 1 devuelve siempre 0.0 y no aporta nada.
    Con el modelo 1 pesando mucho, ninguna muestra positiva alcanza el umbral, así
    que el óptimo tiene que cargar el peso sobre el modelo perfecto.
    """
    y_val = np.array([0, 0, 1, 1, 1, 0])
    X_val = np.zeros((6, 3))
    modelos = [OracleModel(y_val), ConstantModel(0.0)]

    w_util, w_inutil = optimize_weights(modelos, X_val, y_val)

    assert w_util > w_inutil, (
        f"el modelo perfecto debía llevarse el peso mayor: {w_util} vs {w_inutil}"
    )
    assert w_util >= settings.CLASSIFICATION_THRESHOLD, (
        "sin al menos 0.52 de peso, el modelo perfecto no llega al umbral por sí solo"
    )


def test_optimize_weights_rejects_empty_ensemble() -> None:
    """Un ensemble sin modelos no se puede optimizar → ValueError."""
    with pytest.raises(ValueError, match="al menos un modelo"):
        optimize_weights([], np.zeros((3, 3)), np.array([0, 1, 0]))


def test_optimize_weights_rejects_label_length_mismatch() -> None:
    """`y_val` con distinto largo que las predicciones → ValueError."""
    modelos = [ConstantModel(0.5), ConstantModel(0.5)]

    with pytest.raises(ValueError, match="mismo largo"):
        optimize_weights(modelos, np.zeros((5, 3)), np.array([0, 1, 0]))


def test_optimize_weights_is_deterministic() -> None:
    """Dos llamadas con los mismos datos devuelven los mismos pesos.

    La búsqueda es exhaustiva y el desempate es "gana el primero encontrado": no
    hay aleatoriedad que pueda cambiar el resultado entre ejecuciones.
    """
    y_val = np.array([0, 1, 0, 1, 1, 0, 1, 0])
    X_val = np.zeros((8, 3))
    modelos = [OracleModel(y_val), ConstantModel(0.30)]

    assert optimize_weights(modelos, X_val, y_val) == optimize_weights(modelos, X_val, y_val)


# --------------------------------------------------------------------------- #
# api/services/model_loader.py — EnsemblePredictor
# --------------------------------------------------------------------------- #


def test_api_ensemble_predictor_weighted_average() -> None:
    """`EnsemblePredictor` combina con los mismos pesos del informe: 0.35/0.33/0.32.

    0.35·0.90 + 0.33·0.60 + 0.32·0.30 = 0.609, igual que `ensemble_predict`.
    """
    predictores = [ConstantPredictor(0.90), ConstantPredictor(0.60), ConstantPredictor(0.30)]
    ensemble = EnsemblePredictor(predictores, weights=[0.35, 0.33, 0.32])

    resultado = ensemble.predict_proba(_batch(2))

    assert resultado.shape == (2,), "una probabilidad por imagen del lote"
    np.testing.assert_allclose(
        resultado,
        np.full(2, 0.609),
        err_msg="EnsemblePredictor no reproduce la media ponderada calculada a mano",
    )


def test_api_ensemble_defaults_to_configured_weights() -> None:
    """Sin pesos explícitos usa `settings.ENSEMBLE_WEIGHTS`, la fuente de verdad."""
    predictores = [ConstantPredictor(0.90), ConstantPredictor(0.60), ConstantPredictor(0.30)]
    ensemble = EnsemblePredictor(predictores)

    assert ensemble.weights == settings.ENSEMBLE_WEIGHTS, (
        "los pesos por defecto deben salir de la configuración, no estar fijos en el código"
    )
    esperado = sum(w * v for w, v in zip(settings.ENSEMBLE_WEIGHTS, [0.90, 0.60, 0.30]))
    np.testing.assert_allclose(ensemble.predict_proba(_batch(1)), np.full(1, esperado))


def test_api_ensemble_weights_must_sum_to_one() -> None:
    """Pesos que no suman 1.0 → ValueError."""
    predictores = [ConstantPredictor(0.5) for _ in range(3)]

    with pytest.raises(ValueError, match="sumar 1.0"):
        EnsemblePredictor(predictores, weights=[0.5, 0.3, 0.1])


def test_api_ensemble_weight_count_must_match() -> None:
    """Número de pesos distinto al de predictores → ValueError."""
    predictores = [ConstantPredictor(0.5) for _ in range(3)]

    with pytest.raises(ValueError, match="debe coincidir"):
        EnsemblePredictor(predictores, weights=[0.5, 0.5])


def test_api_ensemble_rejects_empty_predictor_list() -> None:
    """Un ensemble sin predictores → ValueError."""
    with pytest.raises(ValueError, match="al menos un predictor"):
        EnsemblePredictor([], weights=[])


def test_api_ensemble_is_simulated_propagates() -> None:
    """El ensemble es simulado si cualquiera de sus miembros lo es.

    Es honestidad técnica: un ensemble con un miembro simulado no puede
    presentarse como inferencia real.
    """
    reales = [ConstantPredictor(0.5, is_simulated=False) for _ in range(3)]
    assert EnsemblePredictor(reales, weights=[0.35, 0.33, 0.32]).is_simulated is False

    mezclado = [
        ConstantPredictor(0.5, is_simulated=False),
        ConstantPredictor(0.5, is_simulated=True),
        ConstantPredictor(0.5, is_simulated=False),
    ]
    assert EnsemblePredictor(mezclado, weights=[0.35, 0.33, 0.32]).is_simulated is True, (
        "un solo miembro simulado debe marcar todo el ensemble como simulado"
    )


def test_api_ensemble_validates_input_bands() -> None:
    """El ensemble hereda la validación de forma: 3 bandas no son 6 → ValueError."""
    predictores = [ConstantPredictor(0.5) for _ in range(3)]
    ensemble = EnsemblePredictor(predictores, weights=[0.35, 0.33, 0.32])

    rgb = np.zeros((1, 256, 256, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="bandas"):
        ensemble.predict_proba(rgb)


def test_api_ensemble_predict_label_applies_threshold() -> None:
    """`predict_label` binariza con el umbral configurado (0.52).

    Combinación = 0.609 → por encima de 0.52 → etiqueta 1.
    """
    predictores = [ConstantPredictor(0.90), ConstantPredictor(0.60), ConstantPredictor(0.30)]
    ensemble = EnsemblePredictor(predictores, weights=[0.35, 0.33, 0.32])

    etiquetas = ensemble.predict_label(_batch(2))
    np.testing.assert_array_equal(etiquetas, np.ones(2, dtype=int))

    # Con un umbral por encima de 0.609, la misma entrada cae del otro lado.
    np.testing.assert_array_equal(
        ensemble.predict_label(_batch(2), threshold=0.70), np.zeros(2, dtype=int)
    )
