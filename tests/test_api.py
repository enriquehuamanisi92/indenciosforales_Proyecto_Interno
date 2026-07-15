"""Tests de integración del API (`api/main.py` y `api/routers/`).

Se ejercita el API con `TestClient` dentro de un `with`, para que el `lifespan`
—que precarga el predictor— corra igual que en producción.

Lo que se verifica es el contrato del servicio: estructura de las respuestas,
filtros, agregados, códigos de error y coherencia entre lo que sirve el API y lo
que dicen los JSON de `reports/metrics/`. La probabilidad concreta que devuelve el
predictor simulado no se comprueba: lo que importa es que sea válida y estable.
"""

from __future__ import annotations

import hashlib
import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.main import app
from api.services.model_loader import MockCNN
from src.config import settings


@pytest.fixture(scope="module")
def client():
    """Cliente del API con el ciclo de vida (`lifespan`) activo."""
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def metrics_json() -> dict:
    """Contenido de `reports/metrics/test_metrics.json`, la fuente del endpoint."""
    path = settings.METRICS_DIR / "test_metrics.json"
    assert path.exists(), f"Falta el archivo de métricas: {path}"
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


@pytest.fixture(scope="module")
def alerts_json() -> dict:
    """Contenido de `reports/metrics/alerts_sample.json`, la fuente de los focos."""
    path = settings.METRICS_DIR / "alerts_sample.json"
    assert path.exists(), f"Falta la muestra de focos: {path}"
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def _png_bytes(seed: int = 0, size: tuple[int, int] = (256, 256)) -> bytes:
    """Genera un PNG RGB sintético en memoria.

    Es una imagen de ruido: no representa ninguna escena real, sólo sirve para
    ejercitar el camino completo de subida → decodificación → preprocesado →
    predicción.
    """
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buffer, format="PNG")
    return buffer.getvalue()


# --------------------------------------------------------------------------- #
# /api/health
# --------------------------------------------------------------------------- #


def test_health_reports_simulation_mode(client: TestClient) -> None:
    """`/api/health` declara el modo simulación: es el contrato de honestidad del API.

    Con `USE_MOCK_MODEL=true` (el defecto del repositorio), `is_simulated` debe ser
    True. El frontend lo consulta para mostrar el distintivo de modo simulación.
    """
    assert settings.USE_MOCK_MODEL is True, (
        "este test asume la configuración por defecto del repositorio (modo simulación)"
    )

    response = client.get("/api/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok", f"el servicio debería estar sano: {body}"
    assert body["model_loaded"] is True, "el lifespan debe haber precargado el predictor"
    assert body["is_simulated"] is True, (
        "en modo mock el API debe declarar is_simulated=true, no ocultarlo"
    )
    assert body["threshold"] == settings.CLASSIFICATION_THRESHOLD
    assert body["version"] == settings.MODEL_VERSION


def test_root_points_to_documentation(client: TestClient) -> None:
    """La raíz orienta hacia `/docs` y `/api/health`."""
    response = client.get("/")

    assert response.status_code == 200
    body = response.json()
    assert body["documentacion"] == "/docs"
    assert body["salud"] == "/api/health"


# --------------------------------------------------------------------------- #
# /api/metrics
# --------------------------------------------------------------------------- #


def test_metrics_match_the_published_json(client: TestClient, metrics_json: dict) -> None:
    """`/api/metrics` sirve exactamente lo que dice `test_metrics.json`.

    Los valores se leen del archivo y se comparan: si el JSON y el API se
    desincronizan, el test lo detecta sin tener que fijar cifras aquí.
    """
    response = client.get("/api/metrics")

    assert response.status_code == 200
    body = response.json()

    base_api = body["modelo_base"]
    base_json = metrics_json["modelo_base"]
    for campo, valor in base_json.items():
        assert base_api[campo] == pytest.approx(valor), (
            f"modelo_base.{campo}: el API devuelve {base_api[campo]} y el JSON dice {valor}"
        )

    assert body["ensemble"] == metrics_json["ensemble"], (
        "el bloque 'ensemble' debe servirse tal cual está en el JSON"
    )
    assert body["ensemble_postprocesado"] == metrics_json["ensemble_postprocesado"]
    assert body["validacion_temporal_2023"] == metrics_json["validacion_temporal_2023"]
    assert body["fuente"] == metrics_json["fuente"]
    assert body["conjunto"] == metrics_json["conjunto"]


def test_metrics_response_structure(client: TestClient) -> None:
    """La respuesta trae los bloques que el esquema promete."""
    body = client.get("/api/metrics").json()

    for bloque in (
        "modelo_base",
        "ensemble",
        "ensemble_postprocesado",
        "validacion_temporal_2023",
        "fuente",
        "conjunto",
    ):
        assert bloque in body, f"falta el bloque '{bloque}' en la respuesta de /api/metrics"

    for campo in ("accuracy", "precision", "recall", "f1_score", "specificity"):
        assert campo in body["modelo_base"], f"falta '{campo}' en modelo_base"
        assert 0.0 <= body["modelo_base"][campo] <= 1.0, (
            f"modelo_base.{campo} debe ser una proporción en [0,1]"
        )

    assert body["modelo_base"]["umbral_optimo"] == settings.CLASSIFICATION_THRESHOLD, (
        "el umbral publicado debe coincidir con el que aplica el sistema"
    )
    assert body["modelo_base"]["n_muestras"] == 2570, "el conjunto de prueba es de 2,570 imágenes"


def test_confusion_endpoint_matrix_is_consistent(client: TestClient) -> None:
    """`/api/metrics/confusion` sirve la matriz publicada y sus dos juegos de métricas."""
    response = client.get("/api/metrics/confusion")

    assert response.status_code == 200
    body = response.json()

    assert body["matrix"] == [[1598, 72], [78, 822]], "la matriz debe ser la del Informe N° 3"
    assert body["n_muestras"] == 2570
    assert sum(sum(fila) for fila in body["matrix"]) == body["n_muestras"], (
        "los cuatro conteos de la matriz deben sumar el total de muestras"
    )
    assert body["desglose"]["true_positives"] + body["desglose"]["false_negatives"] == (
        body["n_positivos"]
    ), "TP + FN debe dar el total de positivos reales"
    assert body["desglose"]["true_negatives"] + body["desglose"]["false_positives"] == (
        body["n_negativos"]
    ), "TN + FP debe dar el total de negativos reales"

    # El endpoint distingue lo publicado de lo derivado: ver tests/test_metrics.py.
    assert "metricas_reportadas" in body
    assert "metricas_derivadas" in body
    assert body["nota_consistencia"], "la discrepancia de redondeo debe quedar documentada"


@pytest.mark.parametrize(
    "ruta",
    [
        "/api/metrics",
        "/api/metrics/confusion",
        "/api/metrics/regions",
        "/api/metrics/altitude",
        "/api/metrics/season",
        "/api/metrics/intensity",
        "/api/metrics/thresholds",
        "/api/metrics/bootstrap",
        "/api/metrics/comparison",
        "/api/metrics/errors",
        "/api/metrics/benchmark",
    ],
)
def test_all_metrics_endpoints_respond(client: TestClient, ruta: str) -> None:
    """Todos los endpoints de métricas responden 200 con un cuerpo no vacío.

    Cada uno lee un JSON distinto de `reports/metrics/`: si falta alguno, el
    endpoint devolvería 503 y este test lo cazaría.
    """
    response = client.get(ruta)

    assert response.status_code == 200, f"{ruta} devolvió {response.status_code}"
    body = response.json()
    assert body, f"{ruta} devolvió un cuerpo vacío"
    assert isinstance(body, dict), f"{ruta} debería devolver un objeto JSON"


# --------------------------------------------------------------------------- #
# /api/alerts
# --------------------------------------------------------------------------- #


def test_alerts_returns_the_full_sample(client: TestClient, alerts_json: dict) -> None:
    """Sin filtros, `/api/alerts` devuelve los ocho focos de la muestra."""
    response = client.get("/api/alerts")

    assert response.status_code == 200
    body = response.json()
    assert body["total"] == len(alerts_json["alerts"]) == 8
    assert len(body["alerts"]) == 8
    assert body["criticas"] == 3, "tres focos superan la probabilidad crítica de 0.90"
    assert body["last_pass"] == alerts_json["last_pass"]


def test_alerts_are_sorted_by_frp_descending(client: TestClient) -> None:
    """Los focos salen ordenados por FRP descendente: primero lo que más arde."""
    body = client.get("/api/alerts").json()

    frps = [alerta["frp"] for alerta in body["alerts"]]

    assert frps == sorted(frps, reverse=True), f"el orden por FRP descendente falla: {frps}"
    assert frps[0] == 247.0, "el foco de mayor FRP es Satipo (247 MW)"
    assert frps[-1] == 19.0, "el de menor FRP es San Ignacio (19 MW)"


def test_alerts_filter_by_region(client: TestClient) -> None:
    """`?region=Junín` devuelve sólo los dos focos de Junín: Satipo y Chanchamayo."""
    response = client.get("/api/alerts", params={"region": "Junín"})

    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 2, f"Junín tiene 2 focos en la muestra, devolvió {body['total']}"

    distritos = {alerta["distrito"] for alerta in body["alerts"]}
    assert distritos == {"Satipo", "Chanchamayo"}
    assert all(alerta["region"] == "Junín" for alerta in body["alerts"]), (
        "el filtro dejó pasar focos de otra región"
    )


def test_alerts_region_filter_is_case_insensitive(client: TestClient) -> None:
    """El filtro de región no distingue mayúsculas: 'junín' y 'Junín' son lo mismo."""
    en_minuscula = client.get("/api/alerts", params={"region": "junín"}).json()
    normal = client.get("/api/alerts", params={"region": "Junín"}).json()

    assert en_minuscula["total"] == normal["total"] == 2


def test_alerts_unknown_region_returns_empty(client: TestClient) -> None:
    """Una región sin focos devuelve una lista vacía, no un error."""
    body = client.get("/api/alerts", params={"region": "Loreto"}).json()

    assert body["total"] == 0
    assert body["alerts"] == []
    assert body["criticas"] == 0


def test_alerts_filter_by_min_frp(client: TestClient) -> None:
    """`?min_frp=100` deja los tres focos de 247, 189 y 132 MW."""
    body = client.get("/api/alerts", params={"min_frp": 100}).json()

    assert body["total"] == 3, f"con FRP >= 100 quedan 3 focos, devolvió {body['total']}"
    assert [a["frp"] for a in body["alerts"]] == [247.0, 189.0, 132.0]


def test_alerts_filter_by_min_prob(client: TestClient) -> None:
    """`?min_prob=0.90` deja sólo los focos críticos."""
    body = client.get("/api/alerts", params={"min_prob": 0.90}).json()

    assert body["total"] == 3
    assert body["criticas"] == 3, "todos los focos devueltos superan el umbral crítico"
    assert all(a["probabilidad"] >= 0.90 for a in body["alerts"])


def test_alerts_filters_combine_with_and(client: TestClient) -> None:
    """Los filtros se acumulan: región Y FRP mínimo."""
    body = client.get("/api/alerts", params={"region": "Junín", "min_frp": 100}).json()

    assert body["total"] == 1, "de los dos focos de Junín, sólo Satipo (247 MW) pasa el FRP >= 100"
    assert body["alerts"][0]["distrito"] == "Satipo"


def test_alerts_limit_truncates_after_sorting(client: TestClient) -> None:
    """`?limit=3` devuelve los 3 focos de mayor FRP, no tres cualesquiera."""
    body = client.get("/api/alerts", params={"limit": 3}).json()

    assert body["total"] == 3
    assert [a["frp"] for a in body["alerts"]] == [247.0, 189.0, 132.0]


def test_alerts_rejects_invalid_filters(client: TestClient) -> None:
    """Valores fuera de rango en los filtros → 422, no un filtrado silencioso."""
    assert client.get("/api/alerts", params={"min_frp": -5}).status_code == 422
    assert client.get("/api/alerts", params={"min_prob": 1.5}).status_code == 422
    assert client.get("/api/alerts", params={"limit": 0}).status_code == 422


def test_alert_detail_by_id(client: TestClient) -> None:
    """`/api/alerts/3` devuelve el foco de Huanta, Ayacucho."""
    response = client.get("/api/alerts/3")

    assert response.status_code == 200
    body = response.json()
    assert body["id"] == 3
    assert body["region"] == "Ayacucho"
    assert body["distrito"] == "Huanta"
    assert body["frp"] == 132.0
    assert body["plataforma"] == "Sentinel-2"
    assert body["altitud_msnm"] == 2680


def test_alert_detail_not_found(client: TestClient) -> None:
    """Un identificador inexistente → 404 con un mensaje claro."""
    response = client.get("/api/alerts/999")

    assert response.status_code == 404
    assert "999" in response.json()["detail"], "el mensaje de error debe decir qué id no existe"


def test_alerts_stats_aggregates_by_region(client: TestClient) -> None:
    """`/api/alerts/stats` agrega por región; los totales se verifican a mano.

    Junín reúne Satipo (247 MW, p=0.98) y Chanchamayo (58 MW, p=0.86):
    FRP total 305, promedio 152.5, máximo 247, 1 crítica, probabilidad media 0.92.
    """
    response = client.get("/api/alerts/stats")

    assert response.status_code == 200
    body = response.json()

    assert body["total"] == 8, "la muestra tiene 8 focos"
    assert body["criticas"] == 3
    assert len(body["regiones"]) == 4, "las cuatro regiones del estudio tienen focos"

    junin = next(r for r in body["regiones"] if r["region"] == "Junín")
    assert junin["total"] == 2
    assert junin["criticas"] == 1, "sólo Satipo (0.98) supera 0.90; Chanchamayo (0.86) no"
    assert junin["frp_total"] == pytest.approx(305.0), "247 + 58"
    assert junin["frp_promedio"] == pytest.approx(152.5), "305 / 2"
    assert junin["frp_maximo"] == pytest.approx(247.0)
    assert junin["probabilidad_promedio"] == pytest.approx(0.92), "(0.98 + 0.86) / 2"

    # Ordenadas por FRP total descendente: Junín 305, Cusco 230, Ayacucho 160, Cajamarca 95.
    assert [r["region"] for r in body["regiones"]] == ["Junín", "Cusco", "Ayacucho", "Cajamarca"]
    assert [r["frp_total"] for r in body["regiones"]] == pytest.approx([305.0, 230.0, 160.0, 95.0])


def test_alerts_stats_totals_match_the_listing(client: TestClient) -> None:
    """Los agregados por región cuadran con el listado completo: no se pierde ningún foco."""
    stats = client.get("/api/alerts/stats").json()
    listado = client.get("/api/alerts").json()

    assert sum(r["total"] for r in stats["regiones"]) == listado["total"]
    assert sum(r["criticas"] for r in stats["regiones"]) == listado["criticas"]
    assert sum(r["frp_total"] for r in stats["regiones"]) == pytest.approx(
        sum(a["frp"] for a in listado["alerts"])
    )


# --------------------------------------------------------------------------- #
# /api/predict
# --------------------------------------------------------------------------- #


def test_predict_with_synthetic_png(client: TestClient) -> None:
    """Un PNG sintético recorre el camino completo y devuelve una predicción válida.

    Al ser RGB de 3 bandas, el preprocesado replica las infrarrojas y tiene que
    advertirlo: el modelo se entrenó con 6 bandas y sin NIR/SWIR la predicción no
    es comparable. Que ese aviso llegue al cliente es parte del contrato.
    """
    response = client.post(
        "/api/predict",
        files={"file": ("escena.png", _png_bytes(seed=1), "image/png")},
    )

    assert response.status_code == 200, response.text
    body = response.json()

    assert 0.0 <= body["probability"] <= 1.0, (
        f"la probabilidad debe estar en [0,1], se obtuvo {body['probability']}"
    )
    assert body["label"] in {"incendio", "no_incendio"}
    assert body["threshold"] == settings.CLASSIFICATION_THRESHOLD
    assert body["is_simulated"] is True, "en modo mock cada predicción debe declararse simulada"
    assert body["filename"] == "escena.png"
    assert body["confidence"] in {"alta", "media", "baja"}
    assert body["inference_ms"] > 0, "el tiempo de inferencia debe medirse de verdad"

    assert body["warnings"], (
        "un RGB de 3 bandas debe disparar el aviso de bandas replicadas, no pasar en silencio"
    )
    assert any("banda" in aviso.lower() for aviso in body["warnings"]), (
        f"se esperaba un aviso sobre las bandas: {body['warnings']}"
    )


def test_predict_label_is_consistent_with_threshold(client: TestClient) -> None:
    """La etiqueta se deduce de la probabilidad y el umbral, no viene por libre."""
    body = client.post(
        "/api/predict", files={"file": ("escena.png", _png_bytes(seed=2), "image/png")}
    ).json()

    esperada = "incendio" if body["probability"] >= body["threshold"] else "no_incendio"
    assert body["label"] == esperada, (
        f"probabilidad {body['probability']} con umbral {body['threshold']} "
        f"debería etiquetarse '{esperada}' y no '{body['label']}'"
    )


def test_predict_is_deterministic_for_the_same_image(client: TestClient) -> None:
    """La misma imagen enviada dos veces devuelve la misma probabilidad.

    El predictor deriva su semilla del contenido de la imagen justo para esto: un
    sistema que cambia de respuesta al reenviar la misma escena sería incoherente,
    independientemente de que la inferencia sea simulada.
    """
    contenido = _png_bytes(seed=3)

    primera = client.post(
        "/api/predict", files={"file": ("misma.png", contenido, "image/png")}
    ).json()
    segunda = client.post(
        "/api/predict", files={"file": ("misma.png", contenido, "image/png")}
    ).json()

    assert primera["probability"] == segunda["probability"], (
        f"la misma imagen dio {primera['probability']} y luego {segunda['probability']}"
    )
    assert primera["label"] == segunda["label"]


def test_predictor_seed_is_stable_across_processes() -> None:
    """La semilla del predictor no depende de PYTHONHASHSEED.

    El test anterior sólo cubre el determinismo dentro de un mismo proceso, y por
    eso no basta: `hash()` de Python está aleatorizado por proceso, así que una
    implementación basada en `hash()` lo pasaría igual y aun así devolvería una
    probabilidad distinta cada vez que se reinicia el API — rompiendo justo lo que
    el docstring de MockCNN promete.

    Este test ancla la semilla a un valor conocido, calculado con SHA-256 sobre el
    contenido cuantizado. Si alguien sustituye SHA-256 por `hash()`, el valor deja
    de coincidir y el test falla en vez de pasar por casualidad.
    """
    imagen = np.full((256, 256, 6), 0.5, dtype=np.float32)

    esperado = int.from_bytes(
        hashlib.sha256(np.round(imagen.astype(np.float64), 6).tobytes()).digest()[:4],
        "big",
    )

    assert MockCNN._seed_from(imagen) == esperado, (
        "la semilla dejó de derivarse de SHA-256; con hash() de Python la misma "
        "imagen daría otra probabilidad tras reiniciar el servicio"
    )


def test_predict_distinguishes_different_images(client: TestClient) -> None:
    """Imágenes distintas no producen forzosamente la misma respuesta.

    Complementa al test de determinismo: si el predictor devolviera una constante,
    aquel pasaría igual y éste no.
    """
    imagenes = [_png_bytes(seed=s) for s in (10, 11, 12, 13, 14)]
    probabilidades = {
        client.post("/api/predict", files={"file": (f"e{i}.png", img, "image/png")})
        .json()["probability"]
        for i, img in enumerate(imagenes)
    }

    assert len(probabilidades) > 1, (
        f"cinco imágenes distintas dieron siempre la misma probabilidad: {probabilidades}"
    )


def test_predict_rejects_unsupported_extension(client: TestClient) -> None:
    """Un `.txt` no es una imagen satelital → 400 con el motivo."""
    response = client.post(
        "/api/predict",
        files={"file": ("notas.txt", b"esto no es una imagen", "text/plain")},
    )

    assert response.status_code == 400
    detalle = response.json()["detail"]
    assert ".txt" in detalle or "no admitido" in detalle, (
        f"el error debe explicar que el formato no se admite: {detalle}"
    )


def test_predict_rejects_empty_file(client: TestClient) -> None:
    """Un archivo vacío con extensión válida → 400."""
    response = client.post("/api/predict", files={"file": ("vacio.png", b"", "image/png")})

    assert response.status_code == 400
    assert "vac" in response.json()["detail"].lower()


def test_predict_rejects_corrupt_image(client: TestClient) -> None:
    """Un PNG que no es un PNG → 400, no un 500."""
    response = client.post(
        "/api/predict", files={"file": ("roto.png", b"no soy un png de verdad", "image/png")}
    )

    assert response.status_code == 400
    assert "no se pudo leer" in response.json()["detail"].lower()


def test_predict_requires_a_file(client: TestClient) -> None:
    """Sin archivo → 422: lo exige el esquema del endpoint."""
    assert client.post("/api/predict").status_code == 422


def test_predict_resizes_and_warns(client: TestClient) -> None:
    """Una imagen que no mide 256x256 se reescala y la respuesta lo advierte."""
    body = client.post(
        "/api/predict",
        files={"file": ("pequena.png", _png_bytes(seed=4, size=(64, 64)), "image/png")},
    ).json()

    assert any("reescal" in aviso.lower() for aviso in body["warnings"]), (
        f"se esperaba un aviso de reescalado: {body['warnings']}"
    )


# --------------------------------------------------------------------------- #
# /api/predict/batch
# --------------------------------------------------------------------------- #


def test_predict_batch_with_several_files(client: TestClient) -> None:
    """Un lote de tres imágenes devuelve tres resultados y ningún error."""
    archivos = [
        ("files", (f"escena_{i}.png", _png_bytes(seed=20 + i), "image/png")) for i in range(3)
    ]

    response = client.post("/api/predict/batch", files=archivos)

    assert response.status_code == 200, response.text
    body = response.json()

    assert body["total"] == 3, f"se enviaron 3 imágenes y se procesaron {body['total']}"
    assert len(body["results"]) == 3
    assert body["errores"] == [], f"ninguna imagen debería fallar: {body['errores']}"

    for resultado in body["results"]:
        assert 0.0 <= resultado["probability"] <= 1.0
        assert resultado["is_simulated"] is True

    assert [r["filename"] for r in body["results"]] == [
        "escena_0.png",
        "escena_1.png",
        "escena_2.png",
    ], "los resultados deben conservar el orden y el nombre de los archivos enviados"


def test_predict_batch_isolates_a_bad_file(client: TestClient) -> None:
    """Un archivo defectuoso no tumba el lote: se reporta aparte en `errores`."""
    archivos = [
        ("files", ("buena.png", _png_bytes(seed=30), "image/png")),
        ("files", ("mala.txt", b"no es una imagen", "text/plain")),
        ("files", ("otra_buena.png", _png_bytes(seed=31), "image/png")),
    ]

    response = client.post("/api/predict/batch", files=archivos)

    assert response.status_code == 200
    body = response.json()

    assert body["total"] == 2, "las dos imágenes válidas debían procesarse igualmente"
    assert len(body["errores"]) == 1, f"se esperaba un único error: {body['errores']}"
    assert body["errores"][0]["archivo"] == "mala.txt"
    assert body["errores"][0]["error"], "el error debe explicar el motivo"


def test_predict_batch_matches_single_predictions(client: TestClient) -> None:
    """El lote y la predicción suelta dan el mismo resultado para la misma imagen.

    Son dos caminos distintos del router y deben coincidir; si divergen, uno de los
    dos está preprocesando diferente.
    """
    contenido = _png_bytes(seed=40)

    suelta = client.post(
        "/api/predict", files={"file": ("x.png", contenido, "image/png")}
    ).json()
    lote = client.post(
        "/api/predict/batch", files=[("files", ("x.png", contenido, "image/png"))]
    ).json()

    assert lote["results"][0]["probability"] == suelta["probability"]
    assert lote["results"][0]["label"] == suelta["label"]


def test_predict_batch_rejects_oversized_batch(client: TestClient) -> None:
    """Más archivos que el máximo permitido → 400 antes de procesar nada."""
    from api.routers.predict import MAX_BATCH_SIZE

    minimo_png = _png_bytes(seed=50, size=(32, 32))
    archivos = [
        ("files", (f"e{i}.png", minimo_png, "image/png")) for i in range(MAX_BATCH_SIZE + 1)
    ]

    response = client.post("/api/predict/batch", files=archivos)

    assert response.status_code == 400
    assert str(MAX_BATCH_SIZE) in response.json()["detail"]
