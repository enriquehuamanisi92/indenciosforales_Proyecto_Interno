# API

Referencia de la API REST de SIDIF-Andes. Los ejemplos de este documento son **respuestas reales capturadas del servicio**, no ilustrativas.

- **Base URL (desarrollo):** `http://localhost:8000/api`
- **Documentación interactiva:** http://localhost:8000/docs
- **Esquema OpenAPI:** http://localhost:8000/openapi.json
- **Autenticación:** ninguna. No hay datos sensibles ni escrituras.
- **Formato:** JSON en todas las respuestas. `POST /predict` acepta `multipart/form-data`.

---

## El campo `is_simulated`

Aparece en `GET /api/health` y en cada respuesta de `POST /api/predict`.

- **`true`** — la probabilidad la generó `MockCNN`, **no proviene de inferencia real** sobre las bandas espectrales. Es el modo por defecto de este repositorio (`USE_MOCK_MODEL=true`).
- **`false`** — la probabilidad la produjo el modelo entrenado cargado desde `models/`.

Cualquier cliente del API debe leer este campo antes de confiar en una probabilidad. La interfaz web lo consulta al arrancar y muestra un distintivo "Modo simulación" cuando es `true`.

---

## Sistema

### `GET /api/health`

Estado del servicio y del modelo.

```bash
curl localhost:8000/api/health
```

```json
{
  "status": "ok",
  "model_loaded": true,
  "is_simulated": true,
  "model_version": "2.4.1",
  "threshold": 0.52,
  "version": "2.4.1"
}
```

| Campo | Tipo | Descripción |
|---|---|---|
| `status` | `"ok"` \| `"degraded"` | `degraded` si el predictor no se pudo instanciar |
| `model_loaded` | bool | El predictor está disponible |
| `is_simulated` | bool | **La inferencia es simulada** |
| `model_version` | string | Versión del modelo en servicio |
| `threshold` | float | Umbral de clasificación aplicado |
| `version` | string | Versión del API |

El servicio arranca aunque el modelo falle: en ese caso `status` es `degraded` y `model_loaded` es `false`. Es preferible un servicio que sabe decir qué le pasa a uno que no arranca.

---

## Predicción

### `POST /api/predict`

Clasifica una imagen como incendio / no incendio.

**Request** — `multipart/form-data`, campo `file`.

| Restricción | Valor |
|---|---|
| Extensiones | `.tif`, `.tiff`, `.png`, `.jpg`, `.jpeg` |
| Tamaño máximo | 50 MB |
| Formato ideal | GeoTIFF de 6 bandas (R, G, B, NIR, SWIR1, SWIR2) |

```bash
curl -X POST localhost:8000/api/predict \
  -F "file=@escena_satipo.png"
```

**Response `200`**

```json
{
  "probability": 0.86148,
  "label": "incendio",
  "threshold": 0.52,
  "confidence": "alta",
  "inference_ms": 52.41,
  "model_version": "2.4.1",
  "is_simulated": true,
  "filename": "escena_satipo.png",
  "warnings": [
    "La imagen tiene 3 bandas (RGB) y el modelo fue entrenado con 6 (R, G, B, NIR, SWIR1, SWIR2). Las bandas infrarrojas se replicaron a partir del canal rojo: la firma térmica del fuego no está presente y la probabilidad devuelta no es representativa."
  ]
}
```

| Campo | Tipo | Descripción |
|---|---|---|
| `probability` | float [0,1] | Probabilidad de incendio |
| `label` | `"incendio"` \| `"no_incendio"` | Clase, según `probability >= threshold` |
| `threshold` | float | Umbral aplicado (0.52) |
| `confidence` | `"alta"` \| `"media"` \| `"baja"` | Distancia al umbral: ≥0.30 alta, ≥0.12 media, resto baja |
| `inference_ms` | float | Tiempo de inferencia |
| `is_simulated` | bool | **Ver arriba** |
| `warnings` | string[] | Avisos sobre la imagen |

**Sobre `warnings`.** No es decorativo. Si se sube un PNG/JPG, la imagen no tiene NIR ni SWIR —las bandas donde se ve el fuego—, así que se replican desde el canal rojo y **la probabilidad no es representativa**. Otros avisos: reescalado, píxeles sin dato (NaN), bandas sobrantes descartadas, GeoTIFF sin CRS.

**Sobre `confidence`.** Una probabilidad de 0.53 con umbral 0.52 es técnicamente "incendio", pero apenas. `confidence: "baja"` lo dice sin que haya que hacer la resta.

**Errores**

| Código | Cuándo |
|---|---|
| `400` | Formato no admitido, archivo vacío, >50 MB, imagen ilegible, bandas insuficientes |
| `422` | Falta el campo `file` |
| `503` | El modelo no está disponible (falta el `.h5`, o falta rasterio para leer un GeoTIFF) |

```bash
curl -X POST localhost:8000/api/predict -F "file=@notas.txt"
```
```json
{
  "detail": "Formato '.txt' no admitido. Formatos válidos: .jpeg, .jpg, .png, .tif, .tiff."
}
```

---

### `POST /api/predict/batch`

Clasifica hasta **20** imágenes. Un archivo defectuoso no invalida el lote.

```bash
curl -X POST localhost:8000/api/predict/batch \
  -F "files=@escena_1.tif" -F "files=@escena_2.tif"
```

```json
{
  "results": [ /* PredictionResponse por cada archivo procesado */ ],
  "total": 2,
  "errores": []
}
```

Los archivos que fallan aparecen en `errores` con su motivo, y el resto se procesa igual:

```json
{
  "results": [ /* ... */ ],
  "total": 1,
  "errores": [
    {"archivo": "roto.tif", "error": "No se pudo leer la imagen: ..."}
  ]
}
```

El límite de 20 no es arbitrario: cada imagen ocupa 1.5 MB en memoria como `float32` y la inferencia es secuencial. Un lote mayor bloquearía el worker.

---

## Alertas

> **Procedencia.** Los focos provienen de una muestra estática de 8 registros en `reports/metrics/alerts_sample.json`, para que el sistema se pueda ejecutar sin credenciales. **No son detecciones en vivo.** Con `FIRMS_MAP_KEY` configurada en `.env`, `src/data/download_firms.py` obtiene los focos reales de NASA FIRMS con este mismo esquema. Esa descarga corre server-side: la MAP_KEY nunca llega al navegador, y FIRMS no envía cabeceras CORS.

### `GET /api/alerts`

Lista los focos, **ordenados por FRP descendente**.

| Parámetro | Tipo | Descripción |
|---|---|---|
| `region` | string | Región exacta, insensible a mayúsculas (`Junín`, `Cusco`, `Ayacucho`, `Cajamarca`) |
| `min_frp` | float ≥ 0 | FRP mínimo en megavatios |
| `min_prob` | float [0,1] | Probabilidad mínima |
| `limit` | int 1–1000 | Máximo de focos (por defecto 100) |

Los filtros se combinan con AND.

```bash
curl "localhost:8000/api/alerts?region=Jun%C3%ADn&min_frp=50"
```

```json
{
  "alerts": [
    {"id": 1, "region": "Junín", "distrito": "Satipo", "frp": 247.0, "probabilidad": 0.98},
    {"id": 5, "region": "Junín", "distrito": "Chanchamayo", "frp": 58.0, "probabilidad": 0.86}
  ],
  "total": 2,
  "criticas": 1,
  "last_pass": "2026-01-15T14:32:00-05:00",
  "fuente": "Muestra estatica de focos. NO son detecciones en vivo."
}
```

`criticas` cuenta los focos con `probabilidad >= 0.90` **después de filtrar**, no sobre el total.

### `GET /api/alerts/{id}`

Detalle de un foco. `404` si no existe.

```bash
curl localhost:8000/api/alerts/3
```

```json
{
  "id": 3,
  "region": "Ayacucho",
  "distrito": "Huanta",
  "lat": -12.93,
  "lon": -74.25,
  "frp": 132.0,
  "timestamp": "2026-01-15T14:10:00-05:00",
  "hora": "14:10",
  "probabilidad": 0.94,
  "plataforma": "Sentinel-2",
  "altitud_msnm": 2680,
  "ndvi": 0.24,
  "temperatura_c": 47.0,
  "confianza": "alta",
  "daynight": "D"
}
```

**Esquema `Alert`**

| Campo | Tipo | Descripción |
|---|---|---|
| `id` | int | Identificador |
| `region` | string | Región |
| `distrito` | string | Distrito |
| `lat`, `lon` | float | Coordenadas WGS84 |
| `frp` | float ≥ 0 | Fire Radiative Power en megavatios |
| `timestamp` | string | Pasada satelital, ISO 8601 con offset (`-05:00`) |
| `hora` | string | Hora local `HH:MM` |
| `probabilidad` | float [0,1] | Probabilidad asignada por el modelo |
| `plataforma` | `MODIS` \| `VIIRS` \| `Sentinel-2` | Sensor de origen |
| `altitud_msnm` | int | Altitud en metros |
| `ndvi` | float | Índice de vegetación |
| `temperatura_c` | float | Temperatura de superficie en °C |
| `confianza` | `alta` \| `media` \| `baja` | Confianza de la detección |
| `daynight` | `D` \| `N` | Pasada diurna o nocturna |

### `GET /api/alerts/stats`

Agregados por región, ordenados por FRP total descendente.

```json
{
  "regiones": [
    {
      "region": "Junín",
      "total": 2,
      "criticas": 1,
      "frp_total": 305.0,
      "frp_promedio": 152.5,
      "frp_maximo": 247.0,
      "probabilidad_promedio": 0.92
    }
  ],
  "total": 8,
  "criticas": 3
}
```

---

## Métricas

Todos estos endpoints leen de `reports/metrics/*.json` y **no recalculan nada**. Cada respuesta incluye un campo `fuente` con su procedencia. El código que las produce está en `src/evaluation/`.

### `GET /api/metrics`

```json
{
  "modelo_base": {
    "accuracy": 0.9428, "precision": 0.9183, "recall": 0.9133,
    "specificity": 0.9569, "f1_score": 0.9156,
    "auc_roc": 0.9751, "auc_pr": 0.9423,
    "umbral_optimo": 0.52, "n_muestras": 2570
  },
  "ensemble": { "accuracy": 0.9617, "pesos": [0.35, 0.33, 0.32], "seeds": [42, 137, 256] },
  "ensemble_postprocesado": { "accuracy": 0.9684, "f1_score": 0.962 },
  "validacion_temporal_2023": { "accuracy": 0.9376, "n_muestras": 1845 },
  "fuente": "Informe de Avance N° 3 · enero 2026",
  "conjunto": "prueba independiente (2010-2022)"
}
```

### `GET /api/metrics/confusion`

Devuelve **dos juegos de métricas**:

```json
{
  "labels": ["No incendio", "Incendio"],
  "matrix": [[1598, 72], [78, 822]],
  "desglose": {"true_negatives": 1598, "false_positives": 72, "false_negatives": 78, "true_positives": 822},
  "metricas_reportadas": {"accuracy": 0.9428, "precision": 0.9183, "recall": 0.9133},
  "metricas_derivadas":  {"accuracy": 0.9416, "precision": 0.9195, "recall": 0.9133},
  "nota_consistencia": "..."
}
```

- `metricas_reportadas` — las cifras publicadas en el Informe N° 3.
- `metricas_derivadas` — las que `src/evaluation/metrics.py` calcula a partir de esta misma matriz.

Difieren hasta en 0.0012 por redondeo en el informe. `recall` y `specificity` coinciden de forma exacta. Ver README, *Limitaciones conocidas*.

### Resto de endpoints

| Endpoint | Contenido | Archivo |
|---|---|---|
| `GET /api/metrics/regions` | 4 regiones + promedio | `por_region.json` |
| `GET /api/metrics/altitude` | 5 rangos altitudinales | `por_altitud.json` |
| `GET /api/metrics/season` | 4 estaciones climáticas | `por_estacion.json` |
| `GET /api/metrics/intensity` | 5 rangos de FRP | `por_intensidad.json` |
| `GET /api/metrics/thresholds` | Tabla de 6 umbrales | `umbrales.json` |
| `GET /api/metrics/bootstrap` | IC 95%, 1,000 iteraciones | `bootstrap_ci.json` |
| `GET /api/metrics/comparison` | 8 modelos comparados | `comparacion_literatura.json` |
| `GET /api/metrics/errors` | 78 FN y 72 FP categorizados | `analisis_errores.json` |
| `GET /api/metrics/benchmark` | 5 plataformas de cómputo | `benchmark_computacional.json` |

Si falta un archivo, el endpoint devuelve `503` con instrucciones para regenerarlo.

---

## Códigos de estado

| Código | Significado |
|---|---|
| `200` | OK |
| `400` | Petición inválida — el `detail` explica qué, en español |
| `404` | El recurso no existe (`/alerts/{id}`) |
| `422` | Validación de FastAPI: falta un campo o tiene el tipo incorrecto |
| `500` | JSON de métricas corrupto |
| `503` | Modelo no disponible o archivo de métricas ausente |

Todos los errores siguen la convención de FastAPI:

```json
{"detail": "mensaje explicativo en español"}
```

---

## CORS

Configurado desde `settings.CORS_ORIGINS` (variable `CORS_ORIGINS` del `.env`), por defecto `http://localhost:5173` (Vite). Métodos permitidos: `GET`, `POST`.

En desarrollo, Vite hace proxy de `/api` hacia `localhost:8000`, así que el navegador ve mismo origen y CORS no interviene. La configuración importa al desplegar el frontend en un dominio distinto al del API.
