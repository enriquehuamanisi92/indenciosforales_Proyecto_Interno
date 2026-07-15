# Arquitectura

Decisiones de diseño de SIDIF-Andes y por qué se tomaron. Este documento explica el *porqué*; el *qué* está en el código.

---

## 1. La decisión que ordena todo el repositorio: dónde vive la simulación

### El problema

El sistema tiene que funcionar de punta a punta —API, frontend, tests— sin los 10.5 TB de imágenes satelitales ni los pesos entrenados. La tentación evidente es sembrar valores de ejemplo por todas partes: unas alertas fijas en el frontend, unos números en el router de métricas, un `random()` en el endpoint de predicción. Funciona, y es la peor opción posible.

Un repositorio así tiene la simulación esparcida en veinte sitios. Nadie —ni el jurado, ni un colaborador futuro, ni los propios autores dentro de seis meses— puede responder a "¿qué parte de esto es real?". Y el día que aparezca el modelo entrenado, hay que cazar cada uno de esos veinte sitios.

### La decisión

**Toda la simulación vive en `api/services/model_loader.py`, y en ningún otro lugar.**

La abstracción es una interfaz mínima:

```python
class BasePredictor(ABC):
    is_simulated: bool = False

    @abstractmethod
    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """(n, 256, 256, 6) → (n,) probabilidades en [0,1]"""
```

Tres implementaciones la cumplen:

| Clase | Qué hace | `is_simulated` |
|---|---|---|
| `KerasPredictor` | Carga el `.h5` y delega en `model.predict` | `False` |
| `MockCNN` | Genera probabilidades sin inferencia real | `True` |
| `EnsemblePredictor` | Combina N predictores por votación ponderada | heredado |

Y una factory decide cuál:

```python
@lru_cache(maxsize=1)
def get_predictor() -> BasePredictor:
    if settings.USE_MOCK_MODEL:
        return MockCNN()
    return KerasPredictor(settings.MODEL_PATH)
```

### Las consecuencias

- El router de predicción llama a `get_predictor()` y **no sabe qué recibió**. Su código es idéntico en ambos modos.
- Pasar a producción es cambiar una línea del `.env`. Cero cambios de código.
- La pregunta "¿qué parte es real?" tiene una respuesta de una línea: *todo menos ese archivo*.
- El test de esa afirmación es un `grep`, y está en el checklist de cierre:
  ```bash
  grep -ri "mock\|fake\|simulad" src/ api/ --include="*.py" | grep -v model_loader.py
  # sólo debe devolver docstrings y comentarios, nunca lógica
  ```

### Por qué `MockCNN` no devuelve un número al azar

Un `random.random()` habría sido más corto. Se descartó por tres razones:

1. **Determinismo.** La misma imagen debe dar siempre la misma probabilidad. Con un azar puro, recargar la página cambia el resultado, y el sistema queda delatado por incoherente en lugar de por declarado. La semilla sale de un hash del contenido de la imagen.
2. **Coherencia física.** `MockCNN` calcula dos estadísticos reales —media de SWIR1 y NDVI aproximado— y decide la clase con ellos. Es una heurística de dos números, no una red convolucional, pero **va en la dirección física correcta**: el fuego eleva el SWIR y deprime el NDVI. Una imagen de vegetación sana da probabilidad baja de verdad, no por casualidad.
3. **Distribución realista.** Las probabilidades se muestrean de distribuciones Beta ajustadas al histograma del Anexo 8.1: `Beta(2,18)` para no-incendio (media ≈ 0.10) y `Beta(22,3)` para incendio (media ≈ 0.88). Un `random()` uniforme produciría un histograma plano que no se parece a la salida de ningún clasificador entrenado.

### Por qué `is_simulated` se expone en el API

Podría haberse ocultado. La decisión de exponerlo es deliberada:

- `GET /api/health` lo devuelve.
- Cada `POST /api/predict` lo devuelve.
- El frontend lo lee y muestra un distintivo "Modo simulación".

Un sistema que declara su modo de operación es un sistema honesto, y además **operativamente correcto**: cualquier cliente del API necesita saber si puede confiar en la probabilidad que recibió. Si mañana el sistema se integra con SENAMHI, ese campo deja de ser una cuestión académica y pasa a ser un requisito.

---

## 2. Por qué FastAPI

| Alternativa | Por qué no |
|---|---|
| **Flask** | Habría que escribir a mano la validación, la serialización y la documentación. Los esquemas Pydantic de `api/schemas.py` dan las tres cosas gratis. |
| **Django REST** | Trae un ORM, migraciones y un panel de administración. No hay base de datos en este sistema: los datos son JSON en disco y arrays de numpy. Todo eso sería peso muerto. |
| **TensorFlow Serving** | Sirve modelos, no un API con alertas y métricas. Y obligaría a tener TensorFlow instalado sólo para arrancar, que es justo lo que evita el diseño del predictor. |

Lo que decidió la elección:

1. **`/docs` sale de los esquemas.** No hay documentación de endpoints que mantener sincronizada a mano: OpenAPI se genera del código. Para un proyecto que se va a presentar, que el API se explore sola vale mucho.
2. **La validación es declarativa.** `probability: float = Field(ge=0.0, le=1.0)` es a la vez validación, documentación y contrato.
3. **`async` para las subidas.** `UploadFile` no bloquea el event loop mientras se lee un archivo de 50 MB.

---

## 3. Por qué el frontend es JavaScript vanilla

El prototipo original ya manipulaba el DOM directamente para montar MapLibre, porque **MapLibre no es un componente de React**: es una biblioteca que toma un `<div>` y lo gobierna con WebGL. En React eso vive dentro de un `useEffect` con un `ref`, envuelto en salvaguardas para que el ciclo de vida del framework no le pise el suyo.

Con vanilla, el ciclo de vida del mapa **es** el ciclo de vida del componente. No hay dos.

El segundo motivo es el jurado: `npm install` de vanilla + MapLibre baja unos 30 MB. Con React, Router y un ecosistema de gráficos, son 300 MB y un `node_modules` que hay que explicar.

El costo asumido: no hay estado reactivo. El router hash re-renderiza la pantalla completa al navegar. Para cuatro pantallas es más simple que cualquier alternativa.

---

## 4. Flujo de datos

### Flujo de predicción

```
navegador                api/routers/predict.py       api/services/
  │                             │                            │
  │  POST /api/predict          │                            │
  │  multipart: file            │                            │
  ├────────────────────────────►│                            │
  │                             │  prepare_upload(bytes)     │
  │                             ├───────────────────────────►│ preprocessing.py
  │                             │                            │  · valida ext./tamaño
  │                             │                            │  · decodifica (rasterio|PIL)
  │                             │                            │  · ajusta 3→6 bandas ⚠
  │                             │                            │  · reescala a 256×256
  │                             │                            │  · normaliza a [0,1]
  │                             │◄───────────────────────────┤
  │                             │  (1,256,256,6), warnings[] │
  │                             │                            │
  │                             │  get_predictor()           │
  │                             ├───────────────────────────►│ model_loader.py
  │                             │                            │  ┌──────────────┐
  │                             │                            │  │ USE_MOCK_    │
  │                             │                            │  │ MODEL?       │
  │                             │                            │  └──┬────────┬──┘
  │                             │                            │  MockCNN  KerasPredictor
  │                             │◄───────────────────────────┤
  │                             │  probability, is_simulated │
  │◄────────────────────────────┤                            │
  │  PredictionResponse         │                            │
```

El paso marcado con ⚠ es donde se genera la advertencia más importante: si llega un PNG de 3 bandas, no hay NIR ni SWIR —justo las bandas donde se ve el fuego—, se replican desde el rojo y la respuesta lo dice en `warnings`. La predicción sale igual, pero quien la pidió sabe que no vale lo mismo.

### Flujo de métricas

```
reports/metrics/*.json  ──►  api/routers/metrics.py  ──►  GET /api/metrics/*
        ▲                         (lru_cache)
        │
        │  (hoy: valores de los informes)
        │  (mañana: regenerados desde predicciones reales)
        │
scripts/export_metrics.py  ◄──  src/evaluation/
```

Los endpoints de métricas **no calculan nada**: sirven JSON. El código que los produce vive en `src/evaluation/` y se ejecuta bajo demanda con `scripts/export_metrics.py`.

La separación es a propósito. Calcular bootstrapping de 1,000 iteraciones dentro de un request HTTP sería absurdo, y además las métricas de un modelo entrenado **son constantes**: se calculan una vez y se publican.

`export_metrics.py` se niega a regenerar si el predictor está en modo simulación. Métricas calculadas sobre predicciones simuladas serían números sin significado con apariencia de resultado — exactamente la clase de cosa que este diseño existe para evitar.

---

## 5. Diagrama de componentes

```
┌────────────────────────────── src/config.py ──────────────────────────────┐
│  settings — única fuente de verdad. Todos los módulos leen de aquí.       │
└────┬──────────────┬──────────────┬──────────────┬──────────────┬──────────┘
     │              │              │              │              │
     ▼              ▼              ▼              ▼              ▼
┌─────────┐   ┌──────────┐   ┌────────────┐   ┌────────┐   ┌──────────┐
│src/data │   │src/models│   │src/eval    │   │api/    │   │scripts/  │
│         │   │          │   │            │   │        │   │          │
│download │   │cnn_arch ─┼──►│metrics    ─┼──►│routers/│◄──┤export_   │
│radiom.  │   │train     │   │threshold   │   │        │   │metrics   │
│resample ├──►│ensemble ─┼──►│bootstrap   │   │services│   │          │
│composite│   │postproc  │   │plots       │   │ └model_│   │          │
│augment  │   │          │   │            │   │  loader│   │          │
│build_ds │   │          │   │            │   │   ★    │   │          │
└─────────┘   └──────────┘   └────────────┘   └───┬────┘   └──────────┘
                                                   │
                                                   ▼
                                            ┌─────────────┐
                                            │    web/     │
                                            │  MapLibre   │
                                            └─────────────┘
```

Reglas de dependencia que el repositorio respeta:

- **`src/` no importa de `api/`.** El pipeline y el modelo no saben que existe un servicio web. `scripts/export_metrics.py` sí importa de ambos, y es correcto: es un script de orquestación, no una biblioteca.
- **`api/` importa de `src/`**, nunca al revés.
- **Todo importa de `src/config.py`**, y `config.py` no importa de nadie.
- **`notebooks/` importa de `src/`** y no reimplementa lógica.

---

## 6. Los imports diferidos

TensorFlow, rasterio, GDAL y pyproj **no se importan a nivel de módulo** en ningún sitio. Siempre dentro de la función que los usa:

```python
def build_cnn(...):
    try:
        from tensorflow import keras
    except ImportError as exc:
        raise ImportError(
            "TensorFlow es necesario para construir el modelo. "
            "Instalar con: pip install -r requirements.txt"
        ) from exc
```

Tres razones:

1. **El API arranca sin TensorFlow.** En modo simulación no hace falta, y son 600 MB. Un jurado que quiera ver el sistema funcionando no debería esperar diez minutos de instalación.
2. **GDAL rompe la instalación entera.** Necesita bibliotecas del sistema y falla con `pip` la mitad de las veces, sobre todo en Windows. Que un fallo de GDAL impidiera correr los tests del API sería absurdo: no tienen nada que ver.
3. **Los tests corren sin ninguna de las dos.** La suite completa se ejecuta con las dependencias de `requirements.txt`, sin `requirements-geo.txt`.

El costo: el `ImportError` aparece en tiempo de ejecución, no de import. Se compensa con un mensaje que dice exactamente qué instalar.

---

## 7. Qué se decidió no hacer

| Decisión | Motivo |
|---|---|
| **Sin base de datos** | Ocho focos y doce archivos de métricas. Un `lru_cache` sobre `json.load` resuelve lo mismo sin añadir un servicio que desplegar. Con FIRMS en vivo y series históricas, PostgreSQL + PostGIS sería lo correcto. |
| **Sin Docker** | Habría que mantener imágenes con GDAL y TensorFlow, y el objetivo era que `pip install -r requirements.txt && make api` funcione. Docker sería lo primero que añadiría para desplegar. |
| **Sin autenticación** | No hay datos sensibles ni escrituras. La única credencial del sistema, `FIRMS_MAP_KEY`, es server-side y nunca llega al navegador. |
| **Sin WebSockets** | Las pasadas satelitales son cada varias horas. Un `GET /api/alerts` al cargar la pantalla es suficiente. |
| **Sin CI** | El repositorio no tiene remoto configurado. `make test` y `make lint` son los mismos comandos que correría un workflow. |

---

## 8. Referencias cruzadas

| Pregunta | Archivo |
|---|---|
| ¿Dónde está la arquitectura del modelo? | `src/models/cnn_architecture.py` |
| ¿Cómo se calcula el F1? | `src/evaluation/metrics.py` |
| ¿De dónde sale el umbral 0.52? | `src/evaluation/threshold_search.py` |
| ¿Cómo funciona el ensemble? | `src/models/ensemble.py` |
| ¿Y el filtro espacial? | `src/models/postprocess.py` |
| ¿Los datos son reales? | `src/data/download_firms.py` — FIRMS, requiere MAP_KEY |
| ¿El modelo está entrenado? | `README.md`, sección Estado — modo simulación |
| ¿Dónde está el mock? | `api/services/model_loader.py`, y en ningún otro lugar |
