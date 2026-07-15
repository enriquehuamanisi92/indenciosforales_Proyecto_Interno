# SIDIF-Andes

Sistema web de detección temprana de incendios forestales en los Andes del Perú a partir de imágenes satelitales MODIS, VIIRS y Sentinel-2.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688)
![Vite](https://img.shields.io/badge/Vite-5-646cff)
![Licencia](https://img.shields.io/badge/Licencia-MIT-34d1b7)
![Tests](https://img.shields.io/badge/tests-pytest-0a9edc)

---

## Contexto académico

Proyecto de investigación · **Universidad Tecnológica del Perú (UTP)** · 2026

**Autores**
- Romero Alva, Víctor Niels
- Huamani Uriarte, Enrique Lee

Este repositorio implementa el sistema descrito en los cuatro informes entregados del proyecto (Avance N° 1, N° 2, N° 3 e Informe Final). Todas las cifras que aparecen en el código, en `reports/metrics/*.json` y en la interfaz provienen de esos informes; cada archivo de métricas declara su procedencia en el campo `fuente`.

---

## ⚠️ Estado del proyecto — léelo antes que nada

Este repositorio implementa el sistema web descrito en el Informe Final. El pipeline de procesamiento de datos satelitales, la arquitectura CNN, el ensemble, el post-procesamiento espacial, la evaluación y el API son **implementaciones funcionales**.

> ### La inferencia opera en modo simulación
>
> Con la configuración por defecto (`USE_MOCK_MODEL=true`), **las probabilidades que devuelve el sistema no provienen de inferencia real sobre las bandas espectrales.**
>
> El dataset completo (10.5 TB de imágenes MODIS/VIIRS/Sentinel-2) y los pesos entrenados no se distribuyen en este repositorio por su volumen. `api/services/model_loader.py` contiene un predictor simulado (`MockCNN`) que reproduce la distribución de probabilidades reportada en el Anexo 8.1 del Informe N° 3.
>
> **Ese archivo es el único punto simulado del sistema.** Está aislado tras la interfaz `BasePredictor`, y el resto del código no sabe —ni necesita saber— qué implementación recibió.
>
> El modo simulación es visible desde fuera, a propósito:
> - `GET /api/health` devuelve `is_simulated: true`
> - cada respuesta de `POST /api/predict` incluye `is_simulated: true`
> - la interfaz muestra un distintivo **"Modo simulación"** en la barra superior
>
> **Para operar con el modelo real:** colocar `cnn_incendios_andes.h5` en `models/` y establecer `USE_MOCK_MODEL=false` en `.env`. No se requiere ningún otro cambio de código.

---

## Arquitectura

```
   ┌──────────────────────────────────────────────────────────────────┐
   │  ADQUISICIÓN                                    src/data/        │
   │                                                                  │
   │  NASA FIRMS ──┐                                                  │
   │  MODIS  3.5TB ├─→ corrección      ─→ remuestreo ─→ compuesto     │
   │  VIIRS  2.8TB │   radiométrica       a 30 m        quincenal     │
   │  S-2    4.2TB ┘   (DOS + TOA)        (bilineal)    (mediana)     │
   └───────────────────────────┬──────────────────────────────────────┘
                               │  parches 256×256×6 (R,G,B,NIR,SWIR1,SWIR2)
                               ▼
   ┌──────────────────────────────────────────────────────────────────┐
   │  MODELO                                         src/models/      │
   │                                                                  │
   │  CNN 19 capas ─→ ensemble 3× ─→ filtro de coherencia             │
   │  (4 bloques      (seeds 42/137/256   espacial 3×3               │
   │   conv+BN+pool)   pesos .35/.33/.32)                             │
   └───────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
   ┌──────────────────────────────────────────────────────────────────┐
   │  EVALUACIÓN                                     src/evaluation/  │
   │  métricas · barrido de umbral · bootstrapping · figuras          │
   └───────────────────────────┬──────────────────────────────────────┘
                               │  reports/metrics/*.json
                               ▼
   ┌──────────────────────────────────────────────────────────────────┐
   │  API  (FastAPI)                                 api/             │
   │                                                                  │
   │        ┌─────────────────────────────────────┐                   │
   │        │  model_loader.py  ★ ÚNICO MOCK      │                   │
   │        │  BasePredictor                      │                   │
   │        │   ├─ KerasPredictor  (modelo real)  │                   │
   │        │   ├─ MockCNN         (simulado) ◄── USE_MOCK_MODEL      │
   │        │   └─ EnsemblePredictor              │                   │
   │        └─────────────────────────────────────┘                   │
   │                                                                  │
   │  /api/predict   /api/alerts   /api/metrics   /api/health         │
   └───────────────────────────┬──────────────────────────────────────┘
                               │  JSON
                               ▼
   ┌──────────────────────────────────────────────────────────────────┐
   │  WEB  (Vite + JS vanilla + MapLibre GL)         web/             │
   │  Panel · Detección · Clasificador · Métricas                     │
   └──────────────────────────────────────────────────────────────────┘
```

El punto importante del diagrama es el recuadro `model_loader.py`: la simulación está confinada ahí. Cambiar `USE_MOCK_MODEL` a `false` sustituye `MockCNN` por `KerasPredictor` y nada más del sistema se entera.

---

## Estructura del repositorio

```
sidif-andes/
├── src/
│   ├── config.py                  # única fuente de verdad de parámetros
│   ├── data/                      # pipeline satelital — código real
│   │   ├── download_firms.py      #   descarga de focos NASA FIRMS
│   │   ├── radiometric_correction.py  # DOS + reflectancia TOA
│   │   ├── resample.py            #   remuestreo a 30 m
│   │   ├── temporal_composite.py  #   compuestos quincenales por mediana
│   │   ├── augmentation.py        #   aumento de datos multibanda
│   │   └── build_dataset.py       #   parches, splits estratificados
│   ├── models/                    # modelo — código real
│   │   ├── cnn_architecture.py    #   las 19 capas del Informe N° 2
│   │   ├── train.py               #   entrenamiento + callbacks
│   │   ├── ensemble.py            #   votación ponderada
│   │   └── postprocess.py         #   filtro de coherencia espacial 3×3
│   └── evaluation/                # evaluación — código real
│       ├── metrics.py             #   accuracy, precision, recall, F1, AUC
│       ├── threshold_search.py    #   barrido del umbral óptimo
│       ├── bootstrap_ci.py        #   intervalos de confianza
│       └── plots.py               #   figuras de los anexos
│
├── api/
│   ├── main.py                    # app FastAPI, CORS, /api/health
│   ├── schemas.py                 # contrato Pydantic
│   ├── routers/                   #   predict · alerts · metrics
│   └── services/
│       ├── model_loader.py        # ★ ÚNICO PUNTO SIMULADO DEL SISTEMA
│       └── preprocessing.py       #   decodificación y normalización
│
├── web/                           # frontend Vite + JS vanilla + MapLibre
├── tests/                         # pytest — prueban la lógica real, no el mock
├── notebooks/                     # 4 notebooks; importan de src/, no duplican
├── docs/                          # ARQUITECTURA.md · API.md · DATOS.md
├── reports/metrics/               # las tablas de los informes, como JSON
├── scripts/                       # run_api.sh · run_web.sh · export_metrics.py
├── prototype/                     # prototipo original en un solo HTML (histórico)
├── data/                          # vacío en git — ver .gitignore
└── models/                        # vacío en git — los .h5 no se versionan
```

---

## Instalación

Requiere **Python 3.10+** y **Node 18+**.

```bash
git clone <url-del-repositorio>
cd sidif-andes

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
cp .env.example .env
```

### Sobre las dependencias geoespaciales

`rasterio`, `GDAL` y `pyproj` están en un archivo aparte, `requirements-geo.txt`, y **no hacen falta** para levantar el API, el frontend ni los tests: los módulos que las usan las importan de forma diferida, dentro de la función.

Sólo se necesitan para ejecutar el pipeline de `src/data/` sobre escenas satelitales reales. GDAL es la que siempre falla, porque necesita la biblioteca del sistema antes que el paquete de Python:

```bash
# Linux
sudo apt install libgdal-dev && pip install GDAL==$(gdal-config --version)

# macOS
brew install gdal && pip install GDAL

# Windows — con pip suele fallar; usar conda
conda install -c conda-forge gdal rasterio

pip install -r requirements-geo.txt
```

---

## Uso

```bash
make api      # API      → http://localhost:8000   (documentación en /docs)
make web      # Frontend → http://localhost:5173
make test     # Suite de tests
make metrics  # Comprueba si las métricas se pueden regenerar
```

Sin `make`, lo mismo a mano:

```bash
python -m uvicorn api.main:app --reload    # terminal 1
cd web && npm install && npm run dev       # terminal 2
python -m pytest -v
```

Comprobación rápida de que el API responde:

```bash
curl localhost:8000/api/health
# {"status":"ok","model_loaded":true,"is_simulated":true,"model_version":"2.4.1",...}
#                                     ^^^^^^^^^^^^^^^^^^ modo simulación, declarado
```

---

## Resultados

Conjunto de prueba independiente, n=2,570, umbral 0.52. Fuente: Informe de Avance N° 3.

| Métrica | CNN base | Ensemble | Ensemble + filtro espacial |
|---|---|---|---|
| Accuracy | 94.28% | 96.17% | **96.84%** |
| Precision | 91.83% | 94.26% | **96.54%** |
| Recall | 91.33% | **96.23%** | 95.87% |
| F1-Score | 0.9156 | 0.9521 | **0.9620** |
| Specificity | 95.69% | — | 97.12% |
| AUC-ROC | 0.9751 | — | — |
| AUC-PR | 0.9423 | — | — |

**Matriz de confusión** (CNN base)

|  | Predicho: No incendio | Predicho: Incendio |
|---|---|---|
| **Real: No incendio** | 1,598 | 72 |
| **Real: Incendio** | 78 | 822 |

**Comparación**

| Modelo | Accuracy | F1 | Origen |
|---|---|---|---|
| Threshold-based (MODIS) | 82.4% | 0.8061 | Literatura |
| Random Forest | 88.7% | 0.8539 | Baseline propio |
| SVM (RBF) | 89.2% | 0.8649 | Baseline propio |
| CNN Simple (3 capas) | 91.3% | 0.8905 | Baseline propio |
| U-Net (Rashkovetsky, 2021) | 93.8% | 0.9133 | Literatura |
| Recursive Transformer (Zhang, 2024) | 95.1% | 0.9334 | Literatura |
| **CNN propuesto** | **94.28%** | **0.9156** | Este estudio |
| **Ensemble optimizado** | **96.17%** | **0.9521** | Este estudio |

Las cifras de literatura son **referenciales**: se obtuvieron sobre datasets distintos, no sobre el conjunto de prueba de este trabajo. No es un benchmark controlado. Los tres baselines propios sí se evaluaron sobre el mismo conjunto (n=2,570).

**Validación temporal** (ene–mar 2023, 1,845 imágenes fuera de muestra): accuracy 93.76%, F1 0.9135. La caída frente al conjunto de prueba es de 0.52 pp, lo que sugiere que el modelo no está sobreajustado al periodo de entrenamiento.

---

## Modelo

**Arquitectura — 19 capas** (Tabla 8 del Informe N° 2), en `src/models/cnn_architecture.py`:

| # | Tipo | Parámetros | Salida |
|---|---|---|---|
| 1 | Entrada | 256×256×6 | 256×256×6 |
| 2 | Conv2D | 32 filtros, 3×3, same, ReLU | 256×256×32 |
| 3 | BatchNormalization | — | 256×256×32 |
| 4 | MaxPooling2D | 2×2 | 128×128×32 |
| 5 | Conv2D | 64 filtros, 3×3, same, ReLU | 128×128×64 |
| 6 | BatchNormalization | — | 128×128×64 |
| 7 | MaxPooling2D | 2×2 | 64×64×64 |
| 8 | Conv2D | 128 filtros, 3×3, same, ReLU | 64×64×128 |
| 9 | BatchNormalization | — | 64×64×128 |
| 10 | MaxPooling2D | 2×2 | 32×32×128 |
| 11 | Conv2D | 256 filtros, 3×3, same, ReLU | 32×32×256 |
| 12 | BatchNormalization | — | 32×32×256 |
| 13 | MaxPooling2D | 2×2 | 16×16×256 |
| 14 | Flatten | — | 65,536 |
| 15 | Dense | 512 neuronas, ReLU | 512 |
| 16 | Dropout | 0.5 | 512 |
| 17 | Dense | 128 neuronas, ReLU | 128 |
| 18 | Dropout | 0.5 | 128 |
| 19 | Dense (salida) | 1 neurona, sigmoid | 1 |

Loss `binary_crossentropy` · Optimizer `Adam(lr=1e-4)` · 50 épocas · early stopping con paciencia 10.

**Hiperparámetros: inicial vs. óptimo**

| Hiperparámetro | Inicial | Óptimo |
|---|---|---|
| Learning rate | 0.001 | 0.0005 |
| Batch size | 32 | 64 |
| Dropout (capa 1) | 0.5 | 0.4 |
| Dropout (capa 2) | 0.5 | 0.3 |
| Filtros Conv2D | 32/64/128/256 | 64/128/256/512 |
| Early stopping patience | 10 | 15 |

Búsqueda: grid search + optimización bayesiana, validación cruzada k=5 estratificada. 187 experimentos, 3,742 horas de GPU. Mejor: experimento #143, F1=0.9387 en validación.

**Rendimiento computacional**

| Plataforma | ms/imagen | Throughput | Memoria |
|---|---|---|---|
| CPU Intel i7-12700K | 342 | 2.92 img/s | 1,247 MB |
| GPU RTX 3060 | 67 | 14.93 img/s | 3,856 MB |
| GPU RTX 3080 | 47 | 21.28 img/s | 4,124 MB |
| GPU A100 | 28 | 35.71 img/s | 5,673 MB |
| Ensemble (3× RTX 3080) | 141 | 7.09 img/s | 12,372 MB |

---

## Datos

| Plataforma | Bandas | Período | Volumen |
|---|---|---|---|
| MODIS (Aqua/Terra) | 1 (Rojo), 2 (NIR), 7 (SWIR) | Ene 2010 – Dic 2022 | 3.5 TB |
| VIIRS (NPP) | I1 (Rojo), I2 (NIR), I3 (SWIR) | Ene 2012 – Dic 2022 | 2.8 TB |
| Sentinel-2 | B4, B8, B11/B12 | Ene 2017 – Dic 2022 | 4.2 TB |

Resolución unificada a **30 m** · compuestos **quincenales por mediana** · **6 bandas** finales (R, G, B, NIR, SWIR1, SWIR2) · entrada al modelo **256×256×6**.

| Conjunto | Imágenes | Con incendio | Sin incendio | Proporción |
|---|---|---|---|---|
| Entrenamiento | 12,000 | 4,200 | 7,800 | 70% |
| Validación | 2,570 | 900 | 1,670 | 15% |
| Prueba | 2,570 | 900 | 1,670 | 15% |
| **Total** | **17,140** | **6,000** | **11,140** | **100%** |

Regiones evaluadas: Junín, Cusco, Ayacucho, Cajamarca.

Ver `docs/DATOS.md` para el pipeline paso a paso y cómo reproducirlo con credenciales de NASA FIRMS.

---

## API

Documentación interactiva completa en **http://localhost:8000/docs**.

| Método | Endpoint | Descripción |
|---|---|---|
| `GET` | `/api/health` | Estado del servicio. **Incluye `is_simulated`.** |
| `POST` | `/api/predict` | Clasifica una imagen (GeoTIFF 6 bandas, o PNG/JPG) |
| `POST` | `/api/predict/batch` | Clasifica hasta 20 imágenes |
| `GET` | `/api/alerts` | Focos detectados. Filtros: `region`, `min_frp`, `min_prob`, `limit` |
| `GET` | `/api/alerts/{id}` | Detalle de un foco |
| `GET` | `/api/alerts/stats` | Agregados por región |
| `GET` | `/api/metrics` | Métricas globales |
| `GET` | `/api/metrics/confusion` | Matriz de confusión |
| `GET` | `/api/metrics/regions` | Desempeño por región |
| `GET` | `/api/metrics/altitude` | Desempeño por rango altitudinal |
| `GET` | `/api/metrics/season` | Desempeño por estación climática |
| `GET` | `/api/metrics/intensity` | Desempeño por intensidad FRP |
| `GET` | `/api/metrics/thresholds` | Tabla de umbrales |
| `GET` | `/api/metrics/bootstrap` | Intervalos de confianza |
| `GET` | `/api/metrics/comparison` | Comparación con la literatura |
| `GET` | `/api/metrics/errors` | Análisis de errores |
| `GET` | `/api/metrics/benchmark` | Rendimiento computacional |

Ver `docs/API.md` para ejemplos de request/response y códigos de error.

---

## Tests

```bash
pytest -v
```

Cubren la **lógica real, no el mock**:

| Archivo | Qué prueba |
|---|---|
| `test_metrics.py` | Reproducción de la matriz publicada, caso degenerado (precision 0.0, no `NaN`), desagregación por grupo, serialización de `np.ndarray` |
| `test_threshold_search.py` | Barrido 0.1–0.9 (81 puntos), umbral óptimo sobre datos separables, validación de argumentos |
| `test_postprocess.py` | Píxel aislado se reclasifica, bloque compacto sobrevive, bordes, idempotencia |
| `test_ensemble.py` | Votación ponderada verificada a mano, pesos que no suman 1 → `ValueError` |
| `test_api.py` | Todos los endpoints, filtros, códigos de error, determinismo del predictor |

Los tests no requieren TensorFlow ni GDAL.

---

## Limitaciones conocidas

Esta sección es deliberadamente explícita. Un proyecto con limitaciones declaradas es defendible; uno que las esconde, no.

### 1. La inferencia es simulada

Ya está dicho arriba, y se repite aquí porque es la limitación que más pesa. Con `USE_MOCK_MODEL=true`, las probabilidades las genera `MockCNN`, no una red entrenada. Todo lo demás del sistema es real, pero **este repositorio no demuestra que el modelo alcance las métricas reportadas**: las toma de los informes.

### 2. Inconsistencias aritméticas en los informes

Al implementar el código y verificarlo contra las tablas publicadas aparecieron tres discrepancias. Se documentan en vez de ajustar el código para taparlas.

**a) La matriz de confusión no reproduce sus propias métricas.**

De la matriz publicada `[[1598, 72], [78, 822]]` se derivan:

| Métrica | Informe | Derivada de la matriz | Δ |
|---|---|---|---|
| Accuracy | 94.28% | **94.16%** | −0.12 pp |
| Precision | 91.83% | **91.95%** | +0.12 pp |
| Recall | 91.33% | 91.33% | exacto ✓ |
| Specificity | 95.69% | 95.69% | exacto ✓ |
| F1-Score | 0.9156 | **0.9164** | +0.0008 |

Recall y specificity coinciden de forma exacta; accuracy, precision y F1 difieren en ~0.12 pp. **No existe ninguna matriz de enteros** con n=2,570, 900 positivos y 1,670 negativos que produzca simultáneamente accuracy=94.28%, precision=91.83% y recall=91.33%. Es un error de redondeo en el informe y no altera ninguna conclusión.

`reports/metrics/confusion_matrix.json` publica ambos juegos (`metricas_reportadas` y `metricas_derivadas`), `GET /api/metrics/confusion` los devuelve los dos, y `tests/test_metrics.py` verifica los derivados con tolerancia estricta.

**b) El umbral "óptimo" 0.52 no maximiza el F1 de la tabla de umbrales publicada.**

Según la Tabla 5 del Anexo 1, el F1 en 0.40 es **0.9169**, superior al 0.9156 de 0.52. El informe describe 0.52 como resultado de un barrido de paso 0.01 sobre el conjunto de validación, mientras que la tabla muestra sólo seis puntos y corresponde al conjunto de prueba: los dos hechos son compatibles, pero la tabla por sí sola no justifica la elección. Anotado en `reports/metrics/umbrales.json`.

**c) El conteo de parámetros del Anexo 6 no cuadra con la arquitectura de la Tabla 8.**

El informe menciona ~8.4M parámetros en la capa densa. Con los cuatro bloques de pooling de la Tabla 8, la salida del Flatten es 16×16×256 = **65,536**, y la Dense de 512 tiene 65,536×512+512 = **33,554,944** (~33.5M). Los ~8.4M corresponderían a un Flatten de 16,384 (8×8×256), es decir, **cinco** bloques de pooling o una entrada de 128×128.

`src/models/cnn_architecture.py` implementa la Tabla 8 tal como está publicada (total: 34,011,937 parámetros) y documenta el cálculo capa por capa. No se ajustó la arquitectura para que cuadrara con el Anexo 6.

**d) Las particiones del dataset no son proporcionales de forma estricta.**

70/15/15 sobre 17,140 imágenes da **11,998 / 2,571 / 2,571**, no los 12,000 / 2,570 / 2,570 de la tabla. Y el 70% de los 11,140 no-incendios son 7,798, no 7,800. Ningún redondeo estándar (floor, round, resto mayor, el de scikit-learn) produce las cifras publicadas.

`split_dataset` implementa una política de redondeo declarada: en grupos ≥1,000 los tamaños se redondean a la decena más cercana y el último conjunto absorbe el resto. Esa política reproduce la tabla del informe de forma exacta, incluido el desglose por clase, lo que sugiere que es la que se usó. **Es una convención, no aritmética pura**, y está a la vista en una sola función. Detalle en `docs/DATOS.md`.

### 3. Limitaciones del modelo reportadas en los informes

- **Incendios de baja intensidad.** El recall cae a **76.22%** por debajo de 5 MW: casi uno de cada cuatro focos pequeños pasa desapercibido. Es el punto más débil, y justo el que más importaría para la detección *temprana*, cuando el incendio todavía es chico.
- **Cobertura nubosa.** En estación húmeda (ene–abr) el F1 baja a **0.8818** frente al 0.9399 de la estación seca. El sensor óptico no ve a través de las nubes.
- **Cajamarca.** Es la región más débil (F1 **0.9201** frente al 0.9612 de Junín).
- **Falsos positivos sistemáticos.** El 38.9% son suelo desnudo de alta reflectancia y el 30.6% actividad volcánica o geotérmica: firmas espectrales genuinamente parecidas a las del fuego. El filtro de coherencia espacial reduce los FP de 72 a 43, pero no elimina la causa.
- **Altitudes extremas.** El desempeño cae por debajo de 1,500 msnm (F1 0.8994) y por encima de 4,500 msnm (F1 0.8794).

### 4. Alcance del repositorio

- Los focos de `/api/alerts` son una **muestra estática de 8 registros**, no detecciones en vivo. Con `FIRMS_MAP_KEY` configurada, `src/data/download_firms.py` trae los reales.
- `reports/figures/` está vacío y en `.gitignore`. Las figuras se regeneran con `src/evaluation/plots.py`.
- Las cifras de literatura de la comparación no fueron reproducidas sobre este conjunto de prueba.

---

## Trabajo futuro

Recomendaciones del Informe Final:

1. **Segmentación en vez de clasificación.** Una U-Net delimitaría el perímetro del incendio, no sólo su presencia en el parche. Es el salto natural desde una CNN de clasificación binaria.
2. **Variables meteorológicas.** Incorporar temperatura, humedad relativa, velocidad del viento y precipitación como canales adicionales o como rama separada del modelo.
3. **Bandas térmicas.** MODIS banda 21/22 y VIIRS I4/I5 miden temperatura de brillo directamente. Atacarían el punto débil de los incendios <5 MW, que es donde la firma térmica existe aunque la señal en SWIR sea marginal.
4. **Datos radar (Sentinel-1).** El SAR atraviesa las nubes: es la vía para la degradación en estación húmeda.
5. **Transferencia institucional.** Integración con SENAMHI, SERFOR e INDECI para que las alertas lleguen a quien puede actuar sobre ellas.

---

## Referencias

Las dos referencias de literatura citadas en la comparación de resultados:

> [1] O. Rashkovetsky, F. Mauracher, M. Langer y M. Schmitt, "Wildfire Detection From Multisensor Satellite Imagery Using Deep Semantic Segmentation," *IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing*, vol. 14, pp. 7001–7016, 2021.
>
> [2] Zhang et al., "Recursive Transformer for wildfire detection," 2024. — *Cita incompleta.*

**Nota sobre esta sección.** El Informe N° 3 contiene 15 referencias en formato IEEE. Este repositorio se construyó a partir del plan de implementación y de las tablas de datos, **sin acceso a los PDF de los informes**, así que sólo se pudieron recuperar las dos que aparecen nombradas en la tabla de comparación, y la segunda de forma incompleta. Completar esta sección copiando la bibliografía del Informe N° 3 antes de la presentación.

---

## Licencia

MIT — ver [LICENSE](LICENSE).

## Cómo citar

```bibtex
@techreport{sidif_andes_2026,
  title  = {SIDIF-Andes: Sistema de detecci{\'o}n de incendios forestales
            en los Andes del Per{\'u} mediante redes neuronales convolucionales},
  author = {Romero Alva, V{\'i}ctor Niels and Huamani Uriarte, Enrique Lee},
  institution = {Universidad Tecnol{\'o}gica del Per{\'u}},
  year   = {2026},
  type   = {Informe de investigaci{\'o}n}
}
```
