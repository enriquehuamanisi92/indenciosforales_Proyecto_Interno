# Datos

Origen de los datos, pipeline de procesamiento paso a paso y cómo reproducirlo.

> **Estado.** El repositorio no distribuye imágenes: `data/` contiene sólo `.gitkeep` (ver `.gitignore`). El código de `src/data/` es funcional y procesa escenas reales si se le dan. Este documento explica cómo conseguirlas y qué les hace el pipeline.

---

## 1. Fuentes

### Plataformas satelitales

| Plataforma | Sensores / Bandas | Resolución nativa | Período | Volumen |
|---|---|---|---|---|
| **MODIS** (Aqua/Terra) | Banda 1 (Rojo, 620–670 nm), 2 (NIR, 841–876 nm), 7 (SWIR, 2105–2155 nm) | 250–500 m | Ene 2010 – Dic 2022 | 3.5 TB |
| **VIIRS** (Suomi NPP) | I1 (Rojo, 600–680 nm), I2 (NIR, 846–885 nm), I3 (SWIR, 1580–1640 nm) | 375 m | Ene 2012 – Dic 2022 | 2.8 TB |
| **Sentinel-2** (MSI) | B4 (Rojo), B8 (NIR), B11/B12 (SWIR) | 10–20 m | Ene 2017 – Dic 2022 | 4.2 TB |

**Total: 10.5 TB.** Este es el motivo por el que el repositorio no los incluye.

### Por qué estas bandas

La firma espectral de un incendio activo es específica:

- **SWIR** (onda corta infrarroja) — es la banda decisiva. La combustión emite fuertemente entre 1.6 y 2.2 µm. Un incendio se ve en SWIR aunque el humo tape el visible.
- **NIR** (infrarrojo cercano) — la vegetación sana refleja mucho NIR; la quemada, poco. La caída del NIR delata el área afectada.
- **Rojo** — combinado con NIR da el NDVI: `(NIR − Rojo) / (NIR + Rojo)`. Un NDVI bajo indica poca vegetación viva.

El modelo recibe **6 bandas**: R, G, B, NIR, SWIR1, SWIR2. Las tres primeras aportan contexto visual; las tres últimas, la evidencia física.

### NASA FIRMS — focos de calor

`src/data/download_firms.py` obtiene detecciones de focos activos en tiempo casi real.

```
https://firms.modaps.eosdis.nasa.gov/api/area/csv/{MAP_KEY}/{SOURCE}/{AREA}/{DAYS}
```

- **MAP_KEY** — gratuita en https://firms.modaps.eosdis.nasa.gov/api/map_key/
- **SOURCE** — `VIIRS_SNPP_NRT` (por defecto), `MODIS_NRT`, etc.
- **AREA** — bounding box `oeste,sur,este,norte`. Perú: `-82,-19,-68,0`
- **DAYS** — 1 a 10

Columnas: `latitude`, `longitude`, `bright_ti4`, `frp`, `acq_date`, `acq_time`, `confidence`, `daynight`. (Con fuente MODIS la columna de temperatura de brillo se llama `brightness`; el módulo la normaliza a `bright_ti4`.)

> **⚠️ La MAP_KEY es server-side.** Nunca debe llegar al navegador. Además FIRMS **no envía cabeceras CORS**, así que un fetch desde el frontend fallaría igualmente. Para consumirlo en vivo hace falta un proxy mínimo (Cloudflare Worker, función de Vercel) que guarde la clave y cachee ~10 minutos.

```bash
# .env
FIRMS_MAP_KEY=tu_clave_aqui
FIRMS_AREA=-82,-19,-68,0
```

```bash
python -m src.data.download_firms --days 1 --source VIIRS_SNPP_NRT --output data/raw/focos.csv
```

### Región de estudio

Cuatro regiones andinas: **Junín, Cusco, Ayacucho, Cajamarca**. Cobertura evaluada: 76,500 km².

---

## 2. El pipeline, paso a paso

```
data/raw/{modis,viirs,sentinel2}/          escenas crudas (DN)
        │
        │  ① corrección radiométrica       src/data/radiometric_correction.py
        ▼
   DN → radiancia → reflectancia TOA → sustracción del objeto oscuro → [0,1]
        │
        │  ② remuestreo a 30 m             src/data/resample.py
        ▼
   grid común, bilineal, escenas alineadas al de referencia
        │
        │  ③ máscara de nubes + compuesto  src/data/temporal_composite.py
        ▼
   ventanas de 15 días, mediana por píxel ignorando NaN
        │
data/interim/                              compuestos quincenales
        │
        │  ④ parches + splits              src/data/build_dataset.py
        ▼
data/processed/{train,val,test}/X.npy, y.npy
```

### ① Corrección radiométrica

`src/data/radiometric_correction.py`

```python
dark_object_subtraction(band, percentile=1.0) -> np.ndarray
to_toa_reflectance(dn, gain, offset, sun_elevation) -> np.ndarray
normalize_reflectance(arr) -> np.ndarray
correct_scene(path_in, path_out, sensor)                    # requiere rasterio
```

**Sustracción del objeto oscuro (DOS).** Los píxeles más oscuros de una escena (sombras profundas, agua limpia) deberían reflejar ~0. Si reflejan más, ese exceso es dispersión atmosférica. Se resta el percentil 1 de la banda y se recorta a `[0, ∞)`.

**Reflectancia TOA.** `DN → radiancia` con la ganancia y el offset del sensor, luego corrección por el ángulo de elevación solar: una escena tomada con el sol bajo es más oscura sin que el suelo haya cambiado. Sin este paso, dos escenas de la misma zona en meses distintos no son comparables.

Estas tres primeras funciones son **numpy puro** y funcionan sin rasterio. Sólo `correct_scene`, que lee y escribe GeoTIFF, lo necesita.

### ② Remuestreo a 30 m

`src/data/resample.py`

```python
resample_to_30m(src_path, dst_path, method="bilinear")      # requiere rasterio
align_scenes(reference_path, target_paths, method)          # requiere rasterio
```

Las tres plataformas tienen resoluciones distintas (250–500 m, 375 m, 10–20 m). El modelo necesita un tensor homogéneo, así que todo se lleva a **30 m** con `rasterio.warp.reproject` y `Resampling.bilinear`.

| Plataforma | Nativa | A 30 m | Comentario |
|---|---|---|---|
| MODIS | 250–500 m | interpolación | No inventa detalle: sólo hace el grid compatible |
| VIIRS | 375 m | interpolación | Igual |
| Sentinel-2 | 10–20 m | agregación | Aquí sí se pierde detalle real |

Se eligió 30 m porque es el mínimo común razonable: subir Sentinel-2 a 500 m tiraría su ventaja, y bajar MODIS a 10 m sería inventar información que no está.

`align_scenes` reproyecta un conjunto de escenas al grid exacto de una de referencia. Sin esto, un píxel de MODIS y uno de Sentinel-2 no cubren el mismo trozo de suelo y apilarlos produce basura.

### ③ Máscara de nubes y compuesto temporal

`src/data/temporal_composite.py`

```python
apply_cloud_mask(arr, qa_band, sensor) -> np.ndarray         # numpy puro
median_composite(scene_paths, output_path=None) -> np.ndarray
build_biweekly_composites(input_dir, output_dir, start_date, end_date)
```

**Máscara de nubes.** Cada plataforma trae una banda de calidad con bits de nubosidad:

| Sensor | Banda QA | Bits usados |
|---|---|---|
| MODIS | `state_1km` | nubosidad + sombra de nube |
| Sentinel-2 | `QA60` | nubes densas + cirros |
| VIIRS | `QF1` | bits 2–3 (confianza de nube) |

Los píxeles enmascarados se ponen a `NaN`.

> **Limitación conocida.** Para VIIRS **no se enmascara la sombra de nube**: la posición de ese bit en `QF1` no se pudo confirmar, y se prefirió no implementar una máscara plausible pero errónea. Verificar contra el *VIIRS Surface Reflectance User Guide* antes de procesar VIIRS en serio.

**Compuesto por mediana.** Se apilan todas las escenas de una ventana de 15 días y se toma la mediana por píxel ignorando los `NaN`. La mediana es robusta: una nube residual que se coló en la máscara es un valor extremo y no arrastra el resultado, cosa que la media sí haría.

15 días es el compromiso: suficiente para que casi todo píxel tenga al menos una vista despejada, y corto para no promediar un incendio con el paisaje intacto de dos semanas antes.

### ④ Parches y particiones

`src/data/build_dataset.py`

```python
stack_bands(band_paths) -> np.ndarray                        # (256, 256, 6)
extract_patches(scene, patch_size=256, stride=256) -> np.ndarray
split_dataset(patches, labels, ratios=(0.70,0.15,0.15), stratify=True, seed=42)
save_split(X, y, output_dir)
```

```bash
python -m src.data.build_dataset
```

**Parches.** Las escenas se cortan en teselas de 256×256. Con `stride=256` no hay solapamiento; un stride menor genera más muestras a costa de correlación entre ellas.

**Particiones.** Estratificadas, semilla 42, proporción 70/15/15:

| Conjunto | Imágenes | Con incendio | Sin incendio |
|---|---|---|---|
| Entrenamiento | 12,000 | 4,200 | 7,800 |
| Validación | 2,570 | 900 | 1,670 |
| Prueba | 2,570 | 900 | 1,670 |
| **Total** | **17,140** | **6,000** | **11,140** |

> **⚠️ Nota sobre el redondeo.** Estas cifras **no son proporcionales de forma estricta**. 70/15/15 sobre 17,140 da 11,998 / 2,571 / 2,571, y el 70% de 11,140 no-incendios son 7,798, no 7,800. Ningún redondeo estándar (floor, round, resto mayor, el de scikit-learn) produce la tabla del informe.
>
> `split_dataset` implementa una política declarada en `_allocate_counts`: en grupos ≥1,000 los tamaños se redondean a la decena más cercana y el último conjunto absorbe el resto; en grupos pequeños cae a resto mayor (Hamilton). Esa política reproduce la tabla del informe de forma exacta, incluido el desglose por clase — lo que sugiere que es lo que hicieron los autores. **Es una convención, no matemática pura**, y vive en un solo sitio por si se prefiere el reparto proporcional estricto.

**Salida.** `data/processed/{train,val,test}/`:

| Archivo | Forma | Tipo |
|---|---|---|
| `X.npy` | `(n, 256, 256, 6)` | `float32`, normalizado a [0,1] |
| `y.npy` | `(n,)` | `uint8`, 0 = no incendio, 1 = incendio |

Se leen con `np.load(path, mmap_mode="r")` para no cargar 12,000 imágenes en RAM.

---

## 3. Aumento de datos

`src/data/augmentation.py`

```python
rotate_90(arr, k)              flip_horizontal(arr)      flip_vertical(arr)
adjust_brightness(arr, factor) adjust_contrast(arr, factor)
add_gaussian_noise(arr, sigma, rng)
augment_patch(arr, rng)
class MultibandGenerator(keras.utils.Sequence)
```

| Transformación | Rango | Por qué es válida |
|---|---|---|
| Rotación | 90° / 180° / 270° | Un incendio no tiene orientación canónica |
| Flip H/V | — | Ídem |
| Brillo | 0.8–1.2 | Simula variación de iluminación solar |
| Contraste | — | Simula condiciones atmosféricas |
| Ruido gaussiano | σ pequeño | Simula ruido del sensor |

**No** se usan deformaciones ni recortes con escala: alterarían el tamaño aparente del foco, y el área es justamente una variable predictiva.

### Por qué existe `MultibandGenerator`

`ImageDataGenerator.flow_from_directory` de Keras **no soporta 6 bandas**: asume 1, 3 o 4 canales de imagen convencional. El Informe N° 1 ya lo reconoce.

`MultibandGenerator` hereda de `keras.utils.Sequence` y lee directamente de los `.npy` con `mmap_mode`, aplicando el aumento por lote. Es el único camino para alimentar el modelo con los 6 canales.

---

## 4. Reproducir el pipeline

### Requisitos

```bash
pip install -r requirements.txt
pip install -r requirements-geo.txt   # ver README: GDAL necesita libs del sistema
```

### Pasos

```bash
# 1. Credencial de FIRMS
cp .env.example .env
# editar: FIRMS_MAP_KEY=...

# 2. Focos de calor
python -m src.data.download_firms --days 7 --output data/raw/focos.csv

# 3. Escenas satelitales — descarga manual
#    MODIS/VIIRS : https://ladsweb.modaps.eosdis.nasa.gov/
#    Sentinel-2  : https://dataspace.copernicus.eu/
#    Colocar en data/raw/{modis,viirs,sentinel2}/

# 4. Corrección radiométrica
python -c "from src.data.radiometric_correction import correct_scene; \
           correct_scene('data/raw/modis/escena.tif', 'data/interim/escena_toa.tif', 'modis')"

# 5. Remuestreo a 30 m
python -c "from src.data.resample import resample_to_30m; \
           resample_to_30m('data/interim/escena_toa.tif', 'data/interim/escena_30m.tif')"

# 6. Compuestos quincenales
python -c "from src.data.temporal_composite import build_biweekly_composites; \
           build_biweekly_composites('data/interim', 'data/interim/composites', \
                                     '2022-01-01', '2022-12-31')"

# 7. Dataset final
python -m src.data.build_dataset

# 8. Entrenar
python -m src.models.train --epochs 50 --output models/

# 9. Regenerar métricas desde el modelo real
#    (requiere USE_MOCK_MODEL=false)
python scripts/export_metrics.py --force
```

### Costo estimado

De los informes: 187 experimentos, **3,742 horas de GPU**. Procesar los 76,500 km² de cobertura lleva **8.3 h** en una RTX 3080. No es un pipeline que se corra en una tarde.

---

## 5. Limitaciones del pipeline

1. **Los caminos que usan rasterio no se han ejecutado.** `correct_scene`, `resample_to_30m`, `align_scenes`, la escritura de GeoTIFF de `median_composite` y `build_biweekly_composites` están escritos contra la API real de rasterio, no son stubs, pero se verificaron sólo hasta el `ImportError` y la lógica que los rodea. **No se puede afirmar que funcionen hasta probarlos con escenas reales.** Todo lo que es numpy puro sí está verificado y con tests.
2. **Sombra de nube en VIIRS.** No implementada (ver arriba).
3. **Sin corrección topográfica.** En terreno andino, una ladera orientada al sol y otra en sombra dan reflectancias muy distintas para la misma cobertura. Una corrección topográfica con el DEM reduciría los falsos positivos por suelo desnudo, que son el 38.9% de los FP.
4. **Sin bandas térmicas.** MODIS banda 21/22 y VIIRS I4/I5 miden temperatura de brillo directamente. Es la vía más prometedora para los incendios <5 MW, donde el recall cae a 76.22%.
5. **El redondeo de las particiones es una convención**, no aritmética (ver arriba).
