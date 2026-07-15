# SIDIF-Andes · Mapa real con MapLibre (Paso 1)

Reemplaza el `<path>` SVG hardcodeado del dashboard por **MapLibre GL JS 5.24.0**
con relieve sombreado real (hillshade sobre DEM).

---

## ⚠️ BUG CONOCIDO — los marcadores no se pintan (`markers: 0`)

**Lo único que falta para que esto quede terminado.** El mapa carga bien; los 8 focos no aparecen.

### Síntoma

El dashboard muestra el mapa con relieve, atribución y controles, pero **ningún
punto FRP**. Sin errores en consola. `document.querySelectorAll('.maplibregl-marker').length === 0`.

### Diagnóstico

Es una **condición de carrera** con el evento `load` de MapLibre.

Verificado instrumentando el ciclo de vida en Chrome:

```
mapExists: true | loaded: true | styleLoaded: true | markers: 0
--- traza ---
  · create() llamado
  · create() devolvió, loaded()=false      <-- se enganchó tarde
  (EVENT load nunca se registró en el listener del componente)
  (markerEl() nunca se llamó)
```

El mapa **sí** termina cargado (`loaded() === true`), pero `syncMarkers()` nunca corre.

La secuencia problemática:

1. `sidif-map.js:209` → `create()` ya engancha internamente `map.once('load', ...)` (para el `fitBounds`).
2. `SIDIF-Andes.dc.html:513` → el componente engancha **después** su propio `this._map.once('load', this.syncMarkers)`.
3. Entre (1) y (2) media una promesa (`SidifMap.ensure().then(...)`). Si el estilo
   ya terminó de cargar en ese intervalo, el evento `load` **ya disparó** y el
   segundo `once()` queda esperando un evento que no volverá a ocurrir.

`once()` de MapLibre sí admite varios listeners — ese no es el problema. El problema
es **engancharse después de que el evento ya pasó**.

### Fix propuesto (1 línea + guarda)

En `SIDIF-Andes.dc.html`, línea **513**, sustituir:

```js
this._map.once('load', this.syncMarkers);
```

por:

```js
// Si el estilo ya cargó, 'load' no volverá a dispararse: llamar directo.
if (this._map.loaded()) this.syncMarkers();
else this._map.once('load', this.syncMarkers);
```

Conviene además que `syncMarkers()` sea idempotente (ya lo es: hace
`.forEach(m => m.remove())` antes de volver a crear los marcadores), por si ambas
rutas llegasen a ejecutarse.

### Cómo verificar que quedó arreglado

En la consola del navegador, con el dashboard abierto:

```js
document.querySelectorAll('.maplibregl-marker').length   // debe dar 8
```

### Nota relacionada: `setStyle()` también borra los marcadores

Los `Marker` son DOM, no capas del estilo, así que **sobreviven** a `setStyle()`.
Pero si cambiás el basemap desde el editor (`componentDidUpdate` →
`setStyle(...)`), conviene re-sincronizar por si acaso. El mismo patrón sirve:

```js
this._map.setStyle(window.SidifMap.styleFor(bm, rel));
this._map.once('styledata', this.syncMarkers);
```

---

## Qué se hizo

- **Fuera** la proyección equirectangular a mano, el polígono `PERU` de ~90
  vértices, el graticule manual y los marcadores posicionados con `top:44,left:41`.
- **Dentro** MapLibre: los focos se ubican con `[lon, lat]` reales y el mapa los
  proyecta solo. Zoom, paneo e inercia gratis.
- Relieve real: **hillshade** sobre DEM Terrarium de AWS (abierto, sin API key).
- Estilo teñido a la paleta SIDIF (sombras `#05090f`, luces teal `#2f6b73`) para
  que el relieve no compita con los focos FRP.

## Verificaciones hechas

| Verificación | Resultado |
|---|---|
| Estilos vs. validador oficial `@maplibre/maplibre-gl-style-spec@26.1.0` | ✓ 0 errores (los 4 estilos) |
| Props de `paint_hillshade` contra el spec real | ✓ verificadas una a una |
| `encoding: 'terrarium'` existe en `source_raster_dem` | ✓ confirmado |
| Orden de tiles: Esri `{z}/{y}/{x}` vs Terrarium `{z}/{x}/{y}` | ✓ correcto (causa típica de mapa en blanco) |
| `renderVals()` tras limpiar la proyección | ✓ ejecuta, 37 claves, sin refs muertas |
| Render en Chrome real | ✓ canvas WebGL 930x690, atribución OK |
| Marcadores | ✗ **0 — ver bug arriba** |

## Cómo probarlo

Los archivos van tal cual: **no hay build**. Servilos por HTTP (no `file://`,
por CORS):

```bash
python3 -m http.server 8000
# abrir http://localhost:8000/SIDIF-Andes.dc.html
```

Requiere salida a internet hacia `unpkg.com` (MapLibre) y
`s3.amazonaws.com` (tiles DEM).

## Archivos

| Archivo | Estado |
|---|---|
| `sidif-map.js` | **nuevo** — motor de mapa aislado (carga CDN, estilos, marcadores) |
| `SIDIF-Andes.dc.html` | **modificado** — helmet, contenedor `#sidif-map`, ciclo de vida |
| `support.js` | sin tocar |
| `image-slot.js` | sin tocar |

## Detalles de implementación (por qué así)

El runtime `dc` impuso dos restricciones, ambas verificadas leyendo `support.js`:

1. **No soporta `ref`** (0 ocurrencias en el runtime). Por eso el mapa se monta
   con `document.getElementById('sidif-map')` desde `componentDidMount`.
2. **`<helmet>` inyecta los `<script src>` de forma asíncrona**, así que
   `window.maplibregl` puede no existir todavía cuando corre `componentDidMount`.
   De ahí `SidifMap.ensure()`, que hace polling hasta que el global aparece
   (timeout 15 s → estado `mapError` en la UI).

El contenedor sólo existe cuando `screen === 'dashboard'`, por eso el
montaje/desmontaje vive en `componentDidMount` **y** `componentDidUpdate`, y
`componentWillUnmount` llama a `map.remove()` para no fugar el contexto WebGL.

## Basemaps

Prop `basemap` del editor:

- **Oscuro** — sólo relieve teñido sobre `#070a0e`. El que mejor pega con la UI.
- **Terreno** — Esri World Terrain Base, desaturado.
- **Satélite** — Esri World Imagery, atenuado a 0.72.

Prop `showRelief` (antes `showGraticule`, que ya no aplicaba) enciende/apaga el hillshade.

## Siguiente paso

**Paso 2 — datos reales de FIRMS.** Los 8 focos siguen siendo los inventados de
`ALERTS`. Con tu MAP_KEY:

```
https://firms.modaps.eosdis.nasa.gov/api/area/csv/{MAP_KEY}/VIIRS_SNPP_NRT/-82,-19,-68,0/1
```

Devuelve `latitude, longitude, bright_ti4, frp, acq_date, acq_time, confidence, daynight`,
que alimenta `ALERTS` directo. Ojo: la key **no puede ir en el cliente** y FIRMS no
manda cabeceras CORS → hace falta un proxy mínimo (Cloudflare Worker / Vercel
function) que la guarde y cachee ~10 min.
