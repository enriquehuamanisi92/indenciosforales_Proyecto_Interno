/**
 * sidif-map.js — capa de mapa real para SIDIF-Andes.
 *
 * Reemplaza el <path> SVG hardcodeado por MapLibre GL JS 5.24.0 con relieve
 * sombreado real (hillshade sobre DEM Terrarium de AWS).
 *
 * Vive fuera del runtime dc porque:
 *   - el runtime no soporta `ref`  -> montamos por id con getElementById
 *   - <helmet> inyecta <script src> de forma asíncrona -> hay que esperar al global
 *
 * API pública:
 *   SidifMap.ensure()                  -> Promise<maplibregl>   (carga perezosa del CDN)
 *   SidifMap.create(el, opts)          -> instancia de mapa
 *   SidifMap.styleFor(basemap)         -> objeto style-spec
 *   SidifMap.markerEl(alert)           -> HTMLElement del marcador
 */
(function (global) {
  'use strict';

  var ML_VER = '5.24.0';
  var ML_JS = 'https://unpkg.com/maplibre-gl@' + ML_VER + '/dist/maplibre-gl.js';
  var ML_CSS = 'https://unpkg.com/maplibre-gl@' + ML_VER + '/dist/maplibre-gl.css';

  // Encuadre del área de interés: vertiente oriental andina del Perú.
  var PERU_BOUNDS = [[-81.6, -18.6], [-68.4, -0.0]];
  var PERU_CENTER = [-74.6, -9.9];

  // ---------------------------------------------------------------- carga CDN

  var _p = null;

  function injectCss() {
    if (document.querySelector('link[data-sidif-ml]')) return;
    var l = document.createElement('link');
    l.rel = 'stylesheet';
    l.href = ML_CSS;
    l.setAttribute('data-sidif-ml', '');
    document.head.appendChild(l);
  }

  function injectJs() {
    if (document.querySelector('script[data-sidif-ml]')) return;
    var s = document.createElement('script');
    s.src = ML_JS;
    s.async = true;
    s.setAttribute('data-sidif-ml', '');
    document.head.appendChild(s);
  }

  /** Espera a que window.maplibregl exista (el <helmet> puede seguir cargando). */
  function ensure() {
    if (_p) return _p;
    _p = new Promise(function (resolve, reject) {
      if (global.maplibregl) return resolve(global.maplibregl);
      injectCss();
      injectJs();
      var t0 = Date.now();
      (function poll() {
        if (global.maplibregl) return resolve(global.maplibregl);
        if (Date.now() - t0 > 15000) {
          return reject(new Error('MapLibre no cargó (revisa la conexión a unpkg.com)'));
        }
        setTimeout(poll, 60);
      })();
    });
    return _p;
  }

  // ------------------------------------------------------------------ estilos

  // Relieve: DEM Terrarium de AWS (abierto, sin API key).
  var DEM_TILES = ['https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png'];

  var ESRI = 'https://server.arcgisonline.com/ArcGIS/rest/services/';
  var RASTER = {
    Oscuro: null, // sin raster: fondo + hillshade teñido
    Terreno: [ESRI + 'World_Terrain_Base/MapServer/tile/{z}/{y}/{x}'],
    'Satélite': [ESRI + 'World_Imagery/MapServer/tile/{z}/{y}/{x}']
  };

  var ATTR =
    '<a href="https://www.maplibre.org/" target="_blank">MapLibre</a> · ' +
    'DEM: <a href="https://registry.opendata.aws/terrain-tiles/" target="_blank">AWS Terrain Tiles</a> · ' +
    'Esri, USGS, NASA';

  /**
   * Estilo oscuro coherente con la paleta SIDIF (#0a0d11 / teal #34d1b7).
   * El hillshade se tiñe: sombras azul-negro, luces teal frío.
   */
  function styleFor(basemap, showRelief) {
    var sources = {
      'sidif-dem': {
        type: 'raster-dem',
        tiles: DEM_TILES,
        tileSize: 256,
        encoding: 'terrarium', // verificado contra style-spec v26.1.0
        maxzoom: 13,
        attribution: ATTR
      }
    };

    var layers = [
      { id: 'bg', type: 'background', paint: { 'background-color': '#070a0e' } }
    ];

    var raster = RASTER[basemap];
    if (raster) {
      sources['sidif-raster'] = {
        type: 'raster',
        tiles: raster,
        tileSize: 256,
        maxzoom: 16,
        attribution: ATTR
      };
      layers.push({
        id: 'raster',
        type: 'raster',
        source: 'sidif-raster',
        paint: {
          // Atenuado y desaturado para que los focos FRP sigan siendo el foco visual.
          'raster-opacity': basemap === 'Satélite' ? 0.72 : 0.6,
          'raster-saturation': -0.45,
          'raster-contrast': 0.08,
          'raster-brightness-max': 0.82
        }
      });
    }

    if (showRelief) {
      layers.push({
        id: 'hillshade',
        type: 'hillshade',
        source: 'sidif-dem',
        paint: {
          // Props verificadas contra paint_hillshade (style-spec v26.1.0)
          'hillshade-exaggeration': raster ? 0.45 : 0.72,
          'hillshade-shadow-color': raster ? '#03070c' : '#05090f',
          'hillshade-highlight-color': raster ? '#8fb3c4' : '#2f6b73',
          'hillshade-accent-color': '#0d1a22',
          'hillshade-illumination-direction': 335,
          'hillshade-illumination-anchor': 'viewport'
        }
      });
    }

    return {
      version: 8,
      // Sin glyphs/sprite: no dibujamos etiquetas de texto vía style,
      // así evitamos una dependencia extra de red.
      sources: sources,
      layers: layers
    };
  }

  // --------------------------------------------------------------- marcadores

  /** Marcador DOM: halo + punto, coloreado por severidad FRP. */
  function markerEl(a, pulse) {
    var wrap = document.createElement('div');
    wrap.style.cssText = 'position:relative;width:0;height:0;cursor:pointer';

    var halo = document.createElement('div');
    var hs = a.size * 2.5;
    halo.style.cssText =
      'position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);' +
      'width:' + hs + 'px;height:' + hs + 'px;border-radius:50%;' +
      'background:' + a.soft + ';pointer-events:none';
    if (pulse && (a.sevK === 'critico' || a.sevK === 'alto')) {
      halo.style.animation = 'sidPulse 2.4s ease-out infinite';
    }

    var dot = document.createElement('div');
    dot.style.cssText =
      'position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);' +
      'width:' + a.size + 'px;height:' + a.size + 'px;border-radius:50%;' +
      'background:' + a.color + ';' +
      'box-shadow:0 0 0 1.5px rgba(0,0,0,.55),0 0 14px ' + a.color + ';' +
      'border:1.5px solid rgba(255,255,255,.85)';

    wrap.appendChild(halo);
    wrap.appendChild(dot);
    wrap.title = a.region + ' · ' + a.dist + ' · ' + a.frpText;
    return wrap;
  }

  // -------------------------------------------------------------------- mapa

  function create(el, opts) {
    opts = opts || {};
    var ml = global.maplibregl;
    var map = new ml.Map({
      container: el,
      style: styleFor(opts.basemap || 'Oscuro', opts.showRelief !== false),
      center: PERU_CENTER,
      zoom: 4.4,
      minZoom: 3,
      maxZoom: 12,
      attributionControl: false,
      dragRotate: false,
      pitchWithRotate: false,
      // El mapa vive dentro de un dashboard con scroll: exigir ctrl/⌘
      // evita secuestrar la rueda del usuario.
      cooperativeGestures: true
    });

    map.touchZoomRotate && map.touchZoomRotate.disableRotation();
    map.addControl(new ml.AttributionControl({ compact: true }), 'bottom-right');

    map.once('load', function () {
      map.fitBounds(PERU_BOUNDS, { padding: 24, duration: 0 });
    });

    return map;
  }

  global.SidifMap = {
    ensure: ensure,
    create: create,
    styleFor: styleFor,
    markerEl: markerEl,
    BOUNDS: PERU_BOUNDS,
    VERSION: ML_VER
  };
})(window);
