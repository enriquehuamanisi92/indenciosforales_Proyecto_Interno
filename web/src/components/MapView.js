/**
 * Mapa MapLibre con relieve real (hillshade sobre DEM Terrarium de AWS).
 *
 * Portado de prototype/sidif-map.js. Los estilos se validaron en su momento
 * contra @maplibre/maplibre-gl-style-spec y se conservan tal cual; lo que
 * cambia es que MapLibre ahora entra como dependencia npm (el CDN existia solo
 * por el runtime `dc`, que ya no esta) y que los focos vienen del API.
 */

import maplibregl from 'maplibre-gl';
import 'maplibre-gl/dist/maplibre-gl.css';
import { el, severityOf, coordText } from '../services/format.js';

// Encuadre del area de interes: vertiente oriental andina del Peru.
const PERU_BOUNDS = [[-81.6, -18.6], [-68.4, -0.0]];
const PERU_CENTER = [-74.6, -9.9];

// DEM Terrarium de AWS: abierto, sin API key.
const DEM_TILES = ['https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png'];

const ESRI = 'https://server.arcgisonline.com/ArcGIS/rest/services/';
const RASTER = {
  Oscuro: null, // sin raster: fondo + hillshade teñido
  Terreno: [ESRI + 'World_Terrain_Base/MapServer/tile/{z}/{y}/{x}'],
  'Satélite': [ESRI + 'World_Imagery/MapServer/tile/{z}/{y}/{x}']
};

const ATTR =
  '<a href="https://www.maplibre.org/" target="_blank" rel="noreferrer">MapLibre</a> · ' +
  'DEM: <a href="https://registry.opendata.aws/terrain-tiles/" target="_blank" rel="noreferrer">AWS Terrain Tiles</a> · ' +
  'Esri, USGS, NASA';

/** Estilo coherente con la paleta SIDIF: sombras azul-negro, luces teal frio. */
export function styleFor(basemap, showRelief) {
  const sources = {
    'sidif-dem': {
      type: 'raster-dem',
      tiles: DEM_TILES,
      tileSize: 256,
      encoding: 'terrarium',
      maxzoom: 13,
      attribution: ATTR
    }
  };

  const layers = [{ id: 'bg', type: 'background', paint: { 'background-color': '#070a0e' } }];

  const raster = RASTER[basemap];
  if (raster) {
    sources['sidif-raster'] = { type: 'raster', tiles: raster, tileSize: 256, maxzoom: 16, attribution: ATTR };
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
        'hillshade-exaggeration': raster ? 0.45 : 0.72,
        'hillshade-shadow-color': raster ? '#03070c' : '#05090f',
        'hillshade-highlight-color': raster ? '#8fb3c4' : '#2f6b73',
        'hillshade-accent-color': '#0d1a22',
        'hillshade-illumination-direction': 335,
        'hillshade-illumination-anchor': 'viewport'
      }
    });
  }

  // Sin glyphs/sprite: no dibujamos etiquetas via style, asi evitamos una
  // dependencia de red extra.
  return { version: 8, sources, layers };
}

/** Marcador DOM: halo + punto, dimensionado y coloreado por FRP. */
function markerEl(alert, pulse) {
  const sev = severityOf(alert.frp);
  const size = 12 + (Math.min(alert.frp, 250) / 250) * 22;

  const wrap = el('div', { style: { position: 'relative', width: '0', height: '0', cursor: 'pointer' } });
  wrap.title = `${alert.region} · ${alert.distrito} · ${alert.frp} MW`;

  const halo = el('div', {
    style: {
      position: 'absolute', top: '50%', left: '50%', transform: 'translate(-50%,-50%)',
      width: `${size * 2.5}px`, height: `${size * 2.5}px`, borderRadius: '50%',
      background: sev.soft, pointerEvents: 'none'
    }
  });
  if (pulse && (sev.k === 'critico' || sev.k === 'alto')) {
    halo.style.animation = 'sidPulse 2.4s ease-out infinite';
  }

  const dot = el('div', {
    style: {
      position: 'absolute', top: '50%', left: '50%', transform: 'translate(-50%,-50%)',
      width: `${size}px`, height: `${size}px`, borderRadius: '50%', background: sev.color,
      boxShadow: `0 0 0 1.5px rgba(0,0,0,.55),0 0 14px ${sev.color}`,
      border: '1.5px solid rgba(255,255,255,.85)'
    }
  });

  wrap.append(halo, dot);
  return wrap;
}

/**
 * @param {object} opts
 * @param {Array}  opts.alerts    focos ya traidos del API
 * @param {string} [opts.basemap] 'Oscuro' | 'Terreno' | 'Satélite'
 * @param {boolean}[opts.showRelief]
 * @param {boolean}[opts.pulse]
 * @param {(id:number)=>void} [opts.onSelect]
 * @returns {{el: HTMLElement, destroy: Function}}
 */
export function MapView({ alerts = [], basemap = 'Oscuro', showRelief = true, pulse = true, onSelect } = {}) {
  const host = el('div.sid-map');

  const root = el('div.sid-panel-map', [
    host,
    el('div.sid-map__badge', [el('span.sid-dot'), el('span', { text: 'Perú · vertiente oriental andina' })]),
    el('div.sid-map__legend', [
      el('div.sid-map__legend-title', { text: 'Intensidad radiativa · FRP' }),
      el('div.sid-map__ramp'),
      el('div.sid-map__ramp-scale', [
        el('span', { text: '0' }), el('span', { text: '30' }), el('span', { text: '80' }),
        el('span', { text: '200' }), el('span', { text: '+ MW' })
      ])
    ]),
    el('div.sid-map__epsg', { text: 'EPSG:4326 · WebMercator' })
  ]);

  let map = null;
  let markers = [];
  let dead = false;

  const showError = (msg) => {
    root.appendChild(
      el('div.sid-map__error', [
        el('div.sid-map__error-t', { text: 'No se pudo cargar el mapa base' }),
        el('div.sid-map__error-d', { text: msg })
      ])
    );
  };

  /**
   * Reproyecta los focos. Idempotente: limpia antes de volver a crear, asi da
   * igual que se la llame por las dos vias de la guarda de abajo.
   */
  const syncMarkers = () => {
    if (dead || !map) return;
    markers.forEach((m) => m.remove());
    markers = [];
    for (const a of alerts) {
      const node = markerEl(a, pulse);
      node.addEventListener('click', () => onSelect?.(a.id));
      markers.push(new maplibregl.Marker({ element: node, anchor: 'center' }).setLngLat([a.lon, a.lat]).addTo(map));
    }
  };

  function boot() {
  try {
    map = new maplibregl.Map({
      container: host,
      style: styleFor(basemap, showRelief),
      center: PERU_CENTER,
      zoom: 4.4,
      minZoom: 3,
      maxZoom: 12,
      attributionControl: false,
      dragRotate: false,
      pitchWithRotate: false,
      // El mapa vive dentro de un dashboard con scroll: exigir ctrl/⌘ evita
      // secuestrar la rueda del usuario.
      cooperativeGestures: true
    });

    map.touchZoomRotate?.disableRotation();
    map.addControl(new maplibregl.AttributionControl({ compact: true }), 'bottom-right');
    map.addControl(new maplibregl.NavigationControl({ showCompass: false }), 'top-right');

    map.once('load', () => map.fitBounds(PERU_BOUNDS, { padding: 24, duration: 0 }));

    // BUG ARREGLADO (ver prototype/README.md): antes se hacia
    // `map.once('load', syncMarkers)` a secas. Como el mapa se creaba tras una
    // promesa, el evento 'load' podia haber disparado ya, y ese once() quedaba
    // esperando un evento que no vuelve: los 8 focos nunca se pintaban.
    // La guarda cubre las dos carreras posibles.
    if (map.loaded()) syncMarkers();
    else map.once('load', syncMarkers);

    // Los Marker son DOM, no capas del estilo, asi que sobreviven a setStyle().
    // Aun asi re-sincronizamos si el estilo se reconstruye.
    map.on('styledata', syncMarkers);

    map.on('error', (e) => {
      // Un tile suelto que falle no debe tumbar la pantalla; se registra y ya.
      console.warn('MapLibre:', e?.error?.message ?? e);
    });
  } catch (e) {
    showError(e?.message ?? 'Error desconocido al inicializar MapLibre.');
  }
  }

  // El mapa se crea solo cuando el contenedor ya esta en el DOM y tiene altura.
  // Si se crea desprendido, MapLibre arranca con un tamaño por defecto y el
  // fitBounds del evento 'load' calcula el zoom con dimensiones que no son las
  // reales: los focos salen apiñados en el centro.
  const ro = new ResizeObserver(() => {
    if (dead || map) return;
    if (root.isConnected && root.clientHeight > 0 && root.clientWidth > 0) {
      ro.disconnect();
      boot();
    }
  });
  ro.observe(root);

  return {
    el: root,
    /** Reencuadra tras un cambio de layout. */
    resize: () => map?.resize(),
    destroy: () => {
      dead = true;
      ro.disconnect();
      markers.forEach((m) => m.remove());
      markers = [];
      // Libera el contexto WebGL: sin esto el navegador los va acumulando.
      map?.remove();
      map = null;
    }
  };
}
