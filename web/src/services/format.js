/**
 * Formato y escalas de color compartidas.
 *
 * Ojo con el color: ambar / naranja / rojo son colores de ESTADO (intensidad
 * FRP) y viajan siempre junto a la etiqueta numerica, nunca solos. No se usan
 * como series categoricas: en deuteranopia el ambar #f5a524 y el naranja
 * #ff7a1a son practicamente el mismo color.
 */

// ------------------------------------------------------------- severidad ----

/** Severidad segun FRP (MW). Los cortes vienen del prototipo. */
export function severityOf(frp) {
  if (frp >= 200) return { k: 'critico', label: 'Crítico', color: '#ff453a', soft: 'rgba(255,69,58,.15)' };
  if (frp >= 80) return { k: 'alto', label: 'Alto', color: '#ff7a1a', soft: 'rgba(255,122,26,.14)' };
  if (frp >= 30) return { k: 'moderado', label: 'Moderado', color: '#f5a524', soft: 'rgba(245,165,36,.14)' };
  return { k: 'bajo', label: 'Bajo', color: '#d8c24a', soft: 'rgba(216,194,74,.13)' };
}

// ----------------------------------------------------------------- rampa ----

/** Rampa secuencial unica (magnitud). Nunca arcoiris. */
export const RAMP = ['#0d2b28', '#14453f', '#1b6157', '#2a9d8f', '#34d1b7', '#8fecdc'];

/**
 * Mapea t∈[0,1] a la rampa. Se recorta al tramo visible (indices 2..5): sobre
 * el fondo #0f1319 los dos primeros escalones no tienen contraste suficiente.
 */
export function rampColor(t) {
  const lo = 2;
  const clamped = Math.max(0, Math.min(1, Number.isFinite(t) ? t : 0));
  const i = lo + Math.round(clamped * (RAMP.length - 1 - lo));
  return RAMP[i];
}

/** Rampa completa, para celdas que traen su propio fondo (matriz de confusion). */
export function rampColorFull(t) {
  const clamped = Math.max(0, Math.min(1, Number.isFinite(t) ? t : 0));
  return RAMP[Math.round(clamped * (RAMP.length - 1))];
}

// --------------------------------------------------------------- numeros ----

export const pct = (v, d = 2) => `${(v * 100).toFixed(d)}%`;
export const dec = (v, d = 4) => Number(v).toFixed(d);
export const int = (v) => Number(v).toLocaleString('es-PE');

/** Coordenadas en el formato del prototipo: 11.25°S · 74.64°O */
export const coordText = (lat, lon) =>
  `${Math.abs(lat).toFixed(2)}°${lat < 0 ? 'S' : 'N'} · ${Math.abs(lon).toFixed(2)}°${lon < 0 ? 'O' : 'E'}`;

/** Hora legible desde un ISO 8601; si falla, devuelve el crudo. */
export function timeText(iso) {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso ?? '—';
  return d.toLocaleTimeString('es-PE', { hour: '2-digit', minute: '2-digit', hour12: false });
}

/** Fecha larga: 15 ene 2026 · 14:32 */
export function dateText(iso) {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso ?? '—';
  return (
    d.toLocaleDateString('es-PE', { day: 'numeric', month: 'short', year: 'numeric' }) +
    ' · ' +
    timeText(iso)
  );
}

/**
 * "hace 8 min" a partir de un ISO, o la fecha absoluta si ya es antigua.
 *
 * Un tiempo relativo solo informa mientras es reciente: "hace 12 min" dice algo,
 * "hace 180 d" no dice nada y ademas se lee como un sistema averiado. Pasadas
 * 48 h se devuelve la fecha, que es el dato que de verdad importa.
 *
 * Aplica hoy mismo: los focos son una muestra estatica fechada en enero de 2026
 * (ver reports/metrics/alerts_sample.json). La fecha real es la respuesta
 * honesta; adelantarla para que parezca de hoy seria fingir datos en vivo.
 */
export function agoText(iso) {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return '';
  const mins = Math.round((Date.now() - d.getTime()) / 60000);
  if (mins < 1) return 'hace instantes';
  if (mins < 60) return `hace ${mins} min`;
  const hours = Math.round(mins / 60);
  if (hours < 24) return `hace ${hours} h`;
  if (hours < 48) return 'ayer';
  return d.toLocaleDateString('es-PE', { day: 'numeric', month: 'short', year: 'numeric' });
}

// ------------------------------------------------------------------ DOM -----

/** True si el argumento es una lista de hijos y no un objeto de props. */
const isChildren = (v) =>
  Array.isArray(v) || typeof v === 'string' || typeof v === 'number' || v instanceof Node;

/**
 * Constructor de elementos minimo.
 *
 * Admite las dos formas, porque olvidarse del objeto de props vacio es
 * demasiado facil y el fallo es silencioso (los hijos acababan aplicados como
 * atributos `0="[object HTMLElement]"`):
 *   el('div.x', { id: 'y' }, [hijo])
 *   el('div.x', [hijo])
 *
 * @param {string} tag  'div' o 'div.clase.otra'
 */
export function el(tag, props = {}, children = []) {
  if (isChildren(props)) {
    children = props;
    props = {};
  }
  const [name, ...classes] = tag.split('.');
  const node = document.createElement(name || 'div');
  if (classes.length) node.className = classes.join(' ');

  for (const [k, v] of Object.entries(props)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === 'class') node.className = `${node.className} ${v}`.trim();
    else if (k === 'style' && typeof v === 'object') Object.assign(node.style, v);
    else if (k === 'html') node.innerHTML = v;
    else if (k === 'text') node.textContent = v;
    else if (k === 'dataset') Object.assign(node.dataset, v);
    else if (k.startsWith('on') && typeof v === 'function') node.addEventListener(k.slice(2).toLowerCase(), v);
    else node.setAttribute(k, v === true ? '' : String(v));
  }

  for (const c of [].concat(children)) {
    if (c === null || c === undefined || c === false) continue;
    node.appendChild(typeof c === 'string' || typeof c === 'number' ? document.createTextNode(String(c)) : c);
  }
  return node;
}

/** Igual que el(), pero en el namespace SVG. Acepta las mismas dos formas. */
export function svgEl(tag, props = {}, children = []) {
  if (isChildren(props)) {
    children = props;
    props = {};
  }
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(props)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === 'text') node.textContent = v;
    else if (k.startsWith('on') && typeof v === 'function') node.addEventListener(k.slice(2).toLowerCase(), v);
    else node.setAttribute(k, String(v));
  }
  for (const c of [].concat(children)) {
    if (c === null || c === undefined || c === false) continue;
    node.appendChild(typeof c === 'string' || typeof c === 'number' ? document.createTextNode(String(c)) : c);
  }
  return node;
}

export const clear = (node) => { while (node.firstChild) node.removeChild(node.firstChild); return node; };
