/**
 * Router hash minimo, sin dependencias.
 *
 * Rutas:
 *   #/panel                  Panel (KPIs + mapa + alertas)
 *   #/deteccion              Detección (detalle del foco; sin id toma el primero)
 *   #/deteccion/:id          Detección de un foco concreto
 *   #/clasificador           Clasificador
 *   #/metricas               Métricas
 */

const routes = [];
let outlet = null;
let current = null; // { destroy? } devuelto por la pantalla anterior

export const DEFAULT_ROUTE = '#/panel';

/**
 * @param {string} pattern  '/deteccion/:id'
 * @param {(params:object) => (HTMLElement | {el:HTMLElement, destroy?:Function})} render
 */
export function route(pattern, render) {
  const names = [];
  const rx = new RegExp(
    '^' +
      pattern
        .replace(/\/:([^/]+)/g, (_, n) => {
          names.push(n);
          return '/([^/]+)';
        })
        .replace(/\//g, '\\/') +
      '$'
  );
  routes.push({ rx, names, render });
}

/** Ruta actual normalizada, sin el '#'. */
function currentPath() {
  const raw = window.location.hash.replace(/^#/, '');
  return raw === '' || raw === '/' ? '/panel' : raw.replace(/\/+$/, '') || '/panel';
}

export const navigate = (path) => {
  window.location.hash = path.startsWith('#') ? path : `#${path}`;
};

/** Nombre de la seccion activa, para que el NavRail marque el boton. */
export function activeSection() {
  const seg = currentPath().split('/')[1] || 'panel';
  return seg;
}

function resolve() {
  const path = currentPath();
  for (const r of routes) {
    const m = path.match(r.rx);
    if (!m) continue;
    const params = {};
    r.names.forEach((n, i) => (params[n] = decodeURIComponent(m[i + 1])));
    return { r, params };
  }
  return null;
}

const listeners = new Set();
/** Se notifica en cada cambio de ruta (lo usa el NavRail). */
export const onRouteChange = (fn) => { listeners.add(fn); return () => listeners.delete(fn); };

function render() {
  if (!outlet) return;

  // Desmontar la pantalla anterior (el mapa libera su contexto WebGL aqui).
  if (current && typeof current.destroy === 'function') {
    try { current.destroy(); } catch (e) { console.error('Error al desmontar la pantalla', e); }
  }
  current = null;
  outlet.replaceChildren();

  const hit = resolve();
  if (!hit) {
    navigate(DEFAULT_ROUTE);
    return;
  }

  const out = hit.r.render(hit.params);
  const node = out instanceof HTMLElement ? out : out?.el;
  if (node) outlet.appendChild(node);
  current = out instanceof HTMLElement ? null : out;

  listeners.forEach((fn) => fn(activeSection()));
}

export function start(outletEl) {
  outlet = outletEl;
  window.addEventListener('hashchange', render);
  if (!window.location.hash) window.location.hash = DEFAULT_ROUTE;
  render();
}
