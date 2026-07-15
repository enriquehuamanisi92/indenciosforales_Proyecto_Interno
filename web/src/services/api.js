/**
 * Cliente del API de SIDIF-Andes.
 *
 * Contrato: api/schemas.py. Todo lo que la UI muestra sale de aqui; no hay
 * datos de ejemplo en los componentes. Si el API no responde, se lanza un
 * ApiError con un mensaje en español que la UI pinta tal cual.
 */

const API = import.meta.env.VITE_API_URL ?? '/api';

/** Error de red o de protocolo con mensaje listo para mostrarle al usuario. */
export class ApiError extends Error {
  constructor(message, { status = 0, path = '' } = {}) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.path = path;
  }
}

async function request(path, options) {
  let res;
  try {
    // cache:'no-store' a proposito. El API no manda Cache-Control, asi que el
    // navegador cachea los GET de forma heuristica: con el API caido la barra
    // superior llegaba a pintar la pasada satelital anterior como si fuera la
    // actual. En un panel de monitoreo un dato viejo sin avisar es peor que un
    // error visible.
    res = await fetch(API + path, { cache: 'no-store', ...options });
  } catch {
    throw new ApiError(
      'No se pudo conectar con el servidor. Verifica que el API esté en marcha ' +
        'en http://localhost:8000 y vuelve a intentarlo.',
      { path }
    );
  }

  if (!res.ok) {
    // El API devuelve {detail: "..."} en los errores de FastAPI.
    let detail = '';
    try {
      const body = await res.json();
      detail = typeof body?.detail === 'string' ? body.detail : '';
    } catch {
      /* respuesta sin cuerpo JSON: nos quedamos con el codigo */
    }
    const base =
      res.status === 404
        ? 'El recurso solicitado no existe.'
        : res.status >= 500
          ? 'El servidor tuvo un error interno.'
          : 'El servidor rechazó la solicitud.';
    throw new ApiError(detail || `${base} (HTTP ${res.status})`, { status: res.status, path });
  }

  try {
    return await res.json();
  } catch {
    throw new ApiError('El servidor devolvió una respuesta que no se pudo leer.', { path });
  }
}

const get = (path) => request(path);

// ------------------------------------------------------------------- salud --

export const getHealth = () => get('/health');

// ----------------------------------------------------------------- alertas --

/** @param {{region?:string, min_frp?:number, min_prob?:number, limit?:number}} filters */
export function getAlerts(filters = {}) {
  const qs = new URLSearchParams();
  for (const [k, v] of Object.entries(filters)) {
    if (v !== undefined && v !== null && v !== '') qs.set(k, String(v));
  }
  const q = qs.toString();
  return get(`/alerts${q ? `?${q}` : ''}`);
}

export const getAlert = (id) => get(`/alerts/${id}`);
export const getAlertsStats = () => get('/alerts/stats');

// ---------------------------------------------------------------- metricas --

export const getMetrics = () => get('/metrics');
export const getConfusion = () => get('/metrics/confusion');
export const getMetricsRegions = () => get('/metrics/regions');
export const getMetricsAltitude = () => get('/metrics/altitude');
export const getMetricsSeason = () => get('/metrics/season');
export const getMetricsIntensity = () => get('/metrics/intensity');
export const getMetricsThresholds = () => get('/metrics/thresholds');
export const getMetricsBootstrap = () => get('/metrics/bootstrap');
export const getMetricsComparison = () => get('/metrics/comparison');
export const getMetricsErrors = () => get('/metrics/errors');
export const getMetricsBenchmark = () => get('/metrics/benchmark');

// -------------------------------------------------------------- prediccion --

/**
 * Clasifica una imagen. El API espera multipart con el campo `file`.
 * @param {File} file
 */
export function predict(file) {
  const body = new FormData();
  body.append('file', file);
  return request('/predict', { method: 'POST', body });
}
