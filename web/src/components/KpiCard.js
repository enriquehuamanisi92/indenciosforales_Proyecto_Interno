/** Tarjeta de KPI: etiqueta, valor grande, unidad, delta y franja de acento. */

import { el } from '../services/format.js';

/**
 * @param {object} p
 * @param {string} p.label
 * @param {string} p.value
 * @param {string} [p.unit]
 * @param {string} [p.delta]   linea de contexto bajo el valor
 * @param {string} [p.accent]  color de la franja lateral
 * @param {string} [p.deltaColor]
 * @param {string} [p.title]   tooltip con la procedencia del dato
 */
export function KpiCard({ label, value, unit = '', delta = '', accent = '#34d1b7', deltaColor = '#8a929c', title }) {
  return el('div.sid-kpi', { title }, [
    el('div.sid-kpi__accent', { style: { background: accent } }),
    el('div.sid-kpi__label', { text: label }),
    el('div.sid-kpi__row', [
      el('span.sid-kpi__value', { text: value }),
      unit && el('span.sid-kpi__unit', { text: unit })
    ]),
    delta && el('div.sid-kpi__delta', { text: delta, style: { color: deltaColor } })
  ]);
}

/** Placeholder mientras el API responde. */
export function KpiSkeleton() {
  return el('div.sid-kpi', [
    el('div.sid-kpi__accent', { style: { background: '#2a323b' } }),
    el('div.sid-skeleton', { style: { height: '11px', width: '60%' } }),
    el('div.sid-skeleton', { style: { height: '29px', width: '45%', marginTop: '11px' } }),
    el('div.sid-skeleton', { style: { height: '11px', width: '70%', marginTop: '9px' } })
  ]);
}
