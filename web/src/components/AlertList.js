/** Panel de alertas activas, priorizadas por FRP, con filtros por severidad. */

import { el, clear, severityOf, coordText, timeText } from '../services/format.js';

const FILTERS = [
  { k: 'todas', label: 'Todas', test: () => true },
  { k: 'altos', label: 'Alto +', test: (s) => s === 'critico' || s === 'alto' },
  { k: 'criticos', label: 'Críticos', test: (s) => s === 'critico' }
];

/**
 * @param {object} p
 * @param {Array}  p.alerts     focos del API
 * @param {string} [p.lastPass] ISO de la ultima pasada
 * @param {number} [p.threshold]
 * @param {number} [p.selectedId]
 * @param {(id:number)=>void} [p.onSelect]
 */
export function AlertList({ alerts = [], lastPass = '', threshold, selectedId, onSelect }) {
  let filter = 'todas';

  const list = el('div.sid-alerts__list');
  const filterRow = el('div', { style: { display: 'flex', gap: '7px', marginTop: '12px' } });

  const counts = Object.fromEntries(
    FILTERS.map((f) => [f.k, alerts.filter((a) => f.test(severityOf(a.frp).k)).length])
  );

  function renderList() {
    clear(list);
    const shown = alerts.filter((a) => FILTERS.find((f) => f.k === filter).test(severityOf(a.frp).k));

    if (!shown.length) {
      list.appendChild(
        el('div.sid-empty', [
          el('div', {
            style: {
              width: '44px', height: '44px', borderRadius: '50%',
              border: '1.5px solid rgba(52,209,183,.35)', display: 'flex',
              alignItems: 'center', justifyContent: 'center'
            },
            html: `<svg width="20" height="20" viewBox="0 0 20 20" fill="none" stroke="#34d1b7" stroke-width="1.8"><path d="M4 10.5 8 14.5 16 5.5"/></svg>`
          }),
          el('div.sid-empty__t', { text: 'Sin alertas en este filtro' }),
          el('div.sid-empty__d', {
            text: 'No hay focos que cumplan el criterio seleccionado en la última pasada satelital.'
          })
        ])
      );
      return;
    }

    for (const a of shown) {
      const sev = severityOf(a.frp);
      const probPct = Math.round(a.probabilidad * 100);
      // El relleno de probabilidad codifica estado, y el numero va al lado.
      const probColor = a.probabilidad >= 0.9 ? '#34d1b7' : a.probabilidad >= 0.52 ? '#f5a524' : '#8a929c';

      const card = el(
        'button.sid-alert',
        {
          type: 'button',
          class: a.id === selectedId ? 'is-active' : '',
          onclick: () => onSelect?.(a.id)
        },
        [
          el('div.sid-alert__bar', { style: { background: sev.color } }),
          el('div', { style: { flex: '1', minWidth: '0' } }, [
            el('div', { style: { display: 'flex', alignItems: 'baseline', gap: '6px' } }, [
              el('span.sid-alert__region', { text: a.region }),
              el('span.sid-alert__dist', { text: `· ${a.distrito}` }),
              el('span.sid-alert__time', { text: a.hora || timeText(a.timestamp) })
            ]),
            el('div.sid-alert__coord', { text: coordText(a.lat, a.lon) }),
            el('div', { style: { display: 'flex', alignItems: 'center', gap: '8px', marginTop: '9px' } }, [
              el('span.sid-alert__frp', {
                text: `${a.frp} MW`,
                style: { color: sev.color, background: sev.soft },
                title: `Intensidad ${sev.label} · ${a.frp} MW`
              }),
              el('span.sid-alert__plat', { text: a.plataforma }),
              el('div', { style: { marginLeft: 'auto', display: 'flex', alignItems: 'center', gap: '6px' } }, [
                el('span', {
                  text: 'p',
                  style: { fontFamily: 'var(--sid-mono)', fontSize: '9.5px', color: 'var(--sid-text-3)' }
                }),
                el('div.sid-prob-track', [
                  el('div.sid-prob-fill', { style: { width: `${probPct}%`, background: probColor } })
                ]),
                el('span', {
                  text: a.probabilidad.toFixed(2),
                  style: { fontFamily: 'var(--sid-mono)', fontSize: '11px', color: '#c8cdd3' }
                })
              ])
            ])
          ])
        ]
      );
      list.appendChild(card);
    }
  }

  function renderFilters() {
    clear(filterRow);
    for (const f of FILTERS) {
      filterRow.appendChild(
        el(
          'button.sid-filter',
          {
            type: 'button',
            class: filter === f.k ? 'is-active' : '',
            onclick: () => {
              filter = f.k;
              renderFilters();
              renderList();
            }
          },
          [f.label, el('span.sid-filter__n', { text: String(counts[f.k]) })]
        )
      );
    }
  }

  renderFilters();
  renderList();

  return el('div.sid-alerts', [
    el('div.sid-alerts__head', [
      el('div', { style: { display: 'flex', alignItems: 'center', gap: '9px' } }, [
        el('span', {
          style: {
            width: '8px', height: '8px', borderRadius: '50%',
            background: 'var(--sid-red)', boxShadow: '0 0 10px var(--sid-red)'
          }
        }),
        el('h2.sid-alerts__title', { text: 'Alertas activas' }),
        el('span.sid-alerts__hint', { text: 'priorizadas por FRP' })
      ]),
      filterRow
    ]),
    list,
    el('div.sid-alerts__foot', [
      el('span', { text: lastPass ? `Actualizado ${timeText(lastPass)}` : 'Sin pasada registrada' }),
      el('span', { text: threshold != null ? `umbral CNN ≥ ${threshold}` : '' })
    ])
  ]);
}
