/**
 * Barra superior: identidad, ultima pasada, plataformas, conteo de alertas
 * y el chip de modo simulación.
 *
 * El chip de simulación NO es decorativo ni opcional: cuando el API responde
 * is_simulated=true, las probabilidades no salen de inferencia real sobre las
 * bandas espectrales. Decirlo en pantalla es transparencia deliberada del
 * proyecto. No lo quites.
 */

import { el, timeText, agoText } from '../services/format.js';
import { getHealth, getAlerts } from '../services/api.js';

const PLATFORMS = ['MODIS', 'VIIRS', 'Sentinel-2'];

export function TopBar() {
  const passValue = el('div.sid-top__val', { text: '—' });
  const alarm = el('div.sid-top__alarm', [
    el('span.sid-top__alarm-dot'),
    el('div', { text: 'Cargando…' })
  ]);
  const statusSlot = el('div', { style: { display: 'flex', alignItems: 'center', gap: '14px' } });

  const bar = el('header.sid-top', [
    el('div', { style: { display: 'flex', alignItems: 'center', gap: '11px' } }, [
      el('div.sid-top__logo', {
        html: `<svg width="17" height="17" viewBox="0 0 16 16" aria-hidden="true">
          <circle cx="8" cy="8.5" r="5" fill="#fff" opacity=".92"/>
          <circle cx="8" cy="9.3" r="2.3" fill="#ff453a"/></svg>`
      }),
      el('div', { style: { lineHeight: '1.1' } }, [
        el('div.sid-top__name', { text: 'SIDIF-Andes' }),
        el('div.sid-top__tag', { text: 'Detección inteligente de incendios forestales' })
      ])
    ]),
    el('div.sid-top__sep'),
    el('div', { style: { display: 'flex', alignItems: 'center', gap: '26px' } }, [
      el('div', { style: { display: 'flex', alignItems: 'center', gap: '9px' } }, [
        el('span.sid-dot'),
        el('div', { style: { lineHeight: '1.2' } }, [
          el('div.sid-top__label', { text: 'Última pasada' }),
          passValue
        ])
      ]),
      el('div', { style: { lineHeight: '1.2' } }, [
        el('div.sid-top__label', { text: 'Plataformas activas', style: { marginBottom: '3px' } }),
        el(
          'div',
          { style: { display: 'flex', gap: '5px' } },
          PLATFORMS.map((p) => el('span.sid-chip', { text: p }))
        )
      ])
    ]),
    el('div', { style: { marginLeft: 'auto', display: 'flex', alignItems: 'center', gap: '14px' } }, [
      statusSlot,
      alarm,
      el('div.sid-top__avatar', { text: 'OP', title: 'Operador' })
    ])
  ]);

  // --- salud: de aqui sale el chip de simulación -------------------------
  getHealth()
    .then((h) => {
      if (h.is_simulated) {
        statusSlot.appendChild(
          el('span.sid-chip--sim', {
            text: 'Modo simulación',
            title:
              'La inferencia es simulada (USE_MOCK_MODEL). Las probabilidades no ' +
              'provienen de un modelo entrenado corriendo sobre las bandas espectrales.'
          })
        );
      }
      const v = el('span.sid-chip', {
        text: `modelo ${h.model_version} · umbral ${h.threshold}`,
        title: `API v${h.version} · estado: ${h.status}`
      });
      statusSlot.appendChild(v);
    })
    .catch(() => {
      statusSlot.appendChild(
        el('span.sid-chip--sim', {
          text: 'API sin respuesta',
          title: 'No se pudo consultar /api/health.'
        })
      );
    });

  // --- conteo de focos y ultima pasada ----------------------------------
  getAlerts()
    .then((data) => {
      passValue.textContent = `${timeText(data.last_pass)} · ${agoText(data.last_pass)}`;
      alarm.replaceChildren(
        el('span.sid-top__alarm-dot'),
        el('div', { style: { fontSize: '11.5px', color: '#9aa2ac' } }, [
          el('span', {
            text: String(data.criticas),
            style: { fontFamily: 'var(--sid-mono)', fontWeight: '600', fontSize: '15px', color: 'var(--sid-red-light)' }
          }),
          ' críticas · ',
          el('span', {
            text: String(data.total),
            style: { fontFamily: 'var(--sid-mono)', fontSize: '13px', color: 'var(--sid-text)' }
          }),
          ' activas'
        ])
      );
    })
    .catch((e) => {
      passValue.textContent = 'sin datos';
      alarm.replaceChildren(
        el('span.sid-top__alarm-dot'),
        el('div', { text: e.message.slice(0, 60), style: { fontSize: '11px', color: '#c39a92' } })
      );
    });

  return bar;
}
