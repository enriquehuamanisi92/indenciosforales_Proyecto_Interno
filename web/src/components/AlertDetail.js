/**
 * Pantalla de Detección: ficha de un foco.
 *
 * Los parches RGB / falso color no existen todavia: el API no sirve imagenes
 * por foco. En vez de inventar una textura se deja el hueco rotulado, que es
 * informacion honesta sobre el estado del sistema.
 */

import { el, clear, severityOf, coordText, dateText } from '../services/format.js';
import { getAlert, getAlerts, getHealth } from '../services/api.js';
import { navigate } from '../router.js';
import { ErrorState, LoadingState } from './States.js';

function bandCard({ title, tag, tagStyle, borderColor, placeholder, note }) {
  return el('div.sid-card', [
    el('div', { style: { display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '11px' } }, [
      el('span.sid-card__title', { text: title }),
      el('span', {
        text: tag,
        style: {
          fontFamily: 'var(--sid-mono)', fontSize: '10px', padding: '2px 7px',
          borderRadius: '5px', ...tagStyle
        }
      })
    ]),
    el('div.sid-band', { style: borderColor ? { borderColor } : {} }, [
      el('div.sid-band__ph', { text: placeholder }),
      el('div.sid-band__grid')
    ]),
    el('div', { text: note, style: { fontSize: '11px', color: '#7a828c', marginTop: '9px', lineHeight: '1.4' } })
  ]);
}

export function AlertDetail({ id } = {}) {
  const root = el('div.sid-scroll');
  root.appendChild(LoadingState('Cargando el foco…'));

  const load = async () => {
    // Sin id explicito: el primero de la lista (el de mayor FRP).
    let alert;
    let health = null;
    if (id) {
      [alert, health] = await Promise.all([getAlert(id), getHealth().catch(() => null)]);
    } else {
      const [list, h] = await Promise.all([getAlerts({ limit: 1 }), getHealth().catch(() => null)]);
      alert = list.alerts[0];
      health = h;
      if (!alert) throw new Error('No hay focos activos que mostrar.');
    }
    return { alert, health };
  };

  load()
    .then(({ alert: a, health }) => {
      const sev = severityOf(a.frp);
      const threshold = health?.threshold ?? 0.52;
      const positive = a.probabilidad >= threshold;
      const probPct = Math.round(a.probabilidad * 100);

      clear(root);
      root.append(
        // --- cabecera ---
        el('div', { style: { display: 'flex', alignItems: 'center', gap: '15px', marginBottom: '18px' } }, [
          el('button.sid-back', { type: 'button', onclick: () => navigate('/panel') }, ['← Alertas']),
          el('div', [
            el('div', { style: { display: 'flex', alignItems: 'center', gap: '11px' } }, [
              el('span.sid-pill', {
                text: sev.label,
                style: { color: sev.color, background: sev.soft, border: `1px solid ${sev.color}` }
              }),
              el('h1.sid-h1', { text: `${a.region} — ${a.distrito}` })
            ]),
            el('div', {
              text: `${coordText(a.lat, a.lon)} · parche 256×256`,
              style: { fontFamily: 'var(--sid-mono)', fontSize: '12px', color: '#7a828c', marginTop: '5px' }
            })
          ]),
          el('div', { style: { marginLeft: 'auto', textAlign: 'right' } }, [
            el('div', {
              text: `SIDIF-${2400 + a.id}`,
              style: { fontFamily: 'var(--sid-mono)', fontSize: '13px', color: '#c8cdd3' }
            }),
            el('div', {
              text: `${a.plataforma} · ${a.frp} MW`,
              style: { fontSize: '11px', color: '#7a828c', marginTop: '3px' }
            })
          ])
        ]),

        // --- bandas ---
        el('div', { style: { display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '14px' } }, [
          bandCard({
            title: 'RGB · color verdadero',
            tag: 'B4·B3·B2',
            tagStyle: { color: 'var(--sid-text-2)', background: 'rgba(255,255,255,.06)' },
            placeholder: 'Parche RGB no disponible: el API todavía no sirve imágenes por foco.',
            note: 'Reflectancia visible. El humo y la cicatriz de quema son difíciles de distinguir de la sombra orográfica.'
          }),
          bandCard({
            title: 'Falso color · NIR-SWIR',
            tag: 'B12·B8·B4',
            tagStyle: { color: '#ffb27a', background: 'rgba(255,122,26,.12)' },
            borderColor: 'rgba(255,122,26,.2)',
            placeholder: 'Composición falso color no disponible: el API todavía no sirve imágenes por foco.',
            note: 'El SWIR realza el frente activo de fuego y la vegetación quemada frente a la sana.'
          })
        ]),

        // --- probabilidad ---
        el('div.sid-card', { style: { padding: '17px 18px', marginTop: '14px' } }, [
          el('div', { style: { display: 'flex', alignItems: 'center', gap: '14px', marginBottom: '15px' } }, [
            el('span.sid-card__title', { text: 'Probabilidad del modelo · CNN' }),
            el('span.sid-verdict', {
              text: positive ? 'POSITIVO · Incendio' : 'NEGATIVO · Sin fuego',
              style: {
                color: positive ? 'var(--sid-red-light)' : 'var(--sid-teal)',
                background: positive ? 'rgba(255,69,58,.12)' : 'rgba(52,209,183,.12)',
                border: `1px solid ${positive ? 'rgba(255,69,58,.3)' : 'rgba(52,209,183,.3)'}`
              }
            }),
            el('span', {
              text: a.probabilidad.toFixed(2),
              style: {
                marginLeft: 'auto', fontFamily: 'var(--sid-mono)', fontSize: '28px',
                fontWeight: '600', color: 'var(--sid-text-hi)'
              }
            })
          ]),
          el('div', {
            style: {
              position: 'relative', height: '16px', background: 'rgba(255,255,255,.06)',
              borderRadius: '8px', overflow: 'hidden'
            }
          }, [
            el('div', {
              style: {
                width: `${probPct}%`, height: '100%', borderRadius: '8px',
                background: `linear-gradient(90deg,${sev.color}99,${sev.color})`
              }
            })
          ]),
          el('div', { style: { position: 'relative', height: '22px', marginTop: '2px' } }, [
            el('div', {
              text: '0.0',
              style: { position: 'absolute', left: '0', fontFamily: 'var(--sid-mono)', fontSize: '10px', color: 'var(--sid-text-3)' }
            }),
            el('div', {
              style: { position: 'absolute', left: `${threshold * 100}%`, transform: 'translateX(-50%)', textAlign: 'center' }
            }, [
              el('div', { style: { width: '1px', height: '8px', background: 'var(--sid-teal)', margin: '0 auto' } }),
              el('div', {
                text: `umbral óptimo ${threshold}`,
                style: {
                  fontFamily: 'var(--sid-mono)', fontSize: '10px', color: 'var(--sid-teal)',
                  whiteSpace: 'nowrap', marginTop: '2px'
                }
              })
            ]),
            el('div', {
              text: '1.0',
              style: { position: 'absolute', right: '0', fontFamily: 'var(--sid-mono)', fontSize: '10px', color: 'var(--sid-text-3)' }
            })
          ])
        ]),

        // --- metadatos ---
        el(
          'div',
          { style: { display: 'grid', gridTemplateColumns: 'repeat(3,1fr)', gap: '12px', marginTop: '14px' } },
          [
            ['Plataforma', a.plataforma],
            ['Fecha de captura', dateText(a.timestamp)],
            ['Coordenadas', coordText(a.lat, a.lon)],
            ['Altitud', `${a.altitud_msnm.toLocaleString('es-PE')} msnm`],
            ['NDVI (post-evento)', a.ndvi.toFixed(2)],
            ['Temp. superficial', `${a.temperatura_c} °C`],
            ['Confianza de la detección', a.confianza],
            ['Momento del día', a.daynight === 'D' ? 'Día' : 'Noche'],
            ['Potencia radiativa', `${a.frp} MW`]
          ].map(([label, value]) =>
            el('div.sid-meta', [
              el('div.sid-meta__label', { text: label }),
              el('div.sid-meta__value', { text: String(value) })
            ])
          )
        ),

        // --- acciones ---
        el('div', { style: { display: 'flex', gap: '11px', marginTop: '18px' } }, [
          el('button.sid-btn.sid-btn--teal', { type: 'button', disabled: true, title: 'El API todavía no expone este flujo.' }, [
            el('span', { html: `<svg width="15" height="15" viewBox="0 0 16 16" fill="none" stroke="#5fe0ca" stroke-width="1.8"><path d="M3 8.5 6.5 12 13 4"/></svg>` }),
            'Confirmar incendio'
          ]),
          el('button.sid-btn', { type: 'button', disabled: true, title: 'El API todavía no expone este flujo.', text: 'Descartar falso positivo' }),
          el('button.sid-btn.sid-btn--red', { type: 'button', disabled: true, title: 'El API todavía no expone este flujo.', style: { marginLeft: 'auto' } }, [
            el('span', { html: `<svg width="15" height="15" viewBox="0 0 16 16" fill="none" stroke="#ff8272" stroke-width="1.8"><path d="M8 1.5 15 14H1L8 1.5Z"/><path d="M8 6.5v3.5M8 12h.01"/></svg>` }),
            'Escalar a despacho'
          ])
        ])
      );
    })
    .catch((e) => {
      clear(root);
      root.appendChild(ErrorState('No se pudo cargar el foco', e.message));
    });

  return root;
}
