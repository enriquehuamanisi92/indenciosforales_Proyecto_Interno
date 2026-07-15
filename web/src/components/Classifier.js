/**
 * Clasificador: sube un parche a POST /api/predict y pinta el resultado real.
 *
 * Las etapas del canal de procesamiento son las del prototipo, pero aqui no
 * son un teatro con setTimeout: avanzan con la peticion real (preproceso →
 * inferencia en vuelo → resultado recibido).
 */

import { el, clear } from '../services/format.js';
import { predict } from '../services/api.js';

const STAGES = [
  { label: 'Preprocesamiento', sub: 'Normalización · calibración radiométrica · recorte 256×256' },
  { label: 'Inferencia CNN', sub: 'Convolución profunda · 4.2 M parámetros' },
  { label: 'Post-procesamiento espacial', sub: 'Filtrado morfológico · agrupación espacial de focos' }
];

const COLOR = { done: '#34d1b7', active: '#ff7a1a', pending: '#3a424c' };
const LABEL = { done: 'Completado', active: 'Procesando…', pending: 'En espera' };

/** @param {number} stage indice activo; 3 = todas completas */
function stagesView(stage, failed = false) {
  return el(
    'div',
    { style: { display: 'flex', flexDirection: 'column', gap: '11px' } },
    STAGES.map((s, i) => {
      let state = 'pending';
      if (failed && i === stage) state = 'pending';
      else if (i < stage) state = 'done';
      else if (i === stage) state = 'active';
      const c = COLOR[state];

      return el('div.sid-stage', [
        el('div.sid-stage__num', {
          text: String(i + 1),
          style: {
            background: state === 'pending' ? 'transparent' : `${c}22`,
            border: `1.5px solid ${c}`,
            color: c
          }
        }),
        el('div', { style: { flex: '1', minWidth: '0' } }, [
          el('div', { style: { display: 'flex', alignItems: 'center', gap: '8px' } }, [
            el('span.sid-stage__label', { text: s.label }),
            el('span.sid-stage__status', { text: LABEL[state], style: { color: c } })
          ]),
          el('div.sid-stage__sub', { text: s.sub })
        ])
      ]);
    })
  );
}

export function Classifier() {
  let file = null;
  let busy = false;

  const preview = el('div.sid-drop__ph', {
    text: 'Arrastra una imagen 256×256 o haz clic para cargar'
  });
  const scan = el('div.sid-scan', { style: { display: 'none' } }, [el('div.sid-scan__line')]);
  const drop = el('div.sid-drop', { role: 'button', tabindex: '0' }, [preview, scan]);
  const input = el('input', { type: 'file', accept: 'image/*,.tif,.tiff', style: { display: 'none' } });

  const runBtn = el('button.sid-btn--fire', { type: 'button', disabled: true }, ['Ejecutar análisis']);
  const resetBtn = el('button.sid-btn', { type: 'button', text: 'Reiniciar' });
  const panel = el('div.sid-card', { style: { padding: '16px', minHeight: '360px' } });

  // --------------------------------------------------------------- panel --

  const idleView = () =>
    el('div', {
      style: {
        display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center',
        height: '100%', minHeight: '320px', gap: '14px', textAlign: 'center'
      }
    }, [
      el('div', {
        style: {
          width: '56px', height: '56px', borderRadius: '14px',
          border: '1.5px solid rgba(255,255,255,.12)', display: 'flex',
          alignItems: 'center', justifyContent: 'center'
        },
        html: `<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#5b636d" stroke-width="1.6" stroke-linecap="round">
          <path d="M3 8V5a2 2 0 0 1 2-2h3M21 8V5a2 2 0 0 0-2-2h-3M3 16v3a2 2 0 0 0 2 2h3M21 16v3a2 2 0 0 1-2 2h-3"/>
          <circle cx="12" cy="12" r="3"/></svg>`
      }),
      el('div', { text: 'Esperando parche satelital', style: { fontSize: '13.5px', color: '#c8cdd3', fontWeight: '500' } }),
      el('div', {
        text: 'Carga una imagen y ejecuta el análisis para ver la inferencia de la CNN y el veredicto.',
        style: { fontSize: '12px', color: '#7a828c', maxWidth: '280px', lineHeight: '1.55' }
      })
    ]);

  const busyView = (stage) =>
    el('div', [
      el('div.sid-card__title', { text: 'Canal de procesamiento', style: { marginBottom: '15px' } }),
      stagesView(stage)
    ]);

  function resultView(r) {
    const positive = r.label === 'incendio';
    const c = positive ? 'var(--sid-red)' : 'var(--sid-teal)';
    const pct = (r.probability * 100).toFixed(1);

    const facts = [
      ['Umbral aplicado', String(r.threshold)],
      ['Confianza', r.confidence],
      ['Inferencia', `${r.inference_ms.toFixed(1)} ms`],
      ['Modelo', r.model_version],
      ['Archivo', r.filename],
      // Transparencia: se dice de dónde salió la probabilidad.
      ['Procedencia', r.is_simulated ? 'Simulada' : 'Modelo entrenado']
    ];

    return el('div', [
      el('div.sid-card__title', { text: 'Canal de procesamiento', style: { marginBottom: '15px' } }),
      stagesView(3),
      el('div', {
        style: {
          marginTop: '15px', padding: '16px',
          background: positive ? 'rgba(255,69,58,.08)' : 'rgba(52,209,183,.08)',
          border: `1px solid ${positive ? 'rgba(255,69,58,.3)' : 'rgba(52,209,183,.3)'}`,
          borderRadius: '11px'
        }
      }, [
        el('div', { style: { display: 'flex', alignItems: 'center', gap: '11px' } }, [
          el('span', { style: { width: '9px', height: '9px', borderRadius: '50%', background: c, boxShadow: `0 0 12px ${c}`, flex: 'none' } }),
          el('span', {
            text: positive ? 'INCENDIO DETECTADO' : 'SIN INCENDIO',
            style: { fontSize: '15px', fontWeight: '700', letterSpacing: '.4px', color: positive ? 'var(--sid-red-light)' : 'var(--sid-teal-hover)' }
          }),
          el('span', {
            text: r.probability.toFixed(3),
            style: { marginLeft: 'auto', fontFamily: 'var(--sid-mono)', fontSize: '24px', fontWeight: '600', color: 'var(--sid-text-hi)' }
          })
        ]),
        el('div', {
          text: positive
            ? `Supera el umbral óptimo (${r.threshold}) · confianza ${r.confidence}.`
            : `No alcanza el umbral óptimo (${r.threshold}) · confianza ${r.confidence}.`,
          style: { fontSize: '11.5px', color: positive ? '#c39a92' : '#8fbfb4', marginTop: '8px' }
        }),
        el('div', { style: { height: '8px', background: 'rgba(255,255,255,.08)', borderRadius: '5px', overflow: 'hidden', marginTop: '12px' } }, [
          el('div', {
            style: {
              width: `${pct}%`, height: '100%', borderRadius: '5px',
              background: positive ? 'linear-gradient(90deg,#ff7a1a,#ff453a)' : 'linear-gradient(90deg,#2a9d8f,#34d1b7)'
            }
          })
        ]),
        el(
          'div',
          { style: { display: 'grid', gridTemplateColumns: 'repeat(3,1fr)', gap: '9px', marginTop: '15px' } },
          facts.map(([k, v]) =>
            el('div', { style: { background: 'rgba(0,0,0,.25)', borderRadius: '8px', padding: '10px 11px', minWidth: '0' } }, [
              el('div', { text: k, style: { fontSize: '9.5px', color: 'var(--sid-text-2)', textTransform: 'uppercase', letterSpacing: '.4px' } }),
              el('div', {
                text: String(v),
                title: String(v),
                style: {
                  fontFamily: 'var(--sid-mono)', fontSize: '13px', color: 'var(--sid-text)', marginTop: '5px',
                  overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap'
                }
              })
            ])
          )
        ),
        // El aviso de simulación tambien vive en el resultado, no solo arriba.
        r.is_simulated &&
          el('div.sid-chip--sim', {
            style: { marginTop: '13px', display: 'inline-flex' },
            text: 'Modo simulación · esta probabilidad no proviene de inferencia real',
            title: 'El API corre con USE_MOCK_MODEL=true.'
          }),
        r.warnings?.length &&
          el('ul', {
            style: { margin: '13px 0 0', paddingLeft: '18px', fontSize: '11px', color: 'var(--sid-amber)', lineHeight: '1.6' }
          }, r.warnings.map((w) => el('li', { text: w })))
      ])
    ]);
  }

  // --------------------------------------------------------------- flujo --

  const setPanel = (node) => { clear(panel); panel.appendChild(node); };
  setPanel(idleView());

  function setFile(f) {
    if (!f) return;
    file = f;
    runBtn.disabled = false;
    clear(preview);
    // Previsualizamos solo lo que el navegador sabe pintar; un GeoTIFF no.
    if (f.type.startsWith('image/') && !/tiff?$/i.test(f.type)) {
      const img = el('img', { alt: `Parche cargado: ${f.name}`, src: URL.createObjectURL(f) });
      img.onload = () => URL.revokeObjectURL(img.src);
      clear(drop);
      drop.append(img, scan);
    } else {
      preview.textContent = `${f.name} · sin previsualización (formato no renderizable por el navegador)`;
    }
  }

  drop.addEventListener('click', () => !busy && input.click());
  drop.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); if (!busy) input.click(); }
  });
  drop.addEventListener('dragover', (e) => { e.preventDefault(); drop.classList.add('is-over'); });
  drop.addEventListener('dragleave', () => drop.classList.remove('is-over'));
  drop.addEventListener('drop', (e) => {
    e.preventDefault();
    drop.classList.remove('is-over');
    setFile(e.dataTransfer.files?.[0]);
  });
  input.addEventListener('change', () => setFile(input.files?.[0]));

  runBtn.addEventListener('click', async () => {
    if (!file || busy) return;
    busy = true;
    runBtn.disabled = true;
    runBtn.replaceChildren(el('span.sid-spinner'), document.createTextNode('Analizando…'));
    scan.style.display = '';

    setPanel(busyView(0));
    // El preproceso es instantaneo del lado del cliente; el tiempo real se va
    // en la inferencia, asi que la etapa 1 es la que espera a la respuesta.
    setTimeout(() => busy && setPanel(busyView(1)), 120);

    try {
      const r = await predict(file);
      setPanel(resultView(r));
    } catch (e) {
      setPanel(
        el('div', [
          el('div.sid-card__title', { text: 'Canal de procesamiento', style: { marginBottom: '15px' } }),
          stagesView(1, true),
          el('div', {
            style: {
              marginTop: '15px', padding: '16px', background: 'rgba(255,69,58,.08)',
              border: '1px solid rgba(255,69,58,.3)', borderRadius: '11px'
            }
          }, [
            el('div', { text: 'No se pudo clasificar la imagen', style: { fontSize: '13px', fontWeight: '600', color: 'var(--sid-red-light)' } }),
            el('div', { text: e.message, style: { fontSize: '11.5px', color: '#c39a92', marginTop: '7px', lineHeight: '1.5' } })
          ])
        ])
      );
    } finally {
      busy = false;
      scan.style.display = 'none';
      runBtn.replaceChildren(document.createTextNode('Ejecutar análisis'));
      runBtn.disabled = !file;
    }
  });

  resetBtn.addEventListener('click', () => {
    file = null;
    busy = false;
    runBtn.disabled = true;
    scan.style.display = 'none';
    clear(drop);
    preview.textContent = 'Arrastra una imagen 256×256 o haz clic para cargar';
    drop.append(preview, scan);
    setPanel(idleView());
  });

  return el('div.sid-scroll', [
    el('div', { style: { marginBottom: '18px' } }, [
      el('h1.sid-h1', { text: 'Clasificador · demo interactiva' }),
      // No decimos "la red entrenada": con USE_MOCK_MODEL=true no hay red
      // entrenada detras, y el badge de modo simulacion lo declara a dos dedos
      // de aqui. La procedencia real de cada resultado la marca is_simulated.
      el('div.sid-sub', { text: 'Carga un parche satelital 256×256 y ejecuta la clasificacion.' })
    ]),
    el('div', { style: { display: 'grid', gridTemplateColumns: '1.05fr 1fr', gap: '14px', alignItems: 'start' } }, [
      el('div.sid-card', { style: { padding: '16px' } }, [
        el('div.sid-card__title', { text: 'Entrada · parche satelital', style: { marginBottom: '12px' } }),
        drop,
        input,
        el('div', { style: { display: 'flex', gap: '10px', marginTop: '14px' } }, [runBtn, resetBtn]),
        el('div', {
          // Limites reales del API: MAX_UPLOAD_BYTES y ALLOWED_EXTENSIONS de
          // api/services/preprocessing.py, y TARGET_RESOLUTION_M de src/config.py.
          // El prototipo decia 25 MB y 20 m/px; ninguno de los dos era cierto.
          text: 'GeoTIFF · JPEG · PNG · máx 50 MB · reproyectado a 30 m/px',
          style: { fontFamily: 'var(--sid-mono)', fontSize: '10px', color: 'var(--sid-text-3)', marginTop: '11px', textAlign: 'center' }
        })
      ]),
      panel
    ])
  ]);
}
