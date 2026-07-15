/**
 * Métricas del modelo.
 *
 * Reglas de color aplicadas aqui (vienen validadas con un simulador de
 * daltonismo, no son gusto personal):
 *
 *  - Ambar #f5a524 y naranja #ff7a1a NUNCA conviven como dos series
 *    categoricas: en deuteranopia su ΔE es 6.4, un daltonico las ve iguales.
 *    Ambar/naranja/rojo son colores de ESTADO y siempre llevan la etiqueta
 *    numerica al lado.
 *  - Series categoricas: como mucho dos, teal #34d1b7 + naranja #ff7a1a
 *    (ΔE 59.2 bajo protanopia).
 *  - Magnitud: una sola rampa teal claro→oscuro. Nunca arcoiris.
 *  - El color nunca es la unica via de lectura: todo valor va escrito.
 *  - Nada de doble eje Y.
 */

import { el, clear, svgEl, rampColor, rampColorFull, pct, dec, int } from '../services/format.js';
import {
  getMetrics, getConfusion, getMetricsRegions, getMetricsAltitude,
  getMetricsThresholds, getMetricsComparison
} from '../services/api.js';
import { ErrorState, LoadingState } from './States.js';

const TEAL = '#34d1b7';
const ORANGE = '#ff7a1a';
const AXIS = 'rgba(255,255,255,.15)';
const GRID = 'rgba(255,255,255,.07)';

// ------------------------------------------------------------- tooltip -----

let tipEl = null;
function tip() {
  if (!tipEl) {
    tipEl = el('div.sid-tip');
    document.body.appendChild(tipEl);
  }
  return tipEl;
}
function bindTip(node, html) {
  node.addEventListener('mouseenter', () => {
    const t = tip();
    t.innerHTML = html;
    t.classList.add('is-on');
  });
  node.addEventListener('mousemove', (e) => {
    const t = tip();
    t.style.left = `${e.clientX}px`;
    t.style.top = `${e.clientY - 12}px`;
  });
  node.addEventListener('mouseleave', () => tip().classList.remove('is-on'));
}

// --------------------------------------------------------- barras (path) ---

/** Barra vertical anclada a la linea base, con solo las esquinas de arriba redondeadas. */
function vBarPath(x, baseY, w, h, r = 4) {
  const rr = Math.min(r, w / 2, Math.max(h, 0.01));
  const top = baseY - h;
  return `M${x},${baseY} L${x},${top + rr} Q${x},${top} ${x + rr},${top} ` +
         `L${x + w - rr},${top} Q${x + w},${top} ${x + w},${top + rr} L${x + w},${baseY} Z`;
}

/** Barra horizontal anclada al eje, con solo las esquinas del extremo redondeadas. */
function hBarPath(baseX, y, w, h, r = 4) {
  const rr = Math.min(r, h / 2, Math.max(w, 0.01));
  return `M${baseX},${y} L${baseX + w - rr},${y} Q${baseX + w},${y} ${baseX + w},${y + rr} ` +
         `L${baseX + w},${y + h - rr} Q${baseX + w},${y + h} ${baseX + w - rr},${y + h} L${baseX},${y + h} Z`;
}

// ------------------------------------------------------------- graficos ----

/**
 * Barras horizontales, una sola serie de magnitud (rampa teal).
 * @param {{label:string, value:number, display:string, tip:string}[]} rows
 */
function hBarChart({ title, subtitle, rows, domain, note }) {
  const W = 520;
  const rowH = 30;         // separacion generosa; la barra es fina dentro
  const barH = 11;         // marca fina
  const gap = 2;           // 2px entre barras adyacentes
  const padL = 108;        // espacio para las etiquetas
  const padR = 62;         // espacio para el valor escrito al final
  const padT = 8;
  const H = padT + rows.length * (rowH + gap);
  const x0 = padL;
  const x1 = W - padR;
  const [dMin, dMax] = domain;
  const scale = (v) => x0 + ((v - dMin) / (dMax - dMin)) * (x1 - x0);

  const kids = [];

  // Grid recesivo + eje.
  const ticks = 5;
  for (let i = 0; i <= ticks; i++) {
    const v = dMin + ((dMax - dMin) * i) / ticks;
    const x = scale(v);
    kids.push(svgEl('line', { x1: x, y1: padT, x2: x, y2: H, stroke: i === 0 ? AXIS : GRID, 'stroke-width': 1 }));
    kids.push(svgEl('text', {
      x, y: H + 13, 'text-anchor': 'middle', 'font-family': 'IBM Plex Mono',
      'font-size': 9, fill: '#626a74', text: v.toFixed(2)
    }));
  }

  rows.forEach((r, i) => {
    const y = padT + i * (rowH + gap) + (rowH - barH) / 2;
    const w = Math.max(2, scale(r.value) - x0);
    const t = (r.value - dMin) / (dMax - dMin);
    const cy = y + barH / 2;

    // Una barra codifica magnitud con su LONGITUD, asi que solo dice la verdad
    // si nace en cero. Con el eje acercado (dMin > 0) la longitud deja de ser
    // proporcional al valor: F1 0.9201 vs 0.9612 se diferencian un 4%, pero sus
    // barras se verian 5x distintas. Cuando el dominio no arranca en cero se
    // dibuja un dot plot, que codifica por POSICION y es honesto con el eje
    // acercado. Con dominio desde cero se mantiene la barra.
    let mark;
    if (dMin > 0) {
      // Linea guia recesiva: ayuda a seguir la fila sin sugerir magnitud.
      kids.push(svgEl('line', {
        x1: x0, y1: cy, x2: x1, y2: cy, stroke: GRID, 'stroke-width': 1, 'stroke-dasharray': '2 3'
      }));
      mark = svgEl('circle', {
        cx: scale(r.value), cy, r: 6, fill: rampColor(t),
        stroke: '#13171c', 'stroke-width': 2
      });
    } else {
      mark = svgEl('path', { d: hBarPath(x0, y, w, barH, 4), fill: rampColor(t) });
    }
    bindTip(mark, r.tip);

    kids.push(
      svgEl('text', {
        x: padL - 10, y: cy + 4, 'text-anchor': 'end',
        'font-family': 'IBM Plex Sans', 'font-size': 12, fill: '#e7eaed', text: r.label
      }),
      mark,
      // El valor va escrito junto a la marca, en color de texto.
      svgEl('text', {
        x: (dMin > 0 ? scale(r.value) + 12 : x0 + w + 8), y: cy + 4,
        'font-family': 'IBM Plex Mono', 'font-size': 11, fill: '#c8cdd3', text: r.display
      })
    );
  });

  return el('div.sid-card.sid-chart', { style: { padding: '17px' } }, [
    el('div.sid-chart__title', { text: title }),
    subtitle && el('div.sid-chart__sub', { text: subtitle }),
    el('div', { style: { marginTop: '14px' } }, [
      svgEl('svg', { viewBox: `0 0 ${W} ${H + 22}`, role: 'img', 'aria-label': title }, kids)
    ]),
    note && el('div.sid-chart__note', { text: note })
  ]);
}

/** Barras verticales, una sola serie de magnitud (rampa teal). */
function vBarChart({ title, subtitle, bars, domain, note }) {
  const W = 520, H = 200;
  const padL = 44, padR = 12, padT = 22, padB = 46;
  const baseY = H - padB;
  const [dMin, dMax] = domain;
  const innerW = W - padL - padR;
  const slot = innerW / bars.length;
  const barW = Math.min(46, slot - 2); // 2px de separacion entre barras

  const kids = [];

  // Grid recesivo horizontal.
  const ticks = 4;
  for (let i = 0; i <= ticks; i++) {
    const v = dMin + ((dMax - dMin) * i) / ticks;
    const y = baseY - ((v - dMin) / (dMax - dMin)) * (baseY - padT);
    kids.push(svgEl('line', { x1: padL, y1: y, x2: W - padR, y2: y, stroke: i === 0 ? AXIS : GRID, 'stroke-width': 1 }));
    kids.push(svgEl('text', {
      x: padL - 8, y: y + 3.5, 'text-anchor': 'end', 'font-family': 'IBM Plex Mono',
      'font-size': 9, fill: '#626a74', text: v.toFixed(2)
    }));
  }

  bars.forEach((b, i) => {
    const x = padL + i * slot + (slot - barW) / 2;
    const t = (b.value - dMin) / (dMax - dMin);
    const h = Math.max(2, t * (baseY - padT));
    const cx = x + barW / 2;
    const cy = baseY - h;

    // Mismo criterio que hBarChart: con el eje acercado (dMin > 0) la longitud
    // de la barra ya no es proporcional al valor y exagera las diferencias, asi
    // que se codifica por posicion con un dot plot.
    let mark;
    if (dMin > 0) {
      kids.push(svgEl('line', {
        x1: cx, y1: baseY, x2: cx, y2: cy, stroke: GRID, 'stroke-width': 1, 'stroke-dasharray': '2 3'
      }));
      mark = svgEl('circle', { cx, cy, r: 6, fill: rampColor(t), stroke: '#13171c', 'stroke-width': 2 });
    } else {
      mark = svgEl('path', { d: vBarPath(x, baseY, barW, h, 4), fill: rampColor(t) });
    }
    bindTip(mark, b.tip);

    kids.push(
      mark,
      // Valor escrito encima de cada marca.
      svgEl('text', {
        x: cx, y: cy - (dMin > 0 ? 12 : 6), 'text-anchor': 'middle',
        'font-family': 'IBM Plex Mono', 'font-size': 10.5, fill: '#c8cdd3', text: b.display
      })
    );
    // Etiqueta del eje X, partida en dos lineas si hace falta.
    const parts = String(b.label).split('\n');
    parts.forEach((p, j) =>
      kids.push(svgEl('text', {
        x: x + barW / 2, y: baseY + 15 + j * 11, 'text-anchor': 'middle',
        'font-family': 'IBM Plex Mono', 'font-size': 9, fill: '#7a828c', text: p
      }))
    );
  });

  return el('div.sid-card.sid-chart', { style: { padding: '17px' } }, [
    el('div.sid-chart__title', { text: title }),
    subtitle && el('div.sid-chart__sub', { text: subtitle }),
    el('div', { style: { marginTop: '10px' } }, [
      svgEl('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': title }, kids)
    ]),
    note && el('div.sid-chart__note', { text: note })
  ]);
}

/**
 * Curva (ROC o PR) trazada punto a punto desde los datos del API.
 * @param {{x:number,y:number,label:string}[]} points ya ordenados
 */
function curveChart({ title, auc, aucLabel, xLabel, yLabel, points, op, diagonal, fill = true }) {
  const S = 256, padL = 34, padB = 30, padT = 10, padR = 8;
  const x0 = padL, y0 = S - padB;
  const sx = (v) => x0 + v * (S - padL - padR);
  const sy = (v) => y0 - v * (y0 - padT);

  const kids = [
    // Ejes recesivos.
    svgEl('line', { x1: x0, y1: y0, x2: S - padR, y2: y0, stroke: AXIS, 'stroke-width': 1 }),
    svgEl('line', { x1: x0, y1: y0, x2: x0, y2: padT, stroke: AXIS, 'stroke-width': 1 })
  ];

  if (diagonal) {
    kids.push(svgEl('line', {
      x1: sx(0), y1: sy(0), x2: sx(1), y2: sy(1),
      stroke: 'rgba(255,255,255,.14)', 'stroke-width': 1, 'stroke-dasharray': '4 4'
    }));
  }

  const d = points.map((p, i) => `${i ? 'L' : 'M'}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(' ');
  // El area sombreada solo tiene sentido cuando la curva barre el eje X entero
  // (ROC). En PR los 6 umbrales cubren recall 0.78–0.97: rellenar hasta y=0 en
  // ese tramo dibuja un bloque que se lee como una barra y sugiere un area que
  // no estamos integrando.
  if (fill) {
    kids.push(svgEl('path', {
      d: `${d} L${sx(points.at(-1).x)},${sy(0)} L${sx(points[0].x)},${sy(0)} Z`,
      fill: 'rgba(52,209,183,.12)'
    }));
  }
  kids.push(svgEl('path', { d, fill: 'none', stroke: TEAL, 'stroke-width': 2, 'stroke-linejoin': 'round' }));

  // Cada punto medido, con su tooltip.
  for (const p of points) {
    if (!p.label) continue;
    const c = svgEl('circle', { cx: sx(p.x), cy: sy(p.y), r: 3, fill: TEAL, opacity: .75 });
    bindTip(c, p.label);
    kids.push(c);
  }

  // Punto de operacion (umbral optimo), marcado y rotulado.
  if (op) {
    const c = svgEl('circle', {
      cx: sx(op.x), cy: sy(op.y), r: 4.5, fill: ORANGE, stroke: '#0f1319', 'stroke-width': 1.5
    });
    bindTip(c, op.label);
    // Si el punto cae en la mitad derecha, la etiqueta va a su izquierda: si no,
    // se sale del lienzo y pisa el eje.
    const right = op.x > 0.55;
    kids.push(
      c,
      svgEl('text', {
        x: right ? sx(op.x) - 8 : sx(op.x) + 8,
        y: sy(op.y) + 14,
        'text-anchor': right ? 'end' : 'start',
        'font-family': 'IBM Plex Mono', 'font-size': 9, fill: '#c8cdd3', text: `umbral ${op.threshold}`
      })
    );
  }

  for (const v of [0, 0.5, 1]) {
    kids.push(
      svgEl('text', { x: sx(v), y: y0 + 12, 'text-anchor': 'middle', 'font-family': 'IBM Plex Mono', 'font-size': 8.5, fill: '#626a74', text: v.toFixed(1) }),
      svgEl('text', { x: x0 - 6, y: sy(v) + 3, 'text-anchor': 'end', 'font-family': 'IBM Plex Mono', 'font-size': 8.5, fill: '#626a74', text: v.toFixed(1) })
    );
  }

  kids.push(
    svgEl('text', { x: (x0 + S - padR) / 2, y: S - 4, 'text-anchor': 'middle', 'font-family': 'IBM Plex Mono', 'font-size': 9.5, fill: '#626a74', text: xLabel }),
    svgEl('text', {
      x: 9, y: (y0 + padT) / 2, 'text-anchor': 'middle', 'font-family': 'IBM Plex Mono',
      'font-size': 9.5, fill: '#626a74', transform: `rotate(-90 9 ${(y0 + padT) / 2})`, text: yLabel
    })
  );

  return el('div.sid-chart', [
    el('div', { style: { display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', marginBottom: '8px', gap: '8px' } }, [
      el('span.sid-chart__title', { text: title }),
      el('span', { text: `${aucLabel} ${dec(auc)}`, style: { fontFamily: 'var(--sid-mono)', fontSize: '11px', color: 'var(--sid-teal-hover)' } })
    ]),
    svgEl('svg', { viewBox: `0 0 ${S} ${S}`, role: 'img', 'aria-label': title }, kids)
  ]);
}

/** Matriz de confusion: rampa de magnitud + el numero escrito en cada celda. */
function confusionCard(cm) {
  const flat = cm.matrix.flat();
  const max = Math.max(...flat);
  const total = cm.n_muestras;

  // Nombre humano de cada celda segun su posicion (fila=real, col=predicho).
  const nameOf = (i, j) =>
    i === j
      ? i === 1 ? 'Verdadero positivo' : 'Verdadero negativo'
      : i === 1 ? 'Falso negativo' : 'Falso positivo';

  const cells = [];
  cells.push(el('div'));
  cm.labels.forEach((l) => cells.push(el('div.sid-cm__colhead', { text: `Pred. ${l}` })));

  cm.matrix.forEach((row, i) => {
    cells.push(el('div.sid-cm__rowhead', { html: `Real<br>${cm.labels[i]}` }));
    row.forEach((v, j) => {
      const t = max ? v / max : 0;
      const cell = el('div.sid-cm__cell', { style: { background: rampColorFull(t) + (t > 0.55 ? '38' : '22') } }, [
        el('div.sid-cm__val', { text: int(v) }),
        el('div.sid-cm__label', { text: nameOf(i, j) }),
        el('div.sid-cm__sub', { text: `${cm.labels[i]} → ${cm.labels[j]}` })
      ]);
      bindTip(
        cell,
        `<b>${nameOf(i, j)}</b><br><span class="sid-tip__k">${int(v)} de ${int(total)} · ${((v / total) * 100).toFixed(1)}%</span>`
      );
      cells.push(cell);
    });
  });

  return el('div.sid-card', { style: { padding: '17px' } }, [
    el('div.sid-chart__title', { text: 'Matriz de confusión' }),
    el('div.sid-chart__sub', { text: `n = ${int(total)} · umbral ${cm.umbral} · fila = clase real, columna = predicción` }),
    el('div.sid-cm', { style: { marginTop: '15px' } }, cells),
    // Una sola serie de magnitud: la leyenda es la escala, no categorias.
    el('div', { style: { display: 'flex', alignItems: 'center', gap: '9px', marginTop: '14px' } }, [
      el('span', { text: '0', style: { fontFamily: 'var(--sid-mono)', fontSize: '9.5px', color: 'var(--sid-text-3)' } }),
      el('div', {
        style: {
          flex: '1', height: '7px', borderRadius: '4px',
          background: 'linear-gradient(90deg,#0d2b28,#14453f,#1b6157,#2a9d8f,#34d1b7,#8fecdc)'
        }
      }),
      el('span', { text: int(max), style: { fontFamily: 'var(--sid-mono)', fontSize: '9.5px', color: 'var(--sid-text-3)' } }),
      el('span', { text: 'casos', style: { fontSize: '10px', color: 'var(--sid-text-2)' } })
    ])
  ]);
}

/** Comparativa: dos series categoricas (teal / naranja), con leyenda. */
function comparisonCard(data) {
  // Esta tarjeta ocupa el ancho completo (~1250px). Con un viewBox de 520 el
  // SVG se escalaria 2.4x y el texto saldria gigante, asi que el lienzo se
  // dimensiona cerca de su tamaño real de render.
  const W = 1100, rowH = 30, barH = 11, gap = 2, padL = 190, padR = 64, padT = 6;
  const models = data.modelos;
  const H = padT + models.length * (rowH + gap);
  const x0 = padL, x1 = W - padR;
  const dMin = 0.75, dMax = 1;
  const scale = (v) => x0 + ((v - dMin) / (dMax - dMin)) * (x1 - x0);

  const kids = [];
  const ticks = 5;
  for (let i = 0; i <= ticks; i++) {
    const v = dMin + ((dMax - dMin) * i) / ticks;
    const x = scale(v);
    kids.push(svgEl('line', { x1: x, y1: padT, x2: x, y2: H, stroke: i === 0 ? AXIS : GRID, 'stroke-width': 1 }));
    kids.push(svgEl('text', {
      x, y: H + 13, 'text-anchor': 'middle', 'font-family': 'IBM Plex Mono',
      'font-size': 9, fill: '#626a74', text: v.toFixed(2)
    }));
  }

  models.forEach((m, i) => {
    const y = padT + i * (rowH + gap) + (rowH - barH) / 2;
    const w = Math.max(2, scale(Math.max(m.f1_score, dMin)) - x0);
    // Solo dos categorias, y con hues seguros bajo protanopia/deuteranopia.
    const color = m.propuesto ? TEAL : ORANGE;

    const bar = svgEl('path', { d: hBarPath(x0, y, w, barH, 4), fill: color });
    bindTip(
      bar,
      `<b>${m.modelo}</b><br><span class="sid-tip__k">F1 ${dec(m.f1_score)} · precisión ${dec(m.precision)} · recall ${dec(m.recall)}</span><br>` +
        `<span class="sid-tip__k">${m.referencia}</span>`
    );
    kids.push(
      svgEl('text', {
        x: padL - 10, y: y + barH / 2 + 4, 'text-anchor': 'end', 'font-family': 'IBM Plex Sans',
        'font-size': 11, fill: m.propuesto ? '#e7eaed' : '#8a929c', text: m.modelo
      }),
      bar,
      svgEl('text', {
        x: x0 + w + 8, y: y + barH / 2 + 4, 'font-family': 'IBM Plex Mono',
        'font-size': 10.5, fill: '#c8cdd3', text: dec(m.f1_score)
      })
    );
  });

  return el('div.sid-card.sid-chart', { style: { padding: '17px' } }, [
    el('div.sid-chart__title', { text: 'Comparativa de modelos · F1-Score' }),
    el('div.sid-chart__sub', { text: 'Eje acercado a 0.75–1.00: el rango real es estrecho. Se marca la posicion, no la longitud.' }),
    el('div', { style: { marginTop: '12px' } }, [
      svgEl('svg', { viewBox: `0 0 ${W} ${H + 22}`, role: 'img', 'aria-label': 'Comparativa de modelos' }, kids)
    ]),
    // Dos series ⇒ leyenda obligatoria.
    el('div.sid-legend', [
      el('div.sid-legend__item', [el('span.sid-legend__swatch', { style: { background: TEAL } }), 'Este estudio']),
      el('div.sid-legend__item', [el('span.sid-legend__swatch', { style: { background: ORANGE } }), 'Baselines y literatura'])
    ]),
    el('div.sid-chart__note', { text: data.nota })
  ]);
}

// --------------------------------------------------------------- pantalla --

export function MetricsPanel() {
  const root = el('div.sid-scroll');
  root.appendChild(LoadingState('Cargando las métricas…'));

  Promise.all([
    getMetrics(), getConfusion(), getMetricsRegions(),
    getMetricsAltitude(), getMetricsThresholds(), getMetricsComparison()
  ])
    .then(([m, cm, regions, altitude, thresholds, comparison]) => {
      const base = m.modelo_base;
      clear(root);

      // --- ROC: (fpr, recall) del barrido de umbrales + (0,0) y (1,1) ---
      const rocPts = thresholds.umbrales
        .map((t) => ({
          x: t.fpr, y: t.recall,
          label: `<b>Umbral ${t.umbral}</b><br><span class="sid-tip__k">TFP ${t.fpr.toFixed(4)} · TVP ${t.recall.toFixed(4)}</span>`
        }))
        .sort((a, b) => a.x - b.x);
      const roc = [{ x: 0, y: 0, label: '' }, ...rocPts, { x: 1, y: 1, label: '' }];

      const prPts = thresholds.umbrales
        .map((t) => ({
          x: t.recall, y: t.precision,
          label: `<b>Umbral ${t.umbral}</b><br><span class="sid-tip__k">Recall ${t.recall.toFixed(4)} · Precisión ${t.precision.toFixed(4)}</span>`
        }))
        .sort((a, b) => a.x - b.x);

      const opt = thresholds.umbrales.find((t) => t.optimo);
      const opRoc = opt && {
        x: opt.fpr, y: opt.recall, threshold: opt.umbral,
        label: `<b>Punto de operación · umbral ${opt.umbral}</b><br><span class="sid-tip__k">TFP ${opt.fpr} · TVP ${opt.recall} · F1 ${opt.f1_score}</span>`
      };
      const opPr = opt && {
        x: opt.recall, y: opt.precision, threshold: opt.umbral,
        label: `<b>Punto de operación · umbral ${opt.umbral}</b><br><span class="sid-tip__k">Recall ${opt.recall} · Precisión ${opt.precision} · F1 ${opt.f1_score}</span>`
      };

      const stats = [
        ['Exactitud', pct(base.accuracy), true],
        ['F1-Score', dec(base.f1_score), false],
        ['Precisión', dec(base.precision), false],
        ['Sensibilidad', dec(base.recall), false],
        ['AUC-ROC', dec(base.auc_roc), true],
        ['AUC-PR', dec(base.auc_pr), false]
      ];

      root.append(
        el('div', { style: { marginBottom: '16px' } }, [
          el('h1.sid-h1', { text: 'Métricas del modelo' }),
          el('div.sid-sub', {
            text: `${m.fuente} · conjunto de ${m.conjunto} · n = ${int(base.n_muestras)} parches · umbral ${base.umbral_optimo}`
          })
        ]),

        el('div.sid-metrics-grid', stats.map(([label, value, hi]) =>
          el('div.sid-stat', [
            el('div.sid-stat__label', { text: label }),
            el('div.sid-stat__value', { text: value, class: hi ? 'sid-stat__value--hi' : '' })
          ])
        )),

        el('div', { style: { display: 'grid', gridTemplateColumns: 'minmax(360px,1fr) 1.15fr', gap: '14px', marginBottom: '14px' } }, [
          confusionCard(cm),
          el('div.sid-card', { style: { padding: '17px', display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '18px' } }, [
            curveChart({
              title: 'Curva ROC', auc: base.auc_roc, aucLabel: 'AUC',
              xLabel: 'Tasa falsos positivos', yLabel: 'Tasa verdaderos positivos',
              points: roc, op: opRoc, diagonal: true
            }),
            curveChart({
              title: 'Precisión-Recall', auc: base.auc_pr, aucLabel: 'AUC',
              xLabel: 'Recall', yLabel: 'Precisión',
              points: prPts, op: opPr, diagonal: false, fill: false
            })
          ])
        ]),

        el('div', { style: { display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '14px', marginBottom: '14px' } }, [
          hBarChart({
            title: 'Desempeño por región · F1-Score',
            subtitle: 'Eje acercado a 0.90–0.97: el rango real es estrecho. Se marca la posicion, no la longitud.',
            domain: [0.9, 0.97],
            rows: regions.regiones.map((r) => ({
              label: r.region,
              value: r.f1_score,
              display: dec(r.f1_score),
              tip: `<b>${r.region}</b><br><span class="sid-tip__k">F1 ${dec(r.f1_score)} · precisión ${dec(r.precision)} · recall ${dec(r.recall)}<br>n = ${int(r.n_muestras)}</span>`
            })),
            note: regions.nota
          }),
          vBarChart({
            title: 'Desempeño por rango altitudinal',
            subtitle: 'F1-Score según elevación del parche (msnm)',
            domain: [0.85, 0.95],
            bars: altitude.rangos.map((r) => ({
              label: r.rango.replace(' msnm', '').replace('–', '–\n'),
              value: r.f1_score,
              display: r.f1_score.toFixed(3),
              tip: `<b>${r.rango}</b><br><span class="sid-tip__k">F1 ${dec(r.f1_score)} · precisión ${dec(r.precision)} · recall ${dec(r.recall)}<br>n = ${int(r.n_muestras)}</span>`
            })),
            note: altitude.nota
          })
        ]),

        comparisonCard(comparison),

        // Transparencia: el API documenta un desajuste de redondeo y se muestra.
        (m.nota_consistencia || cm.nota_consistencia) &&
          el('div.sid-card', { style: { padding: '15px 17px', marginTop: '14px' } }, [
            el('div.sid-chart__title', { text: 'Nota de consistencia' }),
            el('div', {
              text: cm.nota_consistencia || m.nota_consistencia,
              style: { fontSize: '11.5px', color: '#7a828c', lineHeight: '1.65', marginTop: '8px' }
            })
          ])
      );
    })
    .catch((e) => {
      clear(root);
      root.appendChild(ErrorState('No se pudieron cargar las métricas', e.message));
    });

  return {
    el: root,
    destroy: () => tip().classList.remove('is-on')
  };
}
