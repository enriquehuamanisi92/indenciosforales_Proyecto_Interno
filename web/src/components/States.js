/** Estados compartidos: carga y error. El error siempre dice qué pasó. */

import { el } from '../services/format.js';

export function LoadingState(text = 'Cargando…') {
  return el('div.sid-empty', [
    el('div.sid-skeleton', { style: { width: '150px', height: '10px' } }),
    el('div.sid-empty__d', { text })
  ]);
}

/**
 * @param {string} title  qué falló, en una frase
 * @param {string} detail el mensaje del ApiError, tal cual
 */
export function ErrorState(title, detail) {
  return el('div.sid-error', [
    el('div.sid-error__icon', { text: '!' }),
    el('div.sid-error__t', { text: title }),
    el('div.sid-error__d', { text: detail }),
    el('button.sid-btn', {
      type: 'button',
      text: 'Reintentar',
      onclick: () => window.location.reload()
    })
  ]);
}
