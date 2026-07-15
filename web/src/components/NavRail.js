/** Riel de navegación lateral. 4 secciones + firma del proyecto. */

import { el } from '../services/format.js';
import { navigate, activeSection, onRouteChange } from '../router.js';

const ICON_COLOR = { on: '#ff8a3d', off: '#6b7480' };

const icons = {
  panel: (c) => `<svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true">
    <rect x="1" y="1" width="7" height="7" rx="1.5" fill="${c}"/><rect x="10" y="1" width="7" height="7" rx="1.5" fill="${c}"/>
    <rect x="1" y="10" width="7" height="7" rx="1.5" fill="${c}"/><rect x="10" y="10" width="7" height="7" rx="1.5" fill="${c}"/></svg>`,
  deteccion: (c) => `<svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true">
    <rect x="1" y="2.5" width="16" height="13" rx="2" fill="none" stroke="${c}" stroke-width="1.5"/>
    <line x1="9" y1="2.5" x2="9" y2="15.5" stroke="${c}" stroke-width="1.5"/></svg>`,
  clasificador: (c) => `<svg width="18" height="18" viewBox="0 0 18 18" fill="none" stroke="${c}" stroke-width="1.5" stroke-linecap="round" aria-hidden="true">
    <path d="M2 6V3.5A1.5 1.5 0 0 1 3.5 2H6"/><path d="M16 6V3.5A1.5 1.5 0 0 0 14.5 2H12"/>
    <path d="M2 12v2.5A1.5 1.5 0 0 0 3.5 16H6"/><path d="M16 12v2.5A1.5 1.5 0 0 1 14.5 16H12"/>
    <circle cx="9" cy="9" r="2.3" fill="${c}" stroke="none"/></svg>`,
  metricas: (c) => `<svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true">
    <rect x="2" y="9.5" width="3.4" height="6.5" rx="1" fill="${c}"/><rect x="7.3" y="5" width="3.4" height="11" rx="1" fill="${c}"/>
    <rect x="12.6" y="2" width="3.4" height="14" rx="1" fill="${c}"/></svg>`
};

const ITEMS = [
  { key: 'panel', label: 'Panel', path: '/panel' },
  { key: 'deteccion', label: 'Detección', path: '/deteccion' },
  { key: 'clasificador', label: 'Clasificador', path: '/clasificador' },
  { key: 'metricas', label: 'Métricas', path: '/metricas' }
];

export function NavRail() {
  const buttons = ITEMS.map((it) => {
    const icon = el('span');
    const btn = el(
      'button.sid-rail__btn',
      {
        type: 'button',
        title: it.label,
        'aria-label': it.label,
        onclick: () => navigate(it.path)
      },
      [icon, el('span', { text: it.label })]
    );
    btn._paint = (active) => {
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-current', active ? 'page' : 'false');
      icon.innerHTML = icons[it.key](active ? ICON_COLOR.on : ICON_COLOR.off);
    };
    btn._key = it.key;
    return btn;
  });

  const paint = (section) => buttons.forEach((b) => b._paint(b._key === section));
  paint(activeSection());
  onRouteChange(paint);

  return el('aside.sid-rail', { role: 'navigation', 'aria-label': 'Secciones' }, [
    ...buttons,
    el('div.sid-rail__foot', { text: 'UTP · v2.4.1' })
  ]);
}
