/**
 * SIDIF-Andes — punto de entrada.
 *
 * Monta el chrome (riel + barra superior) una sola vez y deja que el router
 * cambie la pantalla dentro del outlet.
 */

import '@fontsource/ibm-plex-sans/400.css';
import '@fontsource/ibm-plex-sans/500.css';
import '@fontsource/ibm-plex-sans/600.css';
import '@fontsource/ibm-plex-sans/700.css';
import '@fontsource/ibm-plex-mono/400.css';
import '@fontsource/ibm-plex-mono/500.css';
import '@fontsource/ibm-plex-mono/600.css';
import './styles/tokens.css';

import { el, clear, int } from './services/format.js';
import { getAlerts, getAlertsStats, getMetrics, getMetricsBenchmark, getHealth } from './services/api.js';
import { route, start, navigate } from './router.js';
import { NavRail } from './components/NavRail.js';
import { TopBar } from './components/TopBar.js';
import { KpiCard, KpiSkeleton } from './components/KpiCard.js';
import { MapView } from './components/MapView.js';
import { AlertList } from './components/AlertList.js';
import { AlertDetail } from './components/AlertDetail.js';
import { Classifier } from './components/Classifier.js';
import { MetricsPanel } from './components/MetricsPanel.js';
import { ErrorState } from './components/States.js';

// ============================================================ pantalla Panel

function PanelScreen() {
  const kpis = el('div.sid-kpis', [KpiSkeleton(), KpiSkeleton(), KpiSkeleton(), KpiSkeleton()]);
  const body = el('div.sid-body');
  const root = el('div', { style: { flex: '1', minHeight: '0', display: 'flex', flexDirection: 'column' } }, [kpis, body]);

  let map = null;

  Promise.all([
    getAlerts(),
    getAlertsStats(),
    getMetrics().catch(() => null),
    getMetricsBenchmark().catch(() => null),
    getHealth().catch(() => null)
  ])
    .then(([data, stats, metrics, bench, health]) => {
      // --- KPIs: todos derivados del API, ninguno inventado ---------------
      const frpTotal = stats.regiones.reduce((s, r) => s + r.frp_total, 0);
      const refPlatform = bench?.plataformas?.find((p) => p.plataforma === bench.plataforma_referencia);
      const cards = [
        KpiCard({
          label: 'Focos activos',
          value: String(data.total),
          unit: 'focos',
          delta: `${data.criticas} críticas · ${stats.regiones.length} regiones`,
          accent: '#ff7a1a',
          deltaColor: '#ff9a5a',
          title: data.fuente
        }),
        KpiCard({
          label: 'Potencia radiativa total',
          value: int(Math.round(frpTotal)),
          unit: 'MW',
          delta: `máx ${int(Math.max(...stats.regiones.map((r) => r.frp_maximo)))} MW en un foco`,
          accent: '#f5a524',
          deltaColor: '#f5b048',
          title: 'Suma del FRP de los focos de la última pasada.'
        }),
        metrics
          ? KpiCard({
              label: 'Precisión del modelo',
              value: (metrics.ensemble.accuracy * 100).toFixed(2),
              unit: '%',
              delta: `F1-Score ${metrics.ensemble.f1_score}`,
              accent: '#34d1b7',
              deltaColor: '#34d1b7',
              title: `${metrics.fuente} · ensemble`
            })
          : KpiCard({ label: 'Precisión del modelo', value: '—', delta: 'métricas no disponibles', accent: '#626a74' }),
        refPlatform
          ? KpiCard({
              label: 'Latencia de inferencia',
              value: String(refPlatform.ms_por_imagen),
              unit: 'ms / parche',
              delta: `${bench.plataforma_referencia} · ${refPlatform.throughput_img_s} img/s`,
              accent: '#34d1b7',
              deltaColor: '#8a929c',
              title: 'Latencia de referencia del benchmark.'
            })
          : KpiCard({ label: 'Latencia de inferencia', value: '—', delta: 'benchmark no disponible', accent: '#626a74' })
      ];
      clear(kpis);
      cards.forEach((c) => kpis.appendChild(c));

      // --- mapa + alertas -------------------------------------------------
      map = MapView({
        alerts: data.alerts,
        onSelect: (id) => navigate(`/deteccion/${id}`)
      });
      body.append(
        map.el,
        AlertList({
          alerts: data.alerts,
          lastPass: data.last_pass,
          threshold: health?.threshold,
          onSelect: (id) => navigate(`/deteccion/${id}`)
        })
      );
      map.resize();
    })
    .catch((e) => {
      clear(kpis);
      clear(body);
      body.appendChild(ErrorState('No se pudo cargar el panel', e.message));
    });

  return {
    el: root,
    destroy: () => map?.destroy()
  };
}

// ==================================================================== arranque

const app = document.getElementById('app');
const outlet = el('div.sid-screens');

app.appendChild(
  el('div.sid-app', [NavRail(), el('div.sid-main', [TopBar(), outlet])])
);

route('/panel', PanelScreen);
route('/deteccion', () => AlertDetail({}));
route('/deteccion/:id', ({ id }) => AlertDetail({ id }));
route('/clasificador', Classifier);
route('/metricas', MetricsPanel);

start(outlet);
