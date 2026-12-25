import './styles.css';
import type { AtomLegend } from '../renderers/AtomRenderer';
import { colormapCss } from '../utils/colormaps';

const escape = (s: string) => s.replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]!));

/** The interactive key and figure export share the same visible-layer model. */
export class LegendPanel {
  private panel: HTMLElement;
  private atomLegend: AtomLegend | null = null;
  private sceneLegend: AtomLegend[] = [];
  private onToggleCategory?: (id: number) => void;
  private onShowOnly?: (id: number | null) => void;

  constructor(container: HTMLElement) {
    const button = document.createElement('button');
    button.id = 'legend-info-btn'; button.className = 'legend-info-btn';
    button.title = 'Colour legend'; button.setAttribute('aria-label', 'Colour legend');
    button.innerHTML = '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><path d="M12 11v6 M12 7h.01"/></svg>';
    this.panel = document.createElement('div'); this.panel.id = 'legend-panel'; this.panel.className = 'legend-panel';
    button.onclick = () => this.panel.classList.toggle('visible');
    container.append(button, this.panel); this.updateContent();
  }

  setAtomLegend(legend: AtomLegend | null, onToggle?: (id: number) => void, onShowOnly?: (id: number | null) => void): void {
    this.atomLegend = legend; this.onToggleCategory = onToggle; this.onShowOnly = onShowOnly; this.updateContent();
  }
  setSceneLegend(legends: AtomLegend[]): void { this.sceneLegend = legends; this.updateContent(); }
  exportModel(): AtomLegend[] { return [...(this.atomLegend && this.atomLegend.kind !== 'uniform' ? [this.atomLegend] : []), ...this.sceneLegend]; }

  private updateContent(): void {
    const fmt = (v: number) => Number(v.toPrecision(4)).toString();
    this.panel.innerHTML = '<div class="legend-header"><span>Visible layers</span><button class="legend-close" aria-label="Close legend">&times;</button></div>' + this.exportModel().map(legend => {
      const lattice = legend === this.atomLegend;
      let body: string;
      if (legend.scalar) {
        const s = legend.scalar;
        body = `<div class="legend-gradient" style="background:${colormapCss(s.colormap)}"></div><div class="legend-gradient-labels"><span>${fmt(s.min)}</span><span>${fmt(s.max)} ${escape(s.unit)}</span></div>`;
      } else body = legend.entries.map(e => `<div class="legend-row${lattice ? ' legend-toggle' : ''}${e.hidden ? ' off' : ''}" ${lattice ? `data-category="${e.id}" title="Click to hide · double-click to isolate"` : ''}><span class="legend-swatch symbol-${e.symbol ?? 'circle'}" style="--swatch:${e.color};${e.symbol !== 'dashed' ? `background:${e.color}` : ''}"></span><span class="legend-label">${escape(e.label)}</span></div>`).join('');
      return `<div class="legend-section"><div class="legend-title">${escape(legend.title)}</div>${body}</div>`;
    }).join('') + (this.exportModel().length ? '' : '<div class="legend-section">No coloured layers visible.</div>');
    this.panel.querySelector<HTMLButtonElement>('.legend-close')!.onclick = () => this.panel.classList.remove('visible');
    this.panel.querySelectorAll<HTMLElement>('[data-category]').forEach(row => {
      const id = Number(row.dataset.category);
      row.onclick = () => this.onToggleCategory?.(id);
      row.ondblclick = () => { const only = this.atomLegend?.entries.filter(e => !e.hidden).length === 1 && !this.atomLegend.entries.find(e => e.id === id)?.hidden; this.onShowOnly?.(only ? null : id); };
    });
  }
}
