import type { AtomLegend } from '../renderers/AtomRenderer';
import { figureLayout, figureSvg, type LegendPosition } from '../utils/figure';
import { setPngDpi } from '../utils/png';

export type Background = 'transparent' | 'white' | 'black' | 'current';
export interface RenderRequest { width: number; height: number; background: Background; hideHelpers: boolean; fitVisible?: boolean }
export interface RenderResult { canvas: HTMLCanvasElement; angstromPerPixel: number | null; notes: string[]; backgroundColor: string }
export interface ExportHost {
    render(request: RenderRequest): RenderResult;
    legend(): AtomLegend[];
    title(): string;
    viewportSize(): { width: number; height: number };
}

const MM_PER_INCH = 25.4;
interface Preset { label: string; width: (viewport: number) => number; dpi: number }
const PRESETS: Record<string, Preset> = {
    screen: { label: 'Screen size', width: v => v, dpi: 96 },
    screen2: { label: 'Screen × 2 (retina)', width: v => v * 2, dpi: 192 },
    screen4: { label: 'Screen × 4', width: v => v * 4, dpi: 384 },
    single: { label: 'Journal single column · 85 × 85 mm · 600 dpi', width: () => Math.round(85 / MM_PER_INCH * 600), dpi: 600 },
    double: { label: 'Journal double column · 180 × 120 mm · 600 dpi', width: () => Math.round(180 / MM_PER_INCH * 600), dpi: 600 },
    slide: { label: 'Slide / poster · 3840 px wide', width: () => 3840, dpi: 300 },
    custom: { label: 'Custom size', width: v => v, dpi: 300 },
};

async function rasterize(svg: string, width: number, height: number): Promise<HTMLCanvasElement> {
    const url = URL.createObjectURL(new Blob([svg], { type: 'image/svg+xml' }));
    try {
        const image = new Image(); image.src = url; await image.decode();
        const canvas = document.createElement('canvas'); canvas.width = width; canvas.height = height;
        canvas.getContext('2d')!.drawImage(image, 0, 0, width, height); return canvas;
    } finally { URL.revokeObjectURL(url); }
}

export class ExportPanel {
    private button: HTMLButtonElement;
    private dialog: HTMLDivElement;
    private host: ExportHost;
    private orthographic = false;

    constructor(container: HTMLElement, host: ExportHost) {
        this.host = host;
        this.button = document.createElement('button');
        this.button.id = 'export-toggle'; this.button.title = 'Export image'; this.button.setAttribute('aria-label', 'Export image');
        this.button.innerHTML = '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/><circle cx="12" cy="13" r="4"/></svg>';
        this.dialog = document.createElement('div');
        this.dialog.id = 'export-dialog'; this.dialog.hidden = true;
        this.dialog.innerHTML = `
          <div class="export-card" role="dialog" aria-modal="true" aria-label="Export image">
            <div class="export-head"><div><strong>Export figure</strong><small class="export-subtitle">A clear key. Readable text. Ready for print.</small></div><button type="button" class="mini-btn" data-close aria-label="Close">✕</button></div>
            <label>Size<select data-preset>${Object.entries(PRESETS).map(([k, p]) => `<option value="${k}">${p.label}</option>`).join('')}</select></label>
            <div class="export-size"><input data-width type="number" min="64" max="12000" aria-label="Width in pixels"><span>×</span><input data-height type="number" min="64" max="12000" aria-label="Height in pixels"><span class="export-px">px</span></div>
            <label>Background<select data-background><option value="transparent">Transparent</option><option value="white" selected>White</option><option value="black">Black</option><option value="current">As shown</option></select></label>
            <label class="export-check"><input data-legend type="checkbox" checked> Include visible-layer colour key</label>
            <div class="export-options"><label>Key placement<select data-placement><option value="auto">Automatic · outside the figure</option><option value="right">Beside the figure</option><option value="bottom">Below the figure</option><option value="overlay">Inside the figure</option></select></label><label>Text size (pt)<input data-font type="number" value="8" min="5" max="20" step="0.5"></label></div>
            <label>Format<select data-format><option value="png">PNG · high-resolution image</option><option value="svg">SVG · editable key and scale bar</option></select></label>
            <p class="export-hint">SVG keeps the scene as a high-resolution image and the annotations as vectors. Transparent figures use dark text for light pages.</p>
            <label class="export-check"><input data-scalebar type="checkbox"> Scale bar <small data-scalebar-note></small></label>
            <label class="export-check"><input data-fit type="checkbox" checked> Fit visible data to the figure</label>
            <label class="export-check"><input data-helpers type="checkbox" checked> Hide axes and cell box</label>
            <label>File name<input data-name type="text"></label>
            <p class="export-note" data-note aria-live="polite"></p>
            <div class="export-preview" hidden><img alt="Preview of the exported figure"></div><div class="export-actions"><button type="button" class="mini-btn" data-preview>Preview figure</button><button type="button" class="export-primary" data-download>Download PNG</button></div>
          </div>`;
        container.appendChild(this.button); container.appendChild(this.dialog);
        this.button.addEventListener('click', () => this.open());
        this.dialog.addEventListener('click', e => { if (e.target === this.dialog || (e.target as HTMLElement).dataset.close !== undefined) this.dialog.hidden = true; });
        this.$('[data-preset]').addEventListener('change', () => this.applyPreset());
        this.$('[data-width]').addEventListener('input', () => { this.syncHeight(); this.selectCustom(); });
        this.$('[data-height]').addEventListener('input', () => this.selectCustom());
        this.$('[data-download]').addEventListener('click', () => this.download());
        this.$('[data-preview]').addEventListener('click', () => this.download(true));
        this.$('[data-format]').addEventListener('change', () => { const ext = this.$<HTMLSelectElement>('[data-format]').value; this.$<HTMLInputElement>('[data-name]').value = this.$<HTMLInputElement>('[data-name]').value.replace(/\.(png|svg)$/i, '') + '.' + ext; this.$('[data-download]').textContent = 'Download ' + ext.toUpperCase(); });
        document.addEventListener('keydown', e => { if (e.key === 'Escape') this.dialog.hidden = true; });
    }

    setOrthographic(on: boolean): void {
        this.orthographic = on;
        const box = this.$<HTMLInputElement>('[data-scalebar]');
        box.disabled = !on; if (!on) box.checked = false;
        this.$('[data-scalebar-note]').textContent = on ? '' : '(switch to Orthographic view)';
    }

    private $<T extends HTMLElement = HTMLElement>(selector: string): T { return this.dialog.querySelector<T>(selector)!; }
    private ratio(): number { const v = this.host.viewportSize(); return v.height / v.width; }
    private syncHeight(): void { this.$<HTMLInputElement>('[data-height]').value = String(Math.round(+this.$<HTMLInputElement>('[data-width]').value * this.ratio())); }
    private selectCustom(): void { this.$<HTMLSelectElement>('[data-preset]').value = 'custom'; }
    private applyPreset(): void {
        const key = this.$<HTMLSelectElement>('[data-preset]').value, v = this.host.viewportSize();
        if (key === 'custom') return;
        this.$<HTMLInputElement>('[data-width]').value = String(Math.round(PRESETS[key].width(v.width))); this.syncHeight();
        const width = +this.$<HTMLInputElement>('[data-width]').value;
        if (key === 'single' || key === 'double') this.$<HTMLInputElement>('[data-height]').value = String(Math.round(width * (key === 'single' ? 1 : 2 / 3)));
    }
    open(): void {
        const stamp = this.host.title().replace(/[^\w.-]+/g, '_').slice(0, 60) || 'savi';
        this.$<HTMLInputElement>('[data-name]').value = `${stamp}.${this.$<HTMLSelectElement>('[data-format]').value}`;
        this.setOrthographic(this.orthographic);
        this.$<HTMLSelectElement>('[data-preset]').value = 'single'; this.applyPreset();
        this.$('[data-note]').textContent = ''; this.$('.export-preview').hidden = true; this.dialog.hidden = false;
    }

    async download(preview = false): Promise<void> {
        const note = this.$('[data-note]'), key = this.$<HTMLSelectElement>('[data-preset]').value;
        const width = Math.round(+this.$<HTMLInputElement>('[data-width]').value), height = Math.round(+this.$<HTMLInputElement>('[data-height]').value);
        if (!(width >= 64 && height >= 64 && width <= 12000 && height <= 12000)) { note.textContent = 'Enter dimensions between 64 and 12,000 px.'; return; }
        const background = this.$<HTMLSelectElement>('[data-background]').value as Background;
        const buttons = [...this.dialog.querySelectorAll<HTMLButtonElement>('[data-preview],[data-download]')];
        if (buttons.some(b => b.disabled)) return;
        buttons.forEach(b => b.disabled = true);
        note.textContent = 'Rendering…';
        await new Promise(r => setTimeout(r, 30));
        try {
            const dpi = PRESETS[key].dpi, fontPt = +this.$<HTMLInputElement>('[data-font]').value;
            if (!(fontPt >= 5 && fontPt <= 20)) throw new Error('Choose a text size between 5 and 20 pt.');
            const models = this.$<HTMLInputElement>('[data-legend]').checked ? this.host.legend() : [];
            const placement = this.$<HTMLSelectElement>('[data-placement]').value as LegendPosition;
            const layout = figureLayout(width, height, models, placement, dpi * fontPt / 72);
            const result = this.host.render({ width: layout.sceneWidth, height: layout.sceneHeight, background, hideHelpers: this.$<HTMLInputElement>('[data-helpers]').checked, fitVisible: this.$<HTMLInputElement>('[data-fit]').checked });
            // GPU limits must never be hidden by upscaling an undersized scene.
            const ratio = Math.min(result.canvas.width / layout.sceneWidth, result.canvas.height / layout.sceneHeight);
            const finalLayout = ratio < .999 ? figureLayout(Math.round(width * ratio), Math.round(height * ratio), models, placement, dpi * fontPt / 72 * ratio) : layout;
            const svg = figureSvg(result.canvas.toDataURL('image/png'), finalLayout, {
                background: result.backgroundColor === 'white' ? '#ffffff' : result.backgroundColor === 'black' ? '#000000' : result.backgroundColor,
                scale: result.angstromPerPixel, scaleBar: this.$<HTMLInputElement>('[data-scalebar]').checked, overlay: placement === 'overlay', dpi,
            });
            if (preview) {
                const img = this.$<HTMLImageElement>('.export-preview img');
                if (img.src.startsWith('blob:')) URL.revokeObjectURL(img.src);
                img.src = URL.createObjectURL(new Blob([svg], { type: 'image/svg+xml' }));
                this.$('.export-preview').hidden = false;
                note.textContent = `${finalLayout.width} × ${finalLayout.height} px · ${fontPt} pt at ${dpi} dpi` + (result.notes.length ? '. ' + result.notes.join(' ') : '');
                return;
            }
            const format = this.$<HTMLSelectElement>('[data-format]').value;
            let blob: Blob;
            if (format === 'svg') blob = new Blob([svg], { type: 'image/svg+xml' });
            else {
                const canvas = await rasterize(svg, finalLayout.width, finalLayout.height);
                blob = await new Promise<Blob>((resolve, reject) => canvas.toBlob(b => b ? resolve(b) : reject(new Error('Image encoding failed. Try a smaller size.')), 'image/png'));
                blob = await setPngDpi(blob, dpi);
            }
            const link = document.createElement('a');
            link.href = URL.createObjectURL(blob); link.download = (this.$<HTMLInputElement>('[data-name]').value.replace(/[^\w. -]+/g, '_').replace(/\.(png|svg)$/i, '') || 'savi') + '.' + format;
            document.body.appendChild(link); link.click(); link.remove(); setTimeout(() => URL.revokeObjectURL(link.href), 4000);
            note.textContent = `Saved ${finalLayout.width} × ${finalLayout.height} px (${(blob.size / 1048576).toFixed(1)} MB).` + (result.notes.length ? ' ' + result.notes.join(' ') : '');
        } catch (error) {
            note.textContent = error instanceof Error ? error.message : 'Export failed.';
        } finally {
            buttons.forEach(b => b.disabled = false);
        }
    }
}
