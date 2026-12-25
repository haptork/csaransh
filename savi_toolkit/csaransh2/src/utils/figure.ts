import type { AtomLegend } from '../renderers/AtomRenderer';
import { COLORMAPS } from './colormaps';

export type LegendPosition = 'auto' | 'right' | 'bottom' | 'overlay';
export interface FigureLayout {
    width: number; height: number; sceneWidth: number; sceneHeight: number;
    font: number; pad: number;
    blocks: { legend: AtomLegend; x: number; y: number; width: number; height: number }[];
}
const esc = (s: unknown) => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]!));
export const formatValue = (v: number) => Number(v.toPrecision(4)).toString();
export function wrapLabel(label: string, width: number, font: number): string[] {
    const max = Math.max(4, Math.floor(width / (font * .57)));
    const words = label.match(/\S+/g) ?? [''];
    const lines: string[] = []; let line = '';
    for (let word of words) {
        if ((line + ' ' + word).trim().length > max && line) { lines.push(line); line = ''; }
        while (word.length > max) { if (line) { lines.push(line); line = ''; } lines.push(word.slice(0, max)); word = word.slice(max); }
        if (word) line = (line + ' ' + word).trim();
    }
    if (line) lines.push(line);
    return lines;
}
const rowHeight = (legend: AtomLegend, width: number, font: number) => {
    const title = wrapLabel(legend.title, width, font).length * font * 1.3;
    return title + font * .65 + (legend.scalar ? font * 3 : legend.entries.filter(e => !e.hidden).reduce((n, e) => n + Math.max(1, wrapLabel(e.label, width - font * 1.8, font).length) * font * 1.4, 0)) + font * 1.1;
};

/** Exact output dimensions; the key gets its own space, never silently shrinks print text. */
export function figureLayout(width: number, height: number, models: AtomLegend[], position: LegendPosition, font: number): FigureLayout {
    if (position === 'auto') {
        try { return figureLayout(width, height, models, 'right', font); }
        catch { return figureLayout(width, height, models, 'bottom', font); }
    }
    const legends = models.filter(l => l.scalar || l.entries.some(e => !e.hidden));
    const pad = font * 1.2, gap = font * 1.5;
    const layout: FigureLayout = { width, height, sceneWidth: width, sceneHeight: height, font, pad, blocks: [] };
    if (!legends.length) return layout;
    if (position === 'bottom') {
        const columns = Math.max(1, Math.min(legends.length, Math.floor((width - pad * 2) / (font * 13))));
        const columnWidth = (width - pad * 2 - gap * (columns - 1)) / columns;
        const heights = Array(columns).fill(0);
        for (const legend of legends) {
            const column = heights.indexOf(Math.min(...heights));
            const h = rowHeight(legend, columnWidth, font);
            layout.blocks.push({ legend, x: pad + column * (columnWidth + gap), y: heights[column], width: columnWidth, height: h });
            heights[column] += h;
        }
        const railHeight = Math.max(...heights) + pad;
        layout.sceneHeight = Math.floor(height - railHeight - pad);
        layout.blocks.forEach(b => b.y += layout.sceneHeight + pad);
    } else {
        const rail = Math.min(width * .4, Math.max(font * 12, width * .25));
        const columnWidth = rail - pad * 2;
        let y = pad;
        for (const legend of legends) {
            const h = rowHeight(legend, columnWidth, font);
            layout.blocks.push({ legend, x: width - rail + pad, y, width: columnWidth, height: h }); y += h;
        }
        if (y > height) throw new Error('The legend needs more room. Choose a key below the figure, a taller image, or smaller text.');
        if (position === 'right') layout.sceneWidth = Math.floor(width - rail);
    }
    if (layout.sceneHeight < height * .3 || layout.sceneWidth < width * .3 || layout.blocks.some(b => b.width < font * 4)) throw new Error('The key needs more room. Increase the figure size or reduce the text size.');
    return layout;
}

/** SVG contains the high-resolution scene and editable vector annotations. */
export function figureSvg(sceneUrl: string, layout: FigureLayout, options: { background: string; scale: number | null; scaleBar: boolean; overlay: boolean; dpi?: number }): string {
    const { width, height, font, pad } = layout;
    const bg = options.background;
    const rgb = /^#[0-9a-f]{6}$/i.test(bg) ? [1, 3, 5].map(i => parseInt(bg.slice(i, i + 2), 16) / 255) : [1, 1, 1];
    const luminance = rgb.map(v => v <= .04045 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4).reduce((n, v, i) => n + v * [.2126, .7152, .0722][i], 0);
    const dark = luminance < .18, ink = dark ? '#f5f7fa' : '#182230', muted = dark ? '#c9d2dc' : '#475467';
    const physical = options.dpi ? `width="${width / options.dpi * 25.4}mm" height="${height / options.dpi * 25.4}mm"` : `width="${width}" height="${height}"`;
    const out: string[] = [`<svg xmlns="http://www.w3.org/2000/svg" ${physical} viewBox="0 0 ${width} ${height}"><desc>Simulation view with a colour key for visible layers. The scene is raster; annotations are vector.</desc>`];
    if (bg !== 'transparent') out.push(`<rect width="100%" height="100%" fill="${esc(bg)}"/>`);
    out.push(`<image href="${sceneUrl}" width="${layout.sceneWidth}" height="${layout.sceneHeight}"/>`);
    const text = (s: string, x: number, y: number, bold = false, fill = ink) => `<text x="${x}" y="${y}" fill="${fill}" font-family="Arial, Helvetica, sans-serif" font-size="${font}"${bold ? ' font-weight="600"' : ''}>${esc(s)}</text>`;
    layout.blocks.forEach(({ legend, x, y, width: w, height: h }, idx) => {
        if (options.overlay) out.push(`<rect x="${x - pad * .5}" y="${y - pad * .45}" width="${w + pad}" height="${h}" fill="${dark ? '#141c26' : '#ffffff'}" fill-opacity=".94"/>`);
        let cy = y + font;
        for (const line of wrapLabel(legend.title, w, font)) { out.push(text(line, x, cy, true)); cy += font * 1.3; }
        cy += font * .4;
        if (legend.scalar) {
            const s = legend.scalar, id = `colour-scale-${idx}`;
            const stops = COLORMAPS[s.colormap] ?? COLORMAPS.viridis;
            out.push(`<defs><linearGradient id="${id}">${stops.map((c, i) => `<stop offset="${i / (stops.length - 1)}" stop-color="${c}"/>`).join('')}</linearGradient></defs><rect x="${x}" y="${cy}" width="${w}" height="${font * .65}" fill="url(#${id})"/>`);
            cy += font * 1.8;
            out.push(text(formatValue(s.min), x, cy, false, muted));
            out.push(`<text x="${x + w}" y="${cy}" text-anchor="end" fill="${muted}" font-family="Arial, Helvetica, sans-serif" font-size="${font}">${esc(formatValue(s.max))}</text>`);
            if (s.unit) out.push(text(s.unit, x, cy + font * 1.3, false, muted));
        } else for (const e of legend.entries.filter(e => !e.hidden)) {
            const center = cy - font * .34, sx = x + font * .45;
            if (e.symbol === 'dashed') out.push(`<path d="M${x},${center}h${font * .9}" stroke="${esc(e.color)}" stroke-width="${font * .16}" stroke-dasharray="${font * .2} ${font * .12}"/>`);
            else if (e.symbol === 'thin') out.push(`<path d="M${x},${center}h${font * .9}" stroke="${esc(e.color)}" stroke-width="${font * .08}" stroke-opacity=".55" stroke-linecap="round"/>`);
            else if (e.symbol === 'line') out.push(`<path d="M${x},${center}h${font * .9}" stroke="${esc(e.color)}" stroke-width="${font * .16}" stroke-linecap="round"/>`);
            else if (e.symbol === 'diamond') out.push(`<path d="M${sx},${center - font * .38}l${font * .38},${font * .38}l-${font * .38},${font * .38}l-${font * .38},-${font * .38}Z" fill="${esc(e.color)}" stroke="${muted}" stroke-width="${font * .025}"/>`);
            else out.push(`<circle cx="${sx}" cy="${center}" r="${font * .35}" fill="${esc(e.color)}" stroke="${muted}" stroke-width="${font * .025}"/>`);
            for (const line of wrapLabel(e.label, w - font * 1.8, font)) { out.push(text(line, x + font * 1.5, cy)); cy += font * 1.4; }
        }
    });
    if (options.scaleBar && options.scale && options.scale > 0) {
        const max = layout.sceneWidth * .2 * options.scale, base = 10 ** Math.floor(Math.log10(max));
        const length = [5, 2, 1].map(m => m * base).find(v => v <= max) ?? base / 2;
        const x = pad * 1.2, y = layout.sceneHeight - pad * 1.3, px = length / options.scale;
        // A small neutral backing preserves contrast over either atoms or empty space.
        out.push(`<rect x="${x - font * .4}" y="${y - font * 2}" width="${Math.max(px, font * 5) + font * .8}" height="${font * 2.7}" fill="${dark ? '#141c26' : '#ffffff'}" fill-opacity=".94"/>`);
        out.push(text(length >= 100 ? `${formatValue(length / 10)} nm` : `${formatValue(length)} Å`, x, y - font * .7));
        out.push(`<path d="M${x},${y}h${px}" stroke="${ink}" stroke-width="${font * .18}"/>`);
    }
    return out.join('') + '</svg>';
}
