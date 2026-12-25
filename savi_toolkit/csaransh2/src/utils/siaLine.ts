/**
 * SIA defect lines (dumbbell / crowdion line primitives) are straight rows of defect sites. The saved points are the
 * sites of the line in index order, not in order along it, so they are ordered here along the line's axis before
 * drawing. Dislocation lines (DXA segments, HCP partial tracks) are measured curves and are not handled here.
 */
export type P3 = [number, number, number];

const SIA_SOURCES = new Set(['', 'triad', 'vac_triad', 'threshold']);
const SIA_TYPES = new Set(['main', 'sub', 'threshold', 'free']);
/** Largest distance of a site from the fitted axis for the line to be drawn as one straight segment (A). */
export const SIA_COLLINEAR_TOL = 1.5;

export interface SiaLineLike { lineType?: string; lineSource?: string; comparisonMethod?: string }

/** SAVI's own SIA line primitive (free, main, sub or threshold line), not a dislocation line. */
export function isSiaLine(line: SiaLineLike): boolean {
    return line.comparisonMethod !== 'dxa' && SIA_SOURCES.has(line.lineSource ?? '') && SIA_TYPES.has(line.lineType ?? '');
}

export interface SiaAxis {
    order: number[];        // indices of the saved points, ordered along the axis
    span: number;           // extent along the axis (A), periodic images unwrapped
    offAxis: number;        // largest distance of a site from the axis (A)
    collinear: boolean;
}

/** Order the sites along their principal axis. Periodic images are unwrapped about the first site; no point is moved. */
export function siaAxis(points: P3[], box?: P3): SiaAxis {
    const n = points.length;
    if (n < 2) return { order: points.map((_, i) => i), span: 0, offAxis: 0, collinear: true };
    const u = points.map(p => p.map((v, d) => {
        const L = box?.[d] ?? 0;
        return L > 0 ? v - L * Math.round((v - points[0][d]) / L) : v;
    }) as P3);
    const c = [0, 1, 2].map(d => u.reduce((s, p) => s + p[d], 0) / n);
    const q = u.map(p => [p[0] - c[0], p[1] - c[1], p[2] - c[2]]);
    const cov = [0, 1, 2].map(i => [0, 1, 2].map(j => q.reduce((s, p) => s + p[i] * p[j], 0)));
    let ax = q.reduce((best, p) => (Math.hypot(...p) > Math.hypot(...best) ? p : best), [1, 0, 0]);
    for (let it = 0; it < 50; it++) {
        const next = [0, 1, 2].map(i => cov[i][0] * ax[0] + cov[i][1] * ax[1] + cov[i][2] * ax[2]);
        const norm = Math.hypot(...next);
        if (norm === 0) break;
        ax = next.map(v => v / norm);
    }
    const norm = Math.hypot(...ax) || 1;
    ax = ax.map(v => v / norm);
    const t = q.map(p => p[0] * ax[0] + p[1] * ax[1] + p[2] * ax[2]);
    const off = q.map((p, i) => Math.hypot(p[0] - t[i] * ax[0], p[1] - t[i] * ax[1], p[2] - t[i] * ax[2]));
    const order = t.map((_, i) => i).sort((a, b) => t[a] - t[b]);
    const offAxis = Math.max(...off);
    return { order, span: Math.max(...t) - Math.min(...t), offAxis, collinear: offAxis <= SIA_COLLINEAR_TOL };
}

/** Length of an SIA line: its extent along the axis when straight, else the unwrapped path through the ordered sites. */
export function siaLineLength(points: P3[], box?: P3): number {
    const a = siaAxis(points, box);
    if (a.collinear) return a.span;
    let len = 0;
    for (let i = 1; i < a.order.length; i++) {
        const p = points[a.order[i]], q = points[a.order[i - 1]];
        const d = [0, 1, 2].map(k => {
            const L = box?.[k] ?? 0, v = p[k] - q[k];
            return L > 0 ? v - L * Math.round(v / L) : v;
        });
        len += Math.hypot(...d);
    }
    return len;
}
