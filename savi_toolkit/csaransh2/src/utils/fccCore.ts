import type { CascadeVizData, Loop } from '../types';
import type { Evidence, Fields, Point } from './fccEvidence';

// The core's own line model of an FCC frame, drawn as measured (savi.rim_fault): compact
// 1/2<110> runs and the two measured partials of every split span of a perfect rim, the Frank
// lines, stair-rods and Shockley paths of a Frank rim (frank_lines), and nothing modelled here.
// The table sums the same objects, so what is drawn is what is counted.

export const CORE_FAMILIES = ['1/2<110>', '1/6<112>', '1/3<111>', '1/6<110>', '1/3<100>', 'other'] as const;


function isPoint(v: unknown): v is Point {
    return Array.isArray(v) && v.length === 3 && v.every(Number.isFinite);
}
function polyline(v: unknown): Point[] | undefined {
    return Array.isArray(v) && v.length >= 2 && v.every(isPoint) ? v as Point[] : undefined;
}
function records(v: unknown): Fields[] {
    return Array.isArray(v) ? v.filter(x => x && typeof x === 'object') as Fields[] : [];
}
export function pathLength(p: Point[]): number {
    let n = 0;
    for (let i = 1; i < p.length; i++) n += Math.hypot(p[i][0] - p[i - 1][0], p[i][1] - p[i - 1][1], p[i][2] - p[i - 1][2]);
    return n;
}
function family(type: unknown): string {
    const t = String(type ?? '');
    return (CORE_FAMILIES as readonly string[]).includes(t) ? t : 'other';
}

export interface CoreModel { edges: Evidence[]; replaced: Set<Loop>; savi: Record<string, number>; dxa: Record<string, number>; freeOutlines: number; }

export function coreLineModel(frame: CascadeVizData): CoreModel {
    const edges: Evidence[] = [];
    const replaced = new Set<Loop>();
    const savi: Record<string, number> = Object.fromEntries(CORE_FAMILIES.map(k => [k, 0]));
    const dxa: Record<string, number> = Object.fromEntries(CORE_FAMILIES.map(k => [k, 0]));
    let freeOutlines = 0;
    if (frame.structure !== 'fcc') return { edges, replaced, savi, dxa, freeOutlines };
    const add = (layer: string, fam: string, title: string, path: Point[], record: Fields, rows: [string, string][]) => {
        const length = pathLength(path);
        savi[fam] += length;
        edges.push({ title, layer, family: fam, paths: [path], record, rows: [...rows, ['Length (Å)', length.toFixed(3)]] });
    };
    for (const loop of frame.loops) {
        const gs = (loop.glideSides ?? {}) as Fields;
        const name = 'Loop ' + loop.clusterId + '/' + loop.loopIndex;
        const contour = polyline(loop.points) ? [...loop.points as Point[], (loop.points as Point[])[0]] : undefined;
        if (loop.isChild) {
            // a patch joined to its parent's fault (a piece of a rim ribbon or of a tetrahedron face):
            // kept as evidence, its outline is no line of its own
            if (contour && ['rim_fragment', 'tetrahedron_face'].includes(String(loop.childRole))) {
                replaced.add(loop);
                edges.push({ title: name + ' · ' + String(loop.childRole).replace('_', ' ') + ' patch', layer: 'Joined fault patches', family: '1/6<112>', paths: [contour], record: loop as unknown as Fields,
                    rows: [['Role', String(loop.childRole)], ['Parent', String(loop.parentComposite ?? '')], ['Outline length (Å), not counted', pathLength(contour).toFixed(3)]] });
            }
            continue;
        }
        if (gs.kind === 'tetrahedron' || (loop as unknown as Fields).faultedObject) continue;
        if (gs.kind === 'perfect') {
            const spans = records(gs.sides).flatMap((sd, k) => records(sd.rim_spans).map(sp => ({ sd, k, sp })));
            if (!spans.length) {
                if (contour) savi['1/2<110>'] += pathLength(contour);
                continue;
            }
            replaced.add(loop);
            for (const [i, r] of records(gs.compact_runs).entries()) {
                const p = polyline(r.points);
                if (p) add('Core ½⟨110⟩ segments', '1/2<110>', name + ' · compact run ' + i, p, r,
                    [['Geometry', 'Rim stretch where no side is split and the core is read on both glide planes'], ['Rim cells', String(r.cells)]]);
            }
            for (const [i, u] of records((gs.rim_partition as Fields | undefined)?.unread).entries()) {
                const p = polyline(u.points);
                // a stretch of rim where the field shows neither a split nor the core: drawn, not counted
                if (p) edges.push({ title: name + ' · unread rim ' + i, layer: 'Core unread rim', paths: [p], record: u,
                    rows: [['Geometry', 'Rim stretch with neither a split side nor the bonds of a compact core'], ['Length (Å)', pathLength(p).toFixed(3)]] });
            }
            for (const { sd, k, sp } of spans) {
                if (!records(sp.partials).length && polyline(sp.line)) {
                    const p = polyline(sp.line) as Point[];
                    savi['1/6<112>'] += 2 * pathLength(p);
                    edges.push({ title: name + ' · side ' + k + ' · unresolved pair', layer: 'Core Shockley partials', family: '1/6<112>', paths: [p], record: sp,
                        rows: [['Geometry', 'Split stretch whose ribbon nowhere holds half a Shockley step: the two partials are not placed; drawn on the rim, counted twice'],
                               ['Plane', String(sd.plane)], ['Length (Å)', pathLength(p).toFixed(3)]] });
                    continue;
                }
                for (const [m, pr] of records(sp.partials).entries()) {
                    const p = polyline(pr.points);
                    if (p) add('Core Shockley partials', '1/6<112>', name + ' · side ' + k + ' · partial ' + (m + 1), p, sp,
                        [['Geometry', 'Half a row beyond the outermost bond with at least half a Shockley step, per rim cell'],
                         ['Plane', String(sd.plane)], ['Pair (a/6)', JSON.stringify(sp.partials_a6 ?? null)],
                         ['Edge assignment', 'The two signed vectors belong to the pair; which path carries which is unresolved.']]);
                }
                if (!records(sp.partials).length) savi['1/6<112>'] += 2 * Number(sp.length ?? 0);
            }
            continue;
        }
        if (gs.kind === 'frank') {
            const fl = gs.frank_lines as Fields | undefined;
            if (!fl) { if (contour) savi['1/3<111>'] += pathLength(contour); continue; }
            if (records(fl.stair_rods).length) replaced.add(loop);
            else { if (contour) savi['1/3<111>'] += pathLength(contour); continue; }
            for (const [i, r] of records(fl.frank).entries()) {
                const p = polyline(r.points);
                if (p) add('Frank rim lines', '1/3<111>', name + ' · Frank line ' + i, p, r, [['Geometry', 'Rim stretch on which no inclined {111} plane is split']]);
            }
            for (const r of records(fl.shockley)) {
                const p = polyline(r.points);
                if (p) add('Frank Shockley partials', '1/6<112>', name + ' · side ' + r.side + ' · Shockley', p, r,
                    [['Plane', String(r.plane)], ['Signed b (a/6)', String(r.burgers_a6)], ['Largest width (rows)', Number(r.width_rows).toFixed(2)]]);
            }
            for (const r of records(fl.stair_rods)) {
                const p = polyline(r.points);
                if (p) edges.push({ title: name + ' · side ' + r.side + ' · stair-rod', layer: 'Frank stair-rods', family: '1/6<110>', paths: [p], record: r,
                    rows: [['Reaction', '1/3<111> = 1/6<110> + 1/6<112>'], ['Plane', String(r.plane)], ['Signed b (a/6)', String(r.burgers_a6)], ['Length (Å)', pathLength(p).toFixed(3)]] });
            }
            continue;
        }
        // free Shockley faults: their outline is their bounding partial; shown and counted apart from
        // the measured partials of loop rims
        if (contour && family(loop.burgersType) === '1/6<112>') {
            replaced.add(loop);
            freeOutlines += pathLength(contour);
            edges.push({ title: name + ' · free fault outline', layer: 'Free fault outlines', family: '1/6<112>', paths: [contour], record: loop as unknown as Fields,
                rows: [['Geometry', 'Outline of an accepted fault patch that belongs to no loop rim and no tetrahedron'], ['Length (Å)', pathLength(contour).toFixed(3)]] });
            continue;
        }
        // any other family: its contour is its line
        if (contour) savi[family(loop.burgersType)] += pathLength(contour);
    }
    // the resolved junction lines (stair-rods, Hirth, ...), as the core counts them
    const content = frame.fccRimFaultContent as Fields | undefined;
    const counted = content?.junction_length as Record<string, number> | undefined;
    if (counted) for (const [k, v] of Object.entries(counted)) savi[family(k)] += Number(v) || 0;
    // without the core's summary: each resolved line once; a stretch of a tetrahedron edge is counted
    // with that edge (within_tetrahedron is an index, so 0 is a value)
    else for (const j of records(frame.rimJunctions))
        if (j.state === 'junction' && (j.within_tetrahedron === undefined || j.within_tetrahedron === null))
            savi[family(j.type)] += Number(j.resolved_length ?? j.length) || 0;
    for (const l of frame.lines) if (l.lineSource === 'dxa') dxa[family(l.burgersType)] += Number(l.length ?? 0) || (l.mainPoints ? pathLength(l.mainPoints as Point[]) : 0);
    return { edges, replaced, savi, dxa, freeOutlines };
}
