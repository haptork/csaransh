import { fccBurgersLabel, type CascadeVizData } from '../types';

export type Point = [number, number, number];
export type Fields = Record<string, unknown>;
export type CompactReading = {length:number; counted:boolean};
export interface Evidence {
    title: string;
    layer: string;
    candidateScale?: number;
    bondCenters?: boolean;
    localField?: boolean;
    innerFlanks?: boolean;
    family?: string;
    position?: Point;
    paths: Point[][];
    drawingPaths?: Point[][];
    joinedNodes?: string[];
    recoveredPaths?: Point[][];
    label?: string;
    rows: [string, string][];
    record: Fields;
}

function point(value: unknown): value is Point {
    return Array.isArray(value) && value.length === 3 && value.every(Number.isFinite);
}
function path(value: unknown): Point[][] {
    return Array.isArray(value) && value.length >= 2 && value.every(point) ? [value] : [];
}
function fields(value: unknown): Fields {
    return value && typeof value === 'object' && !Array.isArray(value) ? value as Fields : {};
}
function records(value: unknown): Fields[] {
    return Array.isArray(value) ? value.map(fields) : [];
}
function format(value: unknown): string {
    if (value == null) return 'Unrecorded';
    if (Array.isArray(value)) return '[' + value.map(format).join(' ') + ']';
    if (typeof value === 'number') return String(Number(value.toFixed(3)));
    return String(value).replaceAll('_', ' ');
}
function rows(values: Fields): [string, string][] {
    return Object.entries(values).filter(([,v]) => v != null).map(([k,v]) => [k,format(v)]);
}
export function supportingMeasurements(e: Evidence, frame: CascadeVizData) {
    const groups: {label:string; points:Point[]; strong:boolean}[]=[];
    function bonds(label:string, value:unknown) {
        if (!Array.isArray(value)) return;
        const samples=value.filter(v=>Array.isArray(v) && v.length===4 && v.every(Number.isFinite));
        for (const strong of [true,false]) {
            const points=samples.filter(v=>(v[3]>=.5)===strong).map(v=>v.slice(0,3) as Point);
            groups.push({label:label+(strong ? ' ≥ ½ step' : ' < ½ step'),points,strong});
        }
    }
    if (e.layer==='SAVI contours' && Array.isArray(e.record.coordIndices)) {
        const points:Point[]=[];
        for (const index of new Set(e.record.coordIndices)) {
            const d=frame.defects[index];
            if (d && [d.x,d.y,d.z].every(Number.isFinite)) points.push([d.x,d.y,d.z]);
        }
        groups.push({label:'Defect sites assigned to this contour',points,strong:true});
    } else if (Array.isArray(e.record.jump_samples)) {
        bonds('Side bond midpoints',e.record.jump_samples);
    } else {
        for (const side of records(e.record.sides)) {
            const plane=Array.isArray(side.plane) ? ' ('+side.plane.join(' ')+')' : '';
            if (Array.isArray(side.facing_samples)) bonds('Facing bonds'+plane,side.facing_samples);
            else if (e.record.kind==='frank_edge' && Array.isArray(side.loop)) {
                const [cluster,index]=side.loop;
                const loop=frame.loops.find(l=>String(l.clusterId)===String(cluster) && l.loopIndex===index);
                bonds('Clean inclined-ribbon bonds'+plane,loop?.glideSides?.sides?.[Number(side.side)]?.jump_samples);
            }
        }
    }
    return groups;
}
/** Rows for a modelled tetrahedron edge: how much of it lies near measured lines of its vector, which
 * lines those are, and the circuit read about it, kept apart. Support is a proximity reading, not a
 * verdict: an unsupported edge can be circuit-confirmed and a supported one can carry a conflict. */
function circuitText(c: Fields): string | undefined {
    if (!c || c.reading == null) return undefined;
    return format(c.reading) + (Array.isArray(c.circuit_b6) ? ' ' + format(c.circuit_b6) + ' (a/6)' : '') +
        (c.usable_circuits != null ? ' · atomic paths ' + format(c.usable_circuits) : '') +
        (c.distinct_target_only_paths != null ? ' · target-only ' + format(c.distinct_target_only_paths) : '');
}
/** 'insufficient' has two causes: no atomic path could be built (usable 0), or paths were built but fewer
 * than two distinct ones thread this line alone. Neither is a vote. */
function insufficientText(c: Fields): string {
    if (c.usable_circuits === 0) return 'No usable atomic path (no vote either way)';
    const n = c.distinct_target_only_paths;
    return 'Insufficient independent target-only paths' +
        (n != null ? ' (' + format(n) + ' of the 2 needed' + (c.usable_circuits != null ? ', from ' + format(c.usable_circuits) + ' atomic paths' : '') + ')' : '') +
        ' (no vote either way)';
}
export function tetrahedronEdgeRows(frame: CascadeVizData, index: number): Fields {
    const all = records(frame.rimJunctions), j = all[index] ?? {};
    const f = typeof j.supported_fraction === 'number' ? j.supported_fraction : undefined;
    const len = typeof j.length === 'number' ? j.length : undefined;
    const sup = typeof j.supported_length === 'number' ? j.supported_length : undefined;
    const one = fields(frame.fccClosure?.record?.[index]), sep = fields(frame.fccClosure?.separate?.[index]);
    const best = sep.reading != null ? sep : one;
    const verdict = best.reading === 'matches' ? 'Circuit confirms this edge'
        : best.reading === 'different' ? 'Local conflict: the circuit about this edge reads ' + format(best.circuit_b6) + ' (a/6)'
        : best.reading === 'conflicting' ? 'Circuits about this edge disagree'
        : best.reading === 'insufficient' ? insufficientText(best)
        : 'No circuit reading';
    const near = Array.isArray(j.support) ? (j.support as number[]).map(q => 'J' + String(all[q]?.line ?? q)) : [];
    return {
        'Edge': j.edge != null ? format(j.edge) + ' edge of a closed tetrahedron (modelled, full length counted)' : undefined,
        'Near measured lines': f == null ? undefined : (100 * f).toFixed(0) + ' %' + (sup != null && len != null ? ' (' + sup.toFixed(1) + ' of ' + len.toFixed(1) + ' Å)' : ''),
        'Measured lines it lies along': f == null ? undefined : near.length ? near.join(', ') : 'none of this vector in the stage’s pool',
        'Circuit, one network': circuitText(one),
        'Circuit, model and measured lines apart': circuitText(sep),
        'Conditional on ownership': sep.conditional ? 'yes: setting aside every nearby support line reads ' +
            format(sep.all_support_reading) + (Array.isArray(sep.all_support_b6) ? ' ' + format(sep.all_support_b6) : '') : undefined,
        'Reading': verdict,
    };
}
export function fccEvidence(frame: CascadeVizData, compactAtBlue?: Map<Fields,CompactReading[]>): Evidence[] {
    if (frame.structure !== 'fcc') return [];
    const result: Evidence[] = [];
    function add(title: string, layer: string, record: Fields, values: Fields, pos?: unknown, paths: Point[][] = [], family?: string, label?: string) {
        result.push({title, layer, position: point(pos) ? pos : undefined, paths, family, label, rows: rows(values), record});
    }
    for (const [index,j] of records(frame.rimJunctions).entries()) {
        const id = String(j.line ?? index), name = 'J' + id;
        const family = String(j.type ?? ''), sides = records(j.sides);
        const closure = fields(frame.fccClosure?.record?.[index]);
        const measured = fields(frame.fccClosure?.resolved?.[index]);
        const registry=fields(j.stacking_support);
        const registryEstimate=j.state==='junction' && j.local_support==='stacking_registry' && registry.reading==='same' && !path(j.resolved_points).length;
        const legacyLength=typeof j.length==='number' && Number(registry.stations)>0
            ? j.length*Number(registry.stations_on_these_faults)/Number(registry.stations) : undefined;
        const estimate=registryEstimate ? registry.estimated_length ?? legacyLength : undefined;
        const evidence = {...j, midpointClosure: closure, stretchClosure: measured};
        const compact=compactAtBlue?.get(j) ?? [];
        const counted=compact.filter(r=>r.counted).map(r=>r.length);
        const excluded=compact.filter(r=>!r.counted).map(r=>r.length);
        const values = {'Family': fccBurgersLabel(family), 'Signed b (a/6)': j.burgers_a6, 'Field state': j.state,
            'Local support': j.local_support, 'Glide sides': sides.map(s => s.side ?? '—'),
            'Facing fault bonds': sides.map(s => s.facing_fault_bonds ?? '—'), 'Registry': fields(j.stacking_support).reading,
            'Midpoint closure': closure.reading, 'Usable circuits': closure.usable_circuits,
            'Stretch closure': measured.reading, 'Bond-supported length (Å)': j.resolved_length,
            'Compact rim intervals (Å), excluded from perfect total': excluded.length ? excluded : undefined,
            'Compact rim intervals (Å), counted as modeled perfect': counted.length ? counted : undefined,
            'Registry estimate (Å)': estimate, 'Station spacing (Å)': registry.station_width,
            ...(j.kind === 'tetrahedron_edge' ? tetrahedronEdgeRows(frame, index) : {})};
        add(name + ' · ' + fccBurgersLabel(family,false), 'Junction sites · ' + format(j.state), evidence, values, j.position, [], family, name);
        if (registryEstimate) {
            const spans=records(registry.estimated_spans).flatMap(span=>path(span.points));
            if (spans.length) add(name+' · registry estimate','Registry-estimated spans',evidence,
                {...values,'Extent method':'Edges of matching station cells along the saved junction axis'},undefined,spans,family);
        }
        if (path(j.resolved_points).length) add(name + ' · bond-supported stretch', 'Bond-supported stretches', evidence, values, undefined, path(j.resolved_points), family);
    }
    for (const loop of frame.loops) {
        for (const [i,s] of records(loop.glideSides?.sides).entries()) {
            add('Loop ' + loop.loopIndex + ' · side ' + i, 'Glide-side traces', s,
                {'State':s.state, 'Plane':s.plane, 'End':s.end, 'Bonds':s.n_bonds, 'Equivalent width (Å)':s.equivalent_width,
                 'Leading partial (a/6)':s.leading_partial, 'Trailing partial (a/6)':s.trailing_partial}, path(s.points).length ? undefined : s.centroid, path(s.points));
        }
    }
    for (const [i,s] of records(frame.freeFaultStrips).entries()) {
        add('Free strip ' + i, 'Free strip centroids', s, {'State':s.state,'Plane':s.plane,'Variant':s.variant,'Bonds':s.n_bonds,'Fault content':s.fault_content}, s.centroid);
    }
    for (const [i,s] of records(frame.faultStructures).entries()) {
        add('Three-face structure ' + i, 'Three-face apices', s, {'Edge records':s.lines,'Height (layers)':s.height_layers,'Bonds':s.fault_bonds,'Vacancies':s.vacancies,'Interstitials':s.interstitials}, s.apex);
        const corners = fields(s.predicted_base).corners;
        if (Array.isArray(corners) && corners.length===3 && corners.every(point))
            add('Predicted base ' + i,'Predicted bases',s,{'Height (layers)':s.height_layers},undefined,[[...corners,corners[0]]]);
    }
    for (const [i,s] of records(frame.faultTetrahedra).entries()) {
        add('Tetrahedron ' + i,'Tetrahedron apices',s,{'State':s.state,'Vacancies':s.vacancies,'Edge length (Å)':s.edge_length},s.apex);
        for (const [n,e] of records(s.edges).entries()) {
            // the junction record of this edge (same end points) carries its support and circuit readings
            const same = (a: unknown, b: unknown) => Array.isArray(a) && Array.isArray(b) && a.length === 2 && b.length === 2 &&
                (a as Point[]).every((p, k) => p.every((x, d) => Math.abs(x - (b as Point[])[k][d]) < 1e-6));
            const q = records(frame.rimJunctions).findIndex(j => j.kind === 'tetrahedron_edge' && same(j.points, e.points));
            add('Tetrahedron ' + i + ' · edge ' + n,'Tetrahedron edges',e,
                {'Kind':e.kind,'Signed b (a/6)':e.burgers_a6,'Length (Å)':e.length, ...(q >= 0 ? tetrahedronEdgeRows(frame, q) : {})},
                undefined,path(e.points),String(e.type ?? ''));
        }
    }
    return result;
}
