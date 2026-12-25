import { CatmullRomCurve3, Vector3 } from 'three';
import type { CascadeVizData, Loop } from '../types';
import type { CompactReading, Evidence, Fields, Point } from './fccEvidence';

function vector(v: unknown): v is Point {
    return Array.isArray(v) && v.length === 3 && v.every(Number.isFinite);
}

function shockley(v: unknown): v is Point {
    return vector(v) && v.map(Math.abs).sort().join(',') === '1,1,2';
}

function shift(p: Point, axis: Point, distance: number): Point {
    return [p[0] + axis[0]*distance, p[1] + axis[1]*distance, p[2] + axis[2]*distance];
}

function unit(v: Point): Point | undefined {
    const n = Math.hypot(...v);
    if (n > 1e-9) return [v[0]/n, v[1]/n, v[2]/n];
}

interface JunctionEnds {
    points: [Point, Point];
    source: 'bond-supported' | 'registry estimate' | 'candidate' | 'inner flanks';
}

function useFieldCenter(j: Fields, requested: boolean): boolean {
    return requested && j.kind==='meeting' && j.type==='1/3<100>' && j.state==='inferred'
        && !j.resolved_points && vector(j.facingJumpCenter);
}
function junctionEnds(j: Fields, candidateScale: number, padding: number, field: boolean, banks: boolean): JunctionEnds | undefined {
    if (j.kind !== 'meeting') return;
    if (Array.isArray(j.resolved_points)) {
        const ends = j.resolved_points;
        if (ends.length === 2 && vector(ends[0]) && vector(ends[1]))
            return {points:[ends[0], ends[1]], source:'bond-supported'};
        return;
    }
    const registry=j.stacking_support as Fields | undefined;
    if (j.state==='junction' && j.local_support==='stacking_registry' && registry?.reading==='same') {
        const runs=registry.estimated_spans;
        if (Array.isArray(runs) && runs.length===1) {
            const points=runs[0]?.points;
            if (Array.isArray(points) && points.length===2 && vector(points[0]) && vector(points[1]))
                return {points:[points[0],points[1]],source:'registry estimate'};
        }
        // A site with multiple separated intervals has no single pair of ends for anchoring.
        return;
    }
    if (!['inferred','junction'].includes(String(j.state)) || !vector(j.position) ||
        !vector(j.line_direction) || !vector(j.burgers_a6) || typeof j.length !== 'number' ||
        !Number.isFinite(j.length) || j.length <= 0) return;
    const flanks=j.facingTransitionEnds;
    if(banks && useFieldCenter(j,field) && Array.isArray(flanks) && flanks.length===2 && vector(flanks[0]) && vector(flanks[1]))
        return {points:[flanks[0],flanks[1]],source:'inner flanks'};
    const axis = unit(j.line_direction);
    const half=candidateScale*Math.max(0,j.length-padding)/2;
    const center=useFieldCenter(j,field) ? j.facingJumpCenter as Point : j.position;
    if (axis) return {points:[shift(center,axis,-half), shift(center,axis,half)], source:'candidate'};
}

type SideModel = 'spread' | 'supported' | 'explore';

interface RimPair {
    paths: Point[][];
    anchors: string[];
    drawingPaths?: Point[][];
    joinedNodes?: string[];
    paired: boolean;
    sideEvidence?: string;
}

// Work on the same closed spline as the parent contour. Locate the boundary
// between sides by projecting their shared junction, or halfway between
// their projected side centroids when no unique junction is recorded.
function rimPairs(loop: Loop, frame: CascadeVizData, candidateScale: number, padding: number, field: boolean, banks: boolean, model: SideModel, compactEdges: Evidence[], compactAtBlue: Map<Fields,CompactReading[]>): Map<number,RimPair> {
    const evidenceOnly=model!=='explore';
    const pairs = new Map<number,RimPair>();
    const sides = loop.glideSides?.sides ?? [];
    if (!sides.some(eligible) || !loop.points?.every(vector) || loop.points.length < 4) return pairs;
    const box = frame.boxSize;
    const periodic = !frame.cellCorners && box?.every(n=>Number.isFinite(n) && n>0);
    function delta(x: number, k: number) {
        return periodic ? x-box[k]*Math.round(x/box[k]) : x;
    }
    const vertices = [new Vector3(...loop.points[0])];
    for (let i=1;i<loop.points.length;i++) {
        const step = loop.points[i].map((v,k)=>delta(v-loop.points[i-1][k],k));
        vertices.push(vertices[i-1].clone().add(new Vector3(...step)));
    }
    if (vertices[0].distanceTo(vertices[vertices.length-1]) >= 1) return pairs;
    const curve = new CatmullRomCurve3(vertices.slice(0,-1),true,'catmullrom',0.5);
    const steps = Math.min(1024,Math.max(96,vertices.length*6));
    const rim = curve.getSpacedPoints(steps).slice(0,-1);
    function station(p: Point) {
        let best=Infinity, index=0;
        rim.forEach((r,k)=>{
            const dist=delta(r.x-p[0],0)**2+delta(r.y-p[1],1)**2+delta(r.z-p[2],2)**2;
            if (dist<best) { best=dist; index=k; }
        });
        return index;
    }
    const sideEvidence = new Map<number,string>();
    function registryConflict(j: Fields, index: number) {
        const r=j.stacking_support as Fields|undefined;
        const c=frame.fccClosure?.record?.[index] as Fields|undefined;
        return r?.reading==='same' || c?.reading==='matches' || !!j.resolved_points;
    }
    // A compact rim interval can coexist with a candidate site. A resolved
    // junction, a fault registry reading, or a circuit for another vector
    // takes precedence over this geometric interpretation.
    function permitsCompactAtBlue(j: Fields, index: number) {
        if (j.kind!=='meeting' || !['inferred','weak'].includes(String(j.state)) ||
            !['bonds_apart','below_threshold','integrated_only'].includes(String(j.local_support)) ||
            j.resolved_points || Number(j.resolved_length)>0 || Array.isArray(j.facingTransitionEnds) ||
            (j.stacking_support as Fields|undefined)?.reading!=='silent') return false;
        const parent=loop.orientFull;
        if (!vector(parent)) return false;
        const sameParent=(v:unknown)=>vector(v) && [1,-1].some(sign=>v.every((n,k)=>n===sign*3*parent[k]));
        for (const readings of [frame.fccClosure?.record,frame.fccClosure?.resolved]) {
            const reading=readings?.[index] as Fields|undefined;
            if (!reading) continue;
            if (reading.reading==='matches' || (reading.circuit_b6 && !sameParent(reading.circuit_b6)) ||
                (Array.isArray(reading.path_vectors_a6) && reading.path_vectors_a6.some(v=>!sameParent(v)))) return false;
        }
        return true;
    }
    const contacts = (frame.rimJunctions ?? []).flatMap((j,index)=>{
        if (!vector(j.position) || !Array.isArray(j.sides)) return [];
        const linked=j.sides.filter(s=>Array.isArray(s?.loop) && String(s.loop[0])===String(loop.clusterId)
            && s.loop[1]===loop.loopIndex);
        const ids=linked.map(s=>s.side);
        if (j.kind==='meeting') {
            const registry=j.stacking_support as Fields | undefined;
            const registered=j.state==='junction' && j.local_support==='stacking_registry' && registry?.reading==='same';
            for (const link of linked) {
                // rim_fault.CLEAN_MIN_BONDS: six nonshared, half-step facing bonds.
                // This is evidence on this strip, even if the other strip ends elsewhere.
                if (registered) sideEvidence.set(link.side,'Matching stacking registry at J'+(j.line ?? index));
                else if (!sideEvidence.has(link.side) && Number.isInteger(link.facing_fault_bonds) && link.facing_fault_bonds>=6)
                    sideEvidence.set(link.side,link.facing_fault_bonds+' qualifying facing bonds on this strip at J'+(j.line ?? index));
            }
        }
        return ids.length ? [{ids, record:j, permitsCompact:permitsCompactAtBlue(j,index), blue:/[<⟨]100[>⟩]/.test(String(j.type)), rimAt:projectedStation(j.position), confirmed:j.type!=='1/2<110>' && (j.state==='junction' || registryConflict(j,index)), family:String(j.type), state:String(j.state), at:station(j.position), localCenter:useFieldCenter(j,field), name:"J"+String(j.line ?? index)+(useFieldCenter(j,field) ? " (local field)" : ""), ends:junctionEnds(j,candidateScale,padding,field,banks)}] : [];
    });
    const centers = sides.flatMap((s,i)=>vector(s.centroid) ? [{i,at:station(s.centroid)}] : [])
        .sort((a,b)=>a.at-b.at);
    if (centers.length<2 || new Set(centers.map(c=>c.at)).size!==centers.length) return pairs;
    const ahead = (a: number,b: number)=>(b-a+steps)%steps;
    const anchors = new Map<number,{name:string; ends:JunctionEnds}>();
    const pointContacts:{boundary:number;site:Point;label:string}[]=[];
    const bounds = centers.map((c,k)=>{
        const next = centers[(k+1)%centers.length];
        const gap = ahead(c.at,next.at);
        const hits = contacts.filter(j=>j.ids.includes(c.i) && j.ids.includes(next.i)
            && ahead(c.at,j.at)<=gap);
        // A candidate and a measured span can link the same two strips.
        // Anchor to the measured ends only if every competing record is unresolved.
        const supportedHits=hits.filter(h=>h.confirmed || h.ends && h.ends.source!=='candidate');
        const hit=hits.length===1 ? hits[0] : evidenceOnly && supportedHits.length===1 &&
            supportedHits[0].ends?.source==='bond-supported' ? supportedHits[0] : undefined;
        if (hit) {
            const j=hit.record;
            if (model==='spread' && Number.isFinite(frame.latticeConst) && frame.latticeConst>0 &&
                j.kind==='meeting' && (hit.blue || j.type==='1/2<110>') &&
                vector(j.position) && !j.resolved_points && !(Number(j.resolved_length)>0) &&
                !j.facingTransitionEnds && j.local_support!=='stacking_registry' &&
                !((j.stacking_support as {estimated_spans?:unknown[]}|undefined)?.estimated_spans?.length) &&
                !contacts.some(other=>other!==hit && other.record.line!=null && other.record.line===j.line)) {
                pointContacts.push({boundary:k,site:j.position,label:'J'+String(j.line ?? frame.rimJunctions?.indexOf(j))});
            }
            if (hit.ends && (!evidenceOnly || hit.ends.source !== 'candidate' || hit.localCenter)) {
                anchors.set(k,{name:hit.name, ends:hit.ends});
            }
            return hit.at;
        }
        return centers.length===sides.length ? (c.at+Math.round(gap/2))%steps : undefined;
    });
    // A midpoint between strip centroids is only an estimate of the switch.
    // Prefer the nearest measured cell edge within one bond sampling radius
    // when a single interval is available. Never bridge two disjoint runs.
    function projectedStation(p: Point) {
        let best=Infinity, at=0;
        for (let i=0;i<steps;i++) {
            const offset=new Vector3(...p.map((v,k)=>delta(v-rim[i].getComponent(k),k)));
            const step=rim[(i+1)%steps].clone().sub(rim[i]);
            const t=Math.max(0,Math.min(1,offset.dot(step)/(step.lengthSq()||1)));
            const d=offset.addScaledVector(step,-t).lengthSq();
            if (d<best) {best=d; at=(i+t)%steps;}
        }
        return at;
    }
    const compactRuns=(model==='spread' && loop.burgersType==='1/2<110>' ? loop.glideSides?.compact_runs ?? [] : [])
        .flatMap((run,index)=>{
            if (!Array.isArray(run.points) || run.points.length<2 || !run.points.every(vector)) return [];
            const points=run.points as Point[];
            const start=projectedStation(points[0]), end=projectedStation(points[points.length-1]);
            const extent=ahead(start,end);
            return extent>1e-8 && extent<steps-1e-8 ? [{run,index,points,start,end,extent}] : [];
        });
    const resolution=frame.latticeConst/Math.SQRT2;
    const sampleLength=curve.getLength()/steps;
    for (let k=0;k<centers.length;k++) {
        const bound=bounds[k], left=centers[k], right=centers[(k+1)%centers.length];
        if (bound==null || contacts.some(j=>j.ids.includes(left.i) && j.ids.includes(right.i))) continue;
        const gap=ahead(left.at,right.at);
        const nearby=compactRuns.filter(({start,end,extent})=>
            ahead(left.at,start)>0 && ahead(left.at,start)+extent<gap &&
            (ahead(start,bound)<=extent || Math.min(ahead(bound,start),ahead(end,bound))*sampleLength<=resolution));
        if (nearby.length!==1) continue;
        const {start,end,extent}=nearby[0];
        if (ahead(start,bound)>extent) {
            const nearest=(ahead(bound,start)<ahead(end,bound) ? Math.ceil(start) : Math.floor(end))%steps;
            if (ahead(start,nearest)<=extent) bounds[k]=nearest;
        }
    }
    const supported = (boundary: number) => {
        const ends = anchors.get(boundary)?.ends;
        return !!ends && ends.source!=='candidate' && new Vector3(...ends.points[0]).distanceToSquared(new Vector3(...ends.points[1]))>1e-12;
    };
    const arcs = centers.map((c,k)=>{
        const s = sides[c.i], start=bounds[(k+centers.length-1)%centers.length], end=bounds[k];
        if (!eligible(s) || start==null || end==null || start===end || !vector(s.plane)) return;
        const normal=new Vector3(...s.plane);
        const parentB=new Vector3(...s.leading_partial).add(new Vector3(...s.trailing_partial));
        // Give both rails consistent spatial ordering independent of side slip sense.
        if ((parentB.toArray().find(n=>n!==0) ?? 0)<0) parentB.negate();
        const paths: Point[][]=[[],[]];
        let previous: Vector3 | undefined;
        for(let n=0;n<=ahead(start,end);n++){
            const t=(start+n)%steps, tangent=curve.getTangentAt(t/steps);
            const across=normal.clone().cross(tangent);
            if (across.lengthSq()<1e-12) return;
            across.normalize();
            if (across.dot(previous ?? parentB)<0) across.negate();
            previous=across;
            for (let rail=0;rail<2;rail++)
                paths[rail].push(rim[t].clone().addScaledVector(across,(rail-.5)*s.equivalent_width).toArray());
        }
        const paired = s.state !== 'compact' && (model!=='supported' || s.state === 'ribbon' || sideEvidence.has(c.i) ||
            supported((k+centers.length-1)%centers.length) || supported(k));
        pairs.set(c.i,{paths,anchors:[],paired,sideEvidence:sideEvidence.get(c.i)});
        return paths;
    });
    // Adjacent modeled arcs share a midpoint transition at the junction. The
    // interiors retain the full side-specific width and the rims remain continuous.
    for(let k=0;k<arcs.length;k++){
        const before=arcs[k], after=arcs[(k+1)%arcs.length];
        if(!before || !after) continue;
        const ends=before.map(path=>new Vector3(...path[path.length-1]));
        const starts=after.map(path=>new Vector3(...path[0]));
        const flip=ends[0].distanceToSquared(starts[1])<ends[0].distanceToSquared(starts[0]);
        for(let i=0;i<2;i++){
            const j=flip ? 1-i : i;
            // At a compact boundary without measured endpoints, keep the narrow pair
            // at its saved width; the neighbouring side meets those same ends.
            const compactBefore=sides[centers[k].i].state==='compact';
            const compactAfter=sides[centers[(k+1)%centers.length].i].state==='compact';
            const join=(compactBefore!==compactAfter ? (compactBefore ? ends[i] : starts[j]) : ends[i].lerp(starts[j],.5)).toArray();
            before[i][before[i].length-1]=join;
            after[j][0]=join;
        }
    }
    // Anchor each shared rim boundary to the two ends of its own junction.
    // Use the parent curvature between the boundaries. A boundary without a
    // usable span retains its equivalent-width endpoints.
    for (const [k,paths] of arcs.entries()) {
        if (!paths) continue;
        const first=(k+centers.length-1)%centers.length;
        const mergesAt = (neighbour: number) => evidenceOnly && pairs.get(centers[neighbour].i)?.paired === false;
        const mergeStart = mergesAt(first), mergeEnd = mergesAt((k+1)%centers.length);
        if (!anchors.has(first) && !anchors.has(k) && !mergeStart && !mergeEnd) continue;
        const last=paths[0].length-1;
        const pair=pairs.get(centers[k].i)!;
        function offsets(boundary:number, sample:number, merge:boolean) {
            const rails=paths!.map(p=>new Vector3(...p[sample]));
            const center=rails[0].clone().lerp(rails[1],.5);
            const anchor=anchors.get(boundary);
            if (!anchor) return rails.map(p=>merge ? new Vector3() : p.sub(center));
            const ends=anchor.ends.points.map(p=>new Vector3(...p.map((x,i)=>delta(x-center.getComponent(i),i))));
            // Preserve which rail is on each side of the rim, regardless of
            // the line sense used to store the junction.
            if (ends[1].clone().sub(ends[0]).dot(rails[1].clone().sub(rails[0]))<0) ends.reverse();
            pair.anchors.push(anchor.name+' · '+anchor.ends.source+' · '+ends[0].distanceTo(ends[1]).toFixed(2)+' Å');
            if (evidenceOnly && anchor.ends.source==='candidate') {
                const midpoint=ends[0].clone().lerp(ends[1],.5);
                // A jump centroid locates the pair laterally. Its footprint has
                // no measured axial endpoints; use the local rail offsets for width.
                if (model==='spread' && pair.paired && !merge)
                    return rails.map(p=>p.sub(center).add(midpoint));
                return [midpoint,midpoint];
            }
            return ends;
        }
        const startOffset=offsets(first,0,mergeStart), endOffset=offsets(k,last,mergeEnd);
        // A ribbon joining two merged sides closes at both ends. Keep the
        // recorded width in the middle instead of collapsing the entire ribbon.
        const closesAtBothEnds=evidenceOnly && pair.paired &&
            startOffset[0].distanceToSquared(startOffset[1])<1e-12 &&
            endOffset[0].distanceToSquared(endOffset[1])<1e-12;
        for (let n=0;n<=last;n++) {
            const center=new Vector3(...paths[0][n]).lerp(new Vector3(...paths[1][n]),.5);
            for (let rail=0;rail<2;rail++) {
                const t=n/last, offset=startOffset[rail].clone().lerp(endOffset[rail],t);
                if (closesAtBothEnds) {
                    const widthOffset=new Vector3(...paths[rail][n]).sub(center);
                    offset.addScaledVector(widthOffset,4*t*(1-t));
                }
                paths[rail][n]=center.clone().add(offset).toArray();
            }
        }
    }
    // Clip the paired rails at the boundaries of the sampled cells, including
    // intervals wholly inside a glide side. The perfect pipe uses the original
    // bond-cell coordinates; projection only partitions the modeled rails.
    type Cut = {start:number; end:number; first:Vector3; last:Vector3};
    const cuts = new Map<RimPair,Cut[]>();
    const accepted=new Map<number,Evidence>();
    const links=new Map<number,{next:number; path:Point[]; length:number; peak:number; planes:unknown[]}>();
    const runCount=loop.glideSides?.compact_runs?.length ?? 0;
    const bridges=compactRuns.flatMap(left=>{
        const run=left.run.bridge_to_next as Fields | undefined;
        const right=compactRuns.find(r=>r.index===(left.index+1)%runCount);
        if (!run || !right || left===right || !Array.isArray(run.points) || run.points.length<2 ||
            !run.points.every(vector) || run.points.length!==Number(run.cells)+1 || !(Number(run.min_bonds)>=3) ||
            run.transverse_limit!==0.5 || typeof run.max_transverse_fraction!=='number' ||
            !(run.max_transverse_fraction>=0 && run.max_transverse_fraction<run.transverse_limit)) return [];
        const points=run.points as Point[];
        const coincides=(a:Point,b:Point)=>a.every((v,k)=>Math.abs(delta(v-b[k],k))<1e-6);
        if (!coincides(points[0],left.points.at(-1)!) || !coincides(points.at(-1)!,right.points[0])) return [];
        const extent=ahead(left.end,right.start);
        return extent>1e-8 ? [{run,index:left.index,points,start:left.end,extent,next:right.index}] : [];
    });
    const samePoint=(a:Point,b:Point)=>a.every((v,k)=>Math.abs(delta(v-b[k],k))<1e-6);
    const onArc=(start:number,extent:number,at:number)=>ahead(start,at)<=extent+1e-8 || ahead(at,start)<1e-8;
    function fieldConflict(site:typeof contacts[number],points:Point[]) {
        // Stations alone collapse a lateral offset. Keep all corroborated
        // junctions protected. An uncorroborated candidate outside the bond
        // sampling volume has no local measurement on this interval.
        if (!site.permitsCompact || site.confirmed || !vector(site.record.position)) return true;
        const position=site.record.position;
        return points.slice(1).some((end,i)=>{
            const start=points[i], step=new Vector3(...end.map((v,k)=>delta(v-start[k],k)));
            const offset=new Vector3(...position.map((v,k)=>delta(v-start[k],k)));
            const t=Math.max(0,Math.min(1,offset.dot(step)/(step.lengthSq()||1)));
            return offset.addScaledVector(step,-t).length()<=frame.latticeConst;
        });
    }
    const fieldEdges:Evidence[]=[];
    type Interval={run:Fields;index:number;points:Point[];start:number;extent:number;next?:number;field?:boolean};
    function* intervals():Generator<Interval> {
        yield* compactRuns;
        yield* bridges;
        if (model!=='spread' || loop.burgersType!=='1/2<110>') return;
        const occupied=[...compactRuns,...bridges.filter(r=>links.has(r.index))];
        const ends=[...accepted.values()].flatMap(e=>[e.paths[0][0],e.paths[0].at(-1)!]);
        for (const run of loop.glideSides?.compact_field_runs ?? []) {
            const extension=run.extension_from==='start' || run.extension_from==='end';
            if (!Array.isArray(run.points) || run.points.length<(run.bracketed===true || extension ? 2 : 3) || !run.points.every(vector) ||
                !Number.isInteger(run.min_plane_bonds) || Number(run.min_plane_bonds)<3) continue;
            const points=run.points as Point[];
            const chunks:Point[][]=[];
            let chunk:Point[]|undefined;
            for (let i=0;i<points.length-1;i++) {
                const start=projectedStation(points[i]), end=projectedStation(points[i+1]), extent=ahead(start,end);
                const mid=(start+extent/2)%steps;
                if (extent<1e-8 || extent>=steps/2 || occupied.some(r=>onArc(r.start,r.extent,mid)) ||
                    contacts.some(j=>onArc(start,extent,j.rimAt) && fieldConflict(j,[points[i],points[i+1]]))) {chunk=undefined;continue;}
                if (!chunk) {chunk=[points[i]];chunks.push(chunk);}
                chunk.push(points[i+1]);
            }
            for (const pts of chunks) {
                // Accept either an existing compact anchor or independently
                // parent-directed samples on both planes inside this chunk.
                if (run.bracketed===true && (pts.length!==points.length ||
                    ![pts[0],pts.at(-1)!].every(tip=>ends.some(p=>samePoint(p,tip))))) continue;
                if (extension) {
                    const tip=run.extension_from==='start' ? pts[0] : pts.at(-1)!;
                    const anchor=run.extension_from==='start' ? points[0] : points.at(-1)!;
                    if (!samePoint(tip,anchor) || !ends.some(p=>samePoint(p,anchor))) continue;
                }
                const anchored=ends.some(p=>samePoint(p,pts[0]) || samePoint(p,pts.at(-1)!));
                const firstIndex=points.indexOf(pts[0]);
                const independent=run.independent_from;
                const disjoint=pts.length>=3 && Array.isArray(independent) && independent.length===points.length-1 &&
                    independent.slice(firstIndex,firstIndex+pts.length-1).some((prior,offset)=>
                        Number.isInteger(prior) && prior>=firstIndex && prior<firstIndex+offset);
                const deficits=run.undersampled_at;
                const replicated=Array.isArray(deficits) && new Set(deficits.filter(i=>Number.isInteger(i) &&
                    i>=firstIndex && i<firstIndex+pts.length-1)).size>=2;
                if (run.two_plane_limb===true && (pts.length!==points.length || !disjoint || !replicated)) continue;
                if (!anchored && !(disjoint && replicated)) continue;
                const start=projectedStation(pts[0]), extent=ahead(start,projectedStation(pts.at(-1)!));
                if (extent>1e-8) yield {run,index:-1,points:pts,start,extent,field:true};
            }
        }
    }
    // Strict patches, supported bridges, then additional collective intervals.
    for (const interval of intervals()) {
        const {run,index,points,start,extent}=interval;
        const bridge=interval.next!==undefined ? interval.next : undefined;
        if (bridge!==undefined && (!accepted.has(index) || !accepted.has(bridge))) continue;
        const competing=contacts.filter(j=>onArc(start,extent,j.rimAt) && (!interval.field || fieldConflict(j,points)));
        if ((bridge!==undefined || interval.field) && competing.length) continue;
        const blueSites=competing.filter(j=>j.blue);
        const length=points.slice(1).reduce((sum,p,i)=>
            sum+Math.hypot(...p.map((v,k)=>delta(v-points[i][k],k))),0);
        const compactReadings:CompactReading[]=[];
        if (blueSites.length) {
            for (const site of blueSites) {
                const entry={length,counted:false};
                const spans=compactAtBlue.get(site.record) ?? [];
                spans.push(entry);
                compactReadings.push(entry);
                compactAtBlue.set(site.record,spans);
            }
            // Require replication along the rim and at least one bond spacing
            // of coverage. Multiple records can describe the same physical J.
            const replicated=Number.isInteger(run.cells) && Number(run.cells)>=2 &&
                points.length===Number(run.cells)+1 && Number(run.min_bonds)>=3 && length>=resolution;
            const protectedSite=blueSites.some(site=>contacts.some(other=>other.blue &&
                (other===site || (site.record.line!=null && other.record.line===site.record.line)) && !other.permitsCompact));
            if (!replicated || protectedSite) continue;
        }
        if (competing.some(j=>j.confirmed)) continue;
        const affected:{pair:RimPair;from:number;to:number}[]=[];
        let covered=0;
        for (let k=0;k<centers.length;k++) {
            const sideStart=bounds[(k+centers.length-1)%centers.length], sideEnd=bounds[k];
            if (sideStart==null || sideEnd==null) continue;
            const span=ahead(sideStart,sideEnd), pair=pairs.get(centers[k].i);
            const offset=ahead(sideStart,start);
            for (const from of [offset-steps,offset]) {
                const to=from+extent;
                if (to < -1e-8 || from > span+1e-8 || !pair?.paired) continue;
                const s=sides[centers[k].i];
                const b=new Vector3(...s.leading_partial as Point).add(new Vector3(...s.trailing_partial as Point));
                const parent=loop.orientFull;
                if (!vector(parent) || ![1,-1].some(sign=>parent.every((v,i)=>3*sign*v===b.getComponent(i)))) continue;
                affected.push({pair,from,to});
                covered+=Math.max(0,Math.min(span,to)-Math.max(0,from));
            }
        }
        if (Math.abs(covered-extent)>1e-6) continue;
        // Use the same periodic image as the rim's unwrapped contour.
        const origin=rim[Math.floor(start)%steps];
        const path:Point[]=[];
        for (const p of points) {
            const ref=path.at(-1) ?? origin.toArray();
            path.push(p.map((v,i)=>periodic ? v-box[i]*Math.round((v-ref[i])/box[i]) : v) as Point);
        }
        const first=new Vector3(...path[0]), last=new Vector3(...path[path.length-1]);
        for (const {pair,from,to} of affected) {
            const entry={start:from,end:to,first,last};
            if (cuts.has(pair)) cuts.get(pair)!.push(entry);
            else cuts.set(pair,[entry]);
        }
        for (const entry of compactReadings) entry.counted=true;
        const labels=competing.map(j=>j.name+' · '+j.family+' · '+j.state);
        if (bridge!==undefined) {
            links.set(index,{next:bridge,path,length,peak:Number(run.max_transverse_fraction),planes:Array.isArray(run.field_planes) ? run.field_planes : []});
            continue;
        }
        if (interval.field) {
            fieldEdges.push({title:'Loop '+loop.loopIndex+' · collective perfect segment',family:'1/2<110>',
                layer:'Local perfect segments',paths:[path],record:run,
                recoveredPaths:run.two_plane_limb===true ? [path] : undefined,
                rows:[['Evidence','Parent-directed slip on both glide planes across the second-neighbour shell.'],
                      ['Fault checks','No local complete-site half-step shear or matching pair of reversed glide-plane faces.'],
                      ...(run.two_plane_limb ? [['Patch support','Continuous parent-directed slip on both planes with independent end samples and repeated gaps in nearest-neighbour coverage.'] as [string,string]] : []),
                      ...(run.two_plane_limb && typeof run.min_parent_share==='number' ?
                          [['Minimum parent share',(100*run.min_parent_share).toFixed(2)+'% of parent + strongest Shockley projection on either plane (equal at 50%).'] as [string,string]] : []),
                      ['Sampling radius (Å)',frame.latticeConst.toFixed(2)],
                      ['Minimum sampled bonds per plane in source interval',String(run.min_plane_bonds)],
                      ['Collective-field length (Å)',length.toFixed(2)]]});
            continue;
        }
        const edge:Evidence={title:'Loop '+loop.loopIndex+' · '+(labels.length ? competing[0].name : 'rim interval '+(index+1))+' · local perfect segment',
            layer:'Local perfect segments',family:'1/2<110>',record:run,paths:[path],
            rows:[['Evidence','Local bond jumps favor the parent direction on both glide families.'],
                ['Rim cells',String(run.cells)],['Minimum qualifying bonds per cell',String(run.min_bonds)],
                ...(blueSites.length ? [['Junction interpretation','Repeated compact readings across at least one nearest-neighbour spacing. The blue site remains a candidate.'] as [string,string]] : []),
                ['Compact-supported length (Å)',length.toFixed(2)],['Endpoints','Saved compact rim-cell boundaries.'],
                ...labels.map((label):[string,string]=>['Competing junction',label])]};
        accepted.set(index,edge);
    }
    const firstLocal=compactEdges.length;
    const followers=new Set([...links.values()].map(link=>link.next));
    const visited=new Set<number>();
    // Start at the head of each chain. The second pass also handles a closed rim.
    for (const index of [...accepted.keys()].sort((a,b)=>Number(followers.has(a))-Number(followers.has(b)))) {
        if (visited.has(index)) continue;
        const edge=accepted.get(index)!;
        compactEdges.push(edge);
        visited.add(index);
        if (!links.has(index)) continue;
        const joined=[...edge.paths[0]];
        function append(path:Point[]) {
            for (const p of path.slice(1)) {
                const prev=joined[joined.length-1];
                joined.push(p.map((v,k)=>prev[k]+delta(v-prev[k],k)) as Point);
            }
        }
        let at=index, added=0, bridgeCount=0, peak=0;
        const members=[edge];
        const bridgePlanes:unknown[]=[];
        while (links.has(at)) {
            const link=links.get(at)!;
            append(link.path);
            bridgePlanes.push(...link.planes);
            peak=Math.max(peak,link.peak);
            added+=link.length;
            bridgeCount++;
            at=link.next;
            if (visited.has(at)) break;
            visited.add(at);
            const member=accepted.get(at)!;
            append(member.paths[0]);
            members.push(member);
        }
        const total=joined.slice(1).reduce((sum,p,i)=>sum+Math.hypot(...p.map((v,k)=>v-joined[i][k])),0);
        edge.record={...edge.record,field_planes:[...members.flatMap(e=>Array.isArray(e.record.field_planes) ? e.record.field_planes : []),...bridgePlanes]};
        edge.paths=[joined];
        edge.title='Loop '+loop.loopIndex+' · joined perfect segment';
        edge.rows=[
            ['Evidence','Between compact patches the mean jump favors the parent on each glide plane in every sampled cell.'],
            ['Compact patches',String(members.length)],['Compact patch length (Å)',(total-added).toFixed(2)],
            ['Joined intervals',String(bridgeCount)],['Modeled joining length (Å)',added.toFixed(2)],
            ['Largest transverse jump in joins',peak.toFixed(3)+' Shockley step (threshold 0.5)'],
            ['Modeled perfect length (Å)',total.toFixed(2)],
            ...members.flatMap(member=>member.rows.filter(([label])=>label==='Competing junction' || label==='Junction interpretation'))];
    }
    if (fieldEdges.length) {
        const edges=[...compactEdges.splice(firstLocal),...fieldEdges];
        const next=edges.map(edge=>edges.findIndex(other=>other!==edge && samePoint(edge.paths[0].at(-1)!,other.paths[0][0])));
        const followers=new Set(next), seen=new Set<number>();
        const order=edges.map((_,i)=>i).sort((i,j)=>Number(followers.has(i))-Number(followers.has(j)));
        for (const head of order) {
            if (seen.has(head)) continue;
            const chain:Evidence[]=[];
            for (let i=head;i!==-1 && !seen.has(i);i=next[i]) {seen.add(i);chain.push(edges[i]);}
            if (chain.length===1) {compactEdges.push(chain[0]);continue;}
            const path:Point[]=[chain[0].paths[0][0]];
            let added=0,total=0;
            for (const edge of chain) {
                for (const p of edge.paths[0].slice(1)) {
                    const prev=path.at(-1)!,step=p.map((v,k)=>delta(v-prev[k],k));
                    const length=Math.hypot(...step);
                    if (fieldEdges.includes(edge)) added+=length;
                    total+=length;
                    path.push(step.map((v,k)=>v+prev[k]) as Point);
                }
            }
            compactEdges.push({...chain[0],paths:[path],recoveredPaths:chain.flatMap(edge=>edge.recoveredPaths ?? []),record:{...chain[0].record,
                field_planes:chain.flatMap(e=>Array.isArray(e.record.field_planes) ? e.record.field_planes : []),
                stations:chain.flatMap(e=>Array.isArray(e.record.stations) ? e.record.stations : [])},title:'Loop '+loop.loopIndex+' · joined perfect segment',
                rows:[['Evidence','Contiguous compact intervals on the saved parent rim.'],
                    ['Compact patches and supported joins (Å)',(total-added).toFixed(2)],['Collective-field length (Å)',added.toFixed(2)],
                    ...(chain.some(e=>e.record.extension_from) ? [['Endpoint estimate','Within one sampling radius of a compact patch. Both planes favour the parent using bonds outside the anchor cell’s sample.'] as [string,string]] : []),
                    ...chain.flatMap(e=>Array.isArray(e.record.stations) ? e.record.stations.flatMap((s,i)=>
                        (s.planes as {plane:number[];bonds:number;parent:number;shockley:number}[]).map(p=>
                            [(e.record.extension_from ? 'Endpoint cell ' : 'Bridge cell ')+(i+1)+' · ('+p.plane.join(' ')+')',p.bonds+' bonds · projected jump sums (Å), perfect '+p.parent.toFixed(2)+', strongest Shockley '+p.shockley.toFixed(2)] as [string,string])) : []),
                    ['Modeled perfect length (Å)',total.toFixed(2)],
                    ...chain.flatMap(e=>e.rows.filter(([k])=>k==='Competing junction' || k==='Junction interpretation' || k==='Patch support' || k==='Minimum parent share'))]});
        }
    }
    for (const [pair,intervals] of cuts) {
        const rails=pair.paths, end=rails[0].length-1;
        const pieces:Point[][]=[];
        let cursor=0, previous:Vector3|undefined;
        function append(stop:number, next?:Vector3) {
            if (stop-cursor<1e-8) return;
            const samples=[cursor];
            for (let n=Math.floor(cursor)+1;n<stop-1e-8;n++) samples.push(n);
            if (previous && next && samples.length===1) samples.push((stop+cursor)/2);
            samples.push(stop);
            for (const rail of rails) {
                pieces.push(samples.map(t=>{
                    const i=Math.floor(t);
                    const point=new Vector3(...rail[i]).lerp(new Vector3(...rail[Math.min(i+1,end)]),t-i);
                    const ds=t-cursor, de=stop-t;
                    if (ds<1e-8 && previous) return previous.toArray();
                    if (de<1e-8 && next) return next.toArray();
                    // A cut may taper its own arc only. Preserve the node shared
                    // with an uncut neighbouring arc at the other boundary.
                    const reach=previous && next ? resolution/sampleLength : Math.min(resolution/sampleLength,stop-cursor);
                    const w0=previous ? Math.max(0,1-ds/reach) : 0;
                    const w1=next ? Math.max(0,1-de/reach) : 0;
                    if (previous && next && w0 && w1) {
                        const transition=previous.clone().lerp(next,ds/(ds+de));
                        point.lerp(transition,Math.max(w0,w1));
                    } else if (previous && w0) point.lerp(previous,w0);
                    else if (next && w1) point.lerp(next,w1);
                    return point.toArray();
                }));
            }
        }
        for (const cut of intervals.sort((a,b)=>a.start-b.start)) {
            append(Math.max(0,Math.min(cut.start,end)),cut.first);
            cursor=Math.min(end,Math.max(cursor,cut.end));
            previous=cut.last;
        }
        append(end);
        pair.paths=pieces;
    }
    // Point joins belong to the drawing only. Work on paired ends surviving
    // all compact cuts and shared by the two sides of this recorded contact.
    for (const {boundary,site,label} of pointContacts) {
        const right=(boundary+1)%centers.length;
        const leftPair=pairs.get(centers[boundary].i), rightPair=pairs.get(centers[right].i);
        if (!leftPair?.paired || !rightPair?.paired || !leftPair.paths.length || !rightPair.paths.length) continue;
        const leftTips=leftPair.paths.slice(-2).map(p=>new Vector3(...p.at(-1)!));
        const rightTips=rightPair.paths.slice(0,2).map(p=>new Vector3(...p[0]));
        const sameTip=(a:Vector3,b:Vector3)=>a.distanceToSquared(b)<1e-12;
        const [a,b]=leftTips, [c,d]=rightTips;
        if (sameTip(a,b) || !((sameTip(a,c) && sameTip(b,d)) || (sameTip(a,d) && sameTip(b,c)))) continue;
        const mid=a.clone().lerp(b,.5);
        const node=mid.clone().add(new Vector3(...site.map((v,k)=>delta(v-mid.getComponent(k),k))));
        // Each shared rail end must reach this saved site within one FCC bond.
        // Rail-to-rail width alone does not locate either rail relative to J.
        if (leftTips.some(t=>t.distanceTo(node)>resolution)) continue;
        for (const [pair,atStart] of [[leftPair,false],[rightPair,true]] as const) {
            pair.drawingPaths ??= pair.paths.map(path=>path.slice());
            (pair.joinedNodes ??= []).push(label);
            for (let rail=0;rail<2;rail++) {
                const idx=(atStart ? 0 : pair.paths.length-2)+rail;
                const path=pair.paths[idx], drawn=pair.drawingPaths[idx];
                const tip=atStart ? 0 : path.length-1, step=atStart ? 1 : -1;
                const move=node.clone().sub(new Vector3(...path[tip]));
                const length=path.slice(1).reduce((total,p,i)=>total+new Vector3(...p).distanceTo(new Vector3(...path[i])),0);
                const reach=Math.min(2*resolution,length/2);
                if (reach<=0) continue;
                let walked=0;
                for (let i=tip;i>=0 && i<path.length;i+=step) {
                    const p=new Vector3(...path[i]);
                    if (i!==tip) walked+=p.distanceTo(new Vector3(...path[i-step]));
                    if (walked>=reach) break;
                    const t=walked/reach;
                    drawn[i]=p.addScaledVector(move,(1-t)*(1-t)*(1+2*t)).toArray();
                }
            }
        }
    }
    return pairs;
}

function eligible(s: Fields): s is Fields & {equivalent_width:number;leading_partial:Point;trailing_partial:Point} {
    return ['compact','spread','ribbon'].includes(String(s.state)) && typeof s.equivalent_width==='number'
        && Number.isFinite(s.equivalent_width) && s.equivalent_width>0 && shockley(s.leading_partial)
        && shockley(s.trailing_partial) && vector(s.plane) && vector(s.centroid);
}

function sideKey(cluster: unknown, loop: unknown, side: unknown): string {
    return JSON.stringify([String(cluster),loop,side]);
}

export function splitDisplay(frame: CascadeVizData, candidateScale = 1, bondCenters = false, field = false, banks = false, interpretation: SideModel | boolean = 'explore') {
    const model=typeof interpretation==='boolean' ? (interpretation ? 'supported' : 'explore') : interpretation;
    const evidenceOnly=model!=='explore';
    // rim_fault._junctions includes one nearest-neighbour spacing in candidate length.
    const padding=bondCenters && frame.latticeConst>0 && Number.isFinite(frame.latticeConst) ? frame.latticeConst/Math.SQRT2 : 0;
    if (!Number.isFinite(candidateScale) || candidateScale<=0 || candidateScale>1) candidateScale=1;
    const edges: Evidence[] = [];
    const replaced = new Set<Loop>();
    const bySide = new Map<string,Evidence>();
    const compactAtBlue=new Map<Fields,CompactReading[]>();
    if (frame.structure !== 'fcc') return {edges,replaced,compactAtBlue};
    for (const loop of frame.loops) {
        const sides = loop.glideSides?.sides ?? [];
        const arcs = rimPairs(loop,frame,candidateScale,padding,field,banks,model,edges,compactAtBlue);
        let count = 0;
        for (const [i,s] of sides.entries()) {
            const pair = arcs.get(i);
            if (!pair) continue;
            const {paths:rails,anchors}=pair;
            const compact=s.state==='compact';
            // The rails are in the same unwrapped cell image. Merge before drawing
            // periodic pieces so the centerline also works across a box boundary.
            const sum = pair.paired ? undefined : new Vector3(...s.leading_partial as Point)
                .add(new Vector3(...s.trailing_partial as Point)).toArray();
            // Only the ideal perfect reaction has a/6 times a permutation of [±3,±3,0].
            // Leave an incompatible record available in the saved contour view.
            if (sum && sum.map(Math.abs).sort().join(',')!=='0,3,3') continue;
            const unresolved=!compact && !pair.paired;
            const paths=!pair.paired ? [rails[0].map((p,k): Point=>[
                (p[0]+rails[1][k][0])/2, (p[1]+rails[1][k][1])/2, (p[2]+rails[1][k][2])/2
            ])] : rails;
            const e: Evidence = {
                title: 'Loop '+loop.loopIndex+' · side '+i+(compact ? ' · compact · merged ½⟨110⟩' : unresolved ? ' · spread · merged ½⟨110⟩' : ' · modeled split · '+s.state),
                layer: sum ? 'Merged perfect sides' : 'Modeled Shockley sides', candidateScale:evidenceOnly ? undefined : candidateScale, innerFlanks:anchors.some(a=>a.includes('inner flanks')), bondCenters:padding>0, localField:anchors.some(a=>a.includes('(local field)')), family:sum ? '1/2<110>' : '1/6<112>', paths, drawingPaths:pair.drawingPaths, joinedNodes:pair.joinedNodes, record:s,
                rows: [
                    ['Geometry',unresolved ? 'Integrated transverse slip supports spreading. One centerline represents this side.' : compact ? 'One merged pipe along the midpoint of the modeled partials' : anchors.length ? 'Modeled rim arcs positioned using linked junction evidence' : 'Parent-rim arcs at the equivalent width'],
                    ...anchors.map((a): [string,string]=>[!pair.paired ? 'Junction span (pipe meets midpoint)' : 'Displayed endpoints',a]),

                    ...(sum ? [['Burgers sum (a/6)', '['+s.leading_partial+'] + ['+s.trailing_partial+'] = ['+sum+'] · ½⟨110⟩'] as [string,string]] : []),
                    ...(pair.sideEvidence ? [['Side evidence',pair.sideEvidence] as [string,string]] : []),
                    ['Field state',String(s.state)], ['Plane',String(s.plane)],
                    ['Width interpretation','Fault area / effective strip length; not a local core separation.'],
                    ['Equivalent width (Å)',Number(s.equivalent_width).toFixed(3)],
                    ['Leading b (a/6)',String(s.leading_partial)],['Trailing b (a/6)',String(s.trailing_partial)],
                    ['Edge assignment',unresolved ? 'Individual core positions are unresolved.' : compact ? 'Both partial vectors describe this compact side; individual cores are unresolved.' : 'The two signed vectors belong to the pair; edge order is unresolved.'],
                ],
            };
            bySide.set(sideKey(loop.clusterId,loop.loopIndex,i),e);
            edges.push(e); count++;
        }
        // Preserve the parent for context when some of its sides have no split reading.
        if (count && count === sides.length) replaced.add(loop);
    }
    // Frank loops: the saved line model of the rim (rim_fault._frank_lines). A split edge is a
    // stair-rod on the loop's sheet and a Shockley partial on the inclined plane; the rest of the
    // rim stays a Frank line. The parent contour is replaced only when an edge is split.
    for (const loop of frame.loops) {
        const lines = (loop.glideSides as Fields | undefined)?.frank_lines as Fields | undefined;
        if ((loop.glideSides as Fields | undefined)?.kind!=='frank' || !lines) continue;
        const list = (v: unknown): Fields[] => Array.isArray(v) ? v.filter(r=>r && Array.isArray((r as Fields).points)
            && ((r as Fields).points as unknown[]).length>=2 && ((r as Fields).points as unknown[]).every(vector)) as Fields[] : [];
        const rods=list(lines.stair_rods), partials=list(lines.shockley), franks=list(lines.frank);
        if (!rods.length) continue;
        const name='Loop '+loop.loopIndex;
        // A junction record exported with its own bond-supported path already draws that stair-rod.
        const drawn=new Set((frame.rimJunctions ?? []).filter(j=>j.kind==='frank_edge' && Array.isArray(j.resolved_points)
            && Array.isArray(j.sides)).flatMap(j=>(j.sides as Fields[]).filter(s=>Array.isArray(s.loop)
            && String((s.loop as unknown[])[0])===String(loop.clusterId) && (s.loop as unknown[])[1]===loop.loopIndex).map(s=>Number(s.side))));
        for (const [k,r] of franks.entries()) edges.push({title:name+' · Frank line '+k,layer:'Frank rim lines',family:'1/3<111>',
            paths:[r.points as Point[]],record:r,rows:[['Geometry','Rim stretch on which no inclined {111} plane is split'],
                ['Burgers family','1/3<111>'],['Length (Å)',Number(r.length).toFixed(3)],['Rim cells',String(r.cells)]]});
        for (const r of rods) {
            if (drawn.has(Number(r.side))) continue;
            edges.push({title:name+' · side '+r.side+' · stair-rod',layer:'Frank stair-rods',family:'1/6<110>',
                paths:[r.points as Point[]],record:r,rows:[['Geometry','Intersection of the inclined plane with the loop sheet, over the clean fault bonds of the side'],
                    ['Reaction','1/3<111> = 1/6<110> + 1/6<112>'],['Plane',String(r.plane)],['Signed b (a/6)',String(r.burgers_a6)],['Length (Å)',Number(r.length).toFixed(3)]]});
        }
        for (const r of partials) edges.push({title:name+' · side '+r.side+' · Shockley partial',layer:'Frank Shockley partials',family:'1/6<112>',
            paths:[r.points as Point[]],record:r,rows:[['Geometry','Outer edge of the clean fault strip on the inclined plane, per station along the stair-rod'],
                ['Plane',String(r.plane)],['Signed b (a/6)',String(r.burgers_a6)],['Largest width (rows)',Number(r.width_rows).toFixed(2)],['Length (Å)',Number(r.length).toFixed(3)]]});
        replaced.add(loop);
    }
    for (const [i,j] of (frame.rimJunctions ?? []).entries()) {
        const id = 'J'+String(j.line ?? i);
        const linked = Array.isArray(j.sides) ? j.sides.flatMap(s => {
            if (!s || !Array.isArray(s.loop)) return [];
            const side = bySide.get(sideKey(s.loop[0],s.loop[1],s.side));
            return side ? [side] : [];
        }) : [];
        for (const e of new Set(linked)) e.rows.push(['Linked junction',id+' · '+String(j.type)+' · '+String(j.state)]);
        const ends=junctionEnds(j,candidateScale,padding,field,banks);
        if (!linked.length || !ends || (evidenceOnly && ends.source==='candidate') || ends.source==='bond-supported' || ends.source==='registry estimate' || (ends.source==='candidate' && Number(j.length)<=padding)) continue;
        const flanks=ends.source==='inner flanks';
        edges.push({title:id+' · candidate span',layer:'Candidate junction spans',candidateScale:flanks ? undefined : candidateScale,innerFlanks:flanks,bondCenters:padding>0,localField:useFieldCenter(j,field),family:String(j.type),record:j,
            paths:[ends.points],
            rows:[['Geometry',flanks ? 'Inferred contact between inner jump flanks; endpoints unscaled' : padding ? 'Facing bond-center overlap; inferred geometry, not a traced core' : 'Candidate support footprint; not a traced core'],['Axis placement',useFieldCenter(j,field) ? 'Transverse centroid of facing displacement jumps; experimental' : 'Saved plane intersection'],['Field state',String(j.state)],
                ['Burgers family',String(j.type)],['Signed b (a/6)',String(j.burgers_a6)],['Saved candidate length (Å)',Number(j.length).toFixed(3)],['Endpoint rule',flanks ? 'Two facing strips bracket the same axial sign change' : 'Saved span minus '+padding.toFixed(3)+' Å padding'],['Displayed length (Å)',Math.hypot(...ends.points[1].map((x,k)=>x-ends.points[0][k])).toFixed(3)]]});
    }
    return {edges,replaced,compactAtBlue};
}
