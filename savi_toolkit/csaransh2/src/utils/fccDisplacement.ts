import type {CascadeVizData} from '../types';
import type {Evidence, Fields, Point} from './fccEvidence';

export type FieldView = 'off'|'sites'|'jumps'|'signature'|'contributors';
export type FieldArrow = {at:Point; delta:Point; strong:boolean};
const xyz=(v:number[],i=0)=>v.slice(i,i+3) as Point;
const valid=(v:unknown,n:number):v is number[]=>Array.isArray(v) && v.length===n && v.every(Number.isFinite);
const rows=(v:unknown):Fields[]=>Array.isArray(v) ? v.filter(x=>x && typeof x==='object') : [];

export function displacementView(frame:CascadeVizData, view:FieldView, e?:Evidence, selectPlane='') {
    const field=frame.fccDisplacementField, arrows:FieldArrow[]=[], notes:string[]=[];
    const sites=Array.isArray(field?.sites) ? field.sites : [], jumps=Array.isArray(field?.jumps) ? field.jumps : [];
    const planes:string[]=[];
    const result={arrows,notes,planes};
    if (!field || view==='off') return result;
    if (view==='sites' || view==='jumps') {
        const atoms=view==='sites';
        for (const v of atoms ? sites : jumps) if (valid(v,atoms ? 6 : 9))
            arrows.push({at:xyz(v),delta:xyz(v,atoms ? 3 : 6),strong:true});
        notes.push(atoms ? 'Sampled lattice sites · arrow from reference site along atom displacement u (Å).' :
            'Retained bonds · arrow from midpoint along u(second) − u(first), in native bond order (Å).');
        if (!atoms && Number.isFinite(field.cutoff)) notes.push('Saved jump cutoff '+field.cutoff+' Å.');
        return result;
    }
    if (!e) { notes.push('Select a SAVI record to see its measured signature.');return result; }
    if (e.layer==='DXA segments') {notes.push('Select a SAVI record for measured displacement evidence.');return result;}
    const data=e.record;
    const samples:{plane:number[];values:unknown[];kind:'step'|'compact'}[]=[];
    function add(plane:unknown,value:unknown,kind:'step'|'compact'='step') {
        if (valid(plane,3) && Array.isArray(value)) samples.push({plane,values:value,kind});
    }
    add(data.plane,data.jump_samples);
    for (const s of rows(data.sides)) {
        add(s.plane,s.facing_samples);
        if (data.kind==='frank_edge' && !s.facing_samples && Array.isArray(s.loop)) {
            const [c,i]=s.loop, side=frame.loops.find(l=>String(l.clusterId)===String(c) && l.loopIndex===i)?.glideSides?.sides?.[Number(s.side)];
            if (side) add(side.plane,side.jump_samples);
        }
    }
    for (const p of rows(data.field_planes)) add(p.plane,p.bond_midpoints,'compact');
    for (const station of rows(data.stations))
        for (const p of rows(station.planes)) add(p.plane,p.bond_midpoints,'compact');
    if (e.layer==='SAVI contours' && e.family==='1/3<111>') {
        const indices=new Set(Array.isArray(data.coordIndices) ? data.coordIndices : []);
        const host=field.frank?.hosts?.find(h=>String(h.cluster)===String(data.clusterId) &&
            Array.isArray(h.coord_indices) && h.coord_indices.length>0 && h.coord_indices.every(i=>indices.has(i)));
        if (host && view==='signature' && valid(host.center,3)) {
            for (const d of rows(host.depths)) if (valid(d.jump,3)) {
                arrows.push({at:xyz(host.center),delta:xyz(d.jump),strong:true});
                notes.push('Sheet depth '+d.depth_layers+' layers · mean jump ['+d.jump.join(', ')+'] Å at host center.');
            }
        } else if (!host) notes.push('Frank sheet jump unavailable for this contour. Native reading: '+(field.frank?.status ?? 'unrecorded')+'.');
    }
    if (!samples.length) {
        if (!arrows.length) notes.push('No bond signature linked to this record. Use the sampled site or bond field for context.');
        return result;
    }
    // Use the FCC quarter-lattice grid to index measured midpoints, then
    // verify the Cartesian coordinates and plane before assigning a vector.
    const ref=jumps.find(v=>valid(v,9));
    if (!ref || !(frame.latticeConst>0)) { notes.push('Raw bond vectors unavailable.');return result; }
    const box=frame.boxSize;
    const diff=(v:number,k:number)=>!frame.cellCorners && box[k]>0 ? v-box[k]*Math.round(v/box[k]) : v;
    const key=(v:number[])=>xyz(v).map((x,k)=>{
        const grid=Math.round((x-ref[k])*4/frame.latticeConst),period=Math.round(box[k]*4/frame.latticeConst);
        return !frame.cellCorners && period>0 ? ((grid%period)+period)%period : grid;
    }).join(',');
    const index=new Map<string,number[]>();
    jumps.forEach((j,i)=>{if (valid(j,9)) {const k=key(j);if (!index.has(k)) index.set(k,[]);index.get(k)!.push(i);}});
    const bonds=new Map<string,{i:number;sign:number;strong:boolean}>(), contributors=new Map<number,boolean>();
    planes.push(...new Set(samples.map(s=>s.plane.join(' '))));
    if (data.local_support) notes.push('Junction reading · '+[data.state,data.local_support].join(' · ').replaceAll('_',' ')+'.');
    let missing=0;
    for (const group of samples) for (const v of group.values) {
        if (planes.includes(selectPlane) && group.plane.join(' ')!==selectPlane) continue;
        if (!valid(v,group.kind==='step' ? 4 : 3)) continue;
        const ids=(index.get(key(v)) ?? []).filter(i=>{
            const j=jumps[i];return Math.abs(group.plane.reduce((sum,x,k)=>sum+x*j[k+3],0))===2 &&
                xyz(v).every((x,k)=>Math.abs(diff(x-j[k],k))<.001);
        });
        if (ids.length!==1) {missing++;continue;}
        const i=ids[0],j=jumps[i],sign=Math.sign(group.plane.reduce((sum,x,k)=>sum+x*j[k+3],0));
        const k=i+','+sign, strong=group.kind==='compact' || v[3]>=.5;
        bonds.set(k,{i,sign,strong:strong || !!bonds.get(k)?.strong});
        const ends=field.endpoints?.[i];
        if (valid(ends,2)) for (const site of ends) if (Number.isInteger(site) && valid(sites[site],6))
            contributors.set(site,strong || !!contributors.get(site));
    }
    if (view==='contributors') {
        for (const [i,strong] of contributors) arrows.push({at:xyz(sites[i]),delta:xyz(sites[i],3),strong});
        notes.push('Atom displacements u at the reference sites of contributing bonds (Å).');
    } else {
        for (const {i,sign,strong} of bonds.values())
            arrows.push({at:xyz(jumps[i]),delta:xyz(jumps[i],6).map(x=>sign*x) as Point,strong});
        notes.push('Measured bond jumps · upper minus lower across each recorded glide plane (Å).');
    }
    if (samples.some(g=>g.kind==='step')) notes.push(view==='contributors' ? 'Saturated arrows belong to sites touching a bond that reaches the half-step criterion.' : 'Saturated arrows reach the saved half-step criterion. Pale arrows fall below it.');
    else notes.push('These bonds enter the compact segment’s plane-projection sums.');
    if (missing) notes.push(missing+' sample readings lack a unique matching saved vector.');
    if (!bonds.size && !missing) notes.push('No contributing bonds in this reading.');
    return result;
}
