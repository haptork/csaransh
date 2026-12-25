import { displacementView, type FieldView, type FieldArrow } from '../utils/fccDisplacement';
import { splitDisplay } from '../utils/fccSplit';
import { coreLineModel, CORE_FAMILIES } from '../utils/fccCore';
import { orientation } from '../utils/DataLoader';
import * as THREE from 'three';
import { fccEvidence, supportingMeasurements, type Evidence, type Point } from '../utils/fccEvidence';
import { fccBurgersLabel, getOrientationColor, type CascadeVizData, type VisibilityState } from '../types';

function caption(text: string) {
    const canvas = document.createElement('canvas');
    canvas.width = 128; canvas.height = 64;
    const ctx = canvas.getContext('2d')!;
    ctx.font = 'bold 42px system-ui'; ctx.textBaseline = 'middle';
    ctx.strokeStyle = '#fff'; ctx.lineWidth = 6;
    ctx.strokeText(text, 3, 32); ctx.fillStyle = '#17283a'; ctx.fillText(text, 3, 32);
    const texture = new THREE.CanvasTexture(canvas);
    texture.colorSpace = THREE.SRGBColorSpace;
    const sprite = new THREE.Sprite(new THREE.SpriteMaterial({map:texture,depthTest:false,depthWrite:false}));
    sprite.center.set(-.2,.1); sprite.scale.set(1.9,.95,1); sprite.renderOrder=30;
    return sprite;
}

// Draw each minimum-image interval in its own image of an orthogonal cell.
function segments(a: Point, b: Point, frame: CascadeVizData) {
    const origin = frame.boxOrigin ?? [0,0,0], box = frame.boxSize;
    if (frame.cellCorners || !box.every(n=>Number.isFinite(n) && n>0)) return [[a,b]];
    const start = a.map((v,i)=>((v-origin[i])%box[i]+box[i])%box[i]);
    const d = b.map((v,i)=>v-a[i]-box[i]*Math.round((v-a[i])/box[i]));
    const cuts = [0,1];
    d.forEach((v,i)=>{
        const t = ((v>0 ? box[i] : 0)-start[i])/v;
        if (t>0 && t<1) cuts.push(t);
    });
    cuts.sort((x,y)=>x-y);
    return cuts.slice(1).map((hi,i)=>{
        const lo=cuts[i], mid=(lo+hi)/2;
        return [lo,hi].map(t=>start.map((v,k)=>origin[k]+v+t*d[k]-box[k]*Math.floor((v+mid*d[k])/box[k])) as Point);
    });
}

// Preserve the periodic boundary cuts while sweeping a continuous tube along
// each piece. Each piece follows only the coordinates of its own cell image.
function tubeRuns(path: Point[], frame: CascadeVizData) {
    const runs: {points:THREE.Vector3[]; stations:number[]}[]=[];
    for (let k=1;k<path.length;k++) {
        const pieces=segments(path[k-1],path[k],frame);
        const lengths=pieces.map(([a,b])=>Math.hypot(b[0]-a[0],b[1]-a[1],b[2]-a[2]));
        const total=lengths.reduce((a,b)=>a+b,0);
        let traveled=0;
        for (const [i,[a,b]] of pieces.entries()) {
            const start=new THREE.Vector3(...a), end=new THREE.Vector3(...b);
            if (start.distanceToSquared(end)<1e-16) continue;
            const run=runs[runs.length-1];
            const from=k-1+traveled/total;
            traveled+=lengths[i];
            const to=k-1+traveled/total;
            if (run && start.distanceToSquared(run.points[run.points.length-1])<1e-14) {
                run.points.push(end); run.stations.push(to);
            } else runs.push({points:[start,end],stations:[from,to]});
        }
    }
    return runs;
}

// Keep vector lengths in physical units. Split the shaft at periodic faces
// and place a single head at the measured (or explicitly magnified) tip.
function vectorGlyphs(arrows:FieldArrow[], frame:CascadeVizData, scale:number, hue:THREE.Color, planes:THREE.Plane[]) {
    const shafts:THREE.Matrix4[]=[], heads:THREE.Matrix4[]=[], shaftColors:THREE.Color[]=[], headColors:THREE.Color[]=[];
    const up=new THREE.Vector3(0,1,0), pale=hue.clone().lerp(new THREE.Color(0xffffff),.58);
    for (const {at,delta,strong} of arrows) {
        const tip=at.map((v,k)=>v+scale*delta[k]) as Point;
        const runs=segments(at,tip,frame);
        for (const [i,[p,q]] of runs.entries()) {
            const start=new THREE.Vector3(...p), dir=new THREE.Vector3(...q).sub(start), len=dir.length();
            if (len<1e-9) continue;
            dir.divideScalar(len);
            const rotation=new THREE.Quaternion().setFromUnitVectors(up,dir);
            const head=i===runs.length-1 ? Math.min(len*.4,.18) : 0;
            const radius=Math.min(.042,len*.1);
            function transform(distance:number,width:number,height:number) {
                return new THREE.Matrix4().compose(start.clone().addScaledVector(dir,distance),rotation,new THREE.Vector3(width,height,width));
            }
            shafts.push(transform((len-head)/2,radius,len-head));shaftColors.push(strong ? hue : pale);
            if (head) {heads.push(transform(len-head/2,Math.min(.10,head*.65),head));headColors.push(strong ? hue : pale);}
        }
    }
    function mesh(transforms:THREE.Matrix4[],colors:THREE.Color[],geometry:THREE.BufferGeometry) {
        const obj=new THREE.InstancedMesh(geometry,new THREE.MeshBasicMaterial({clippingPlanes:planes}),transforms.length);
        transforms.forEach((m,i)=>{obj.setMatrixAt(i,m);obj.setColorAt(i,colors[i]);});
        return obj;
    }
    return shafts.length ? [mesh(shafts,shaftColors,new THREE.CylinderGeometry(1,1,1,8)),
        mesh(heads,headColors,new THREE.ConeGeometry(1,1,10))] : [];
}

const gapPercentages=[100,95,90,85,80];

export class FccEvidenceRenderer {
    private group = new THREE.Group();
    private panel = document.createElement('details');
    // joined fault patches are evidence, shown on request
    private disabled = new Set<string>(['Joined fault patches']);
    private mode = new URLSearchParams(window.location.search).get('fccMode') ?? 'jumps';
    private gapPercent = 80;
    private joinCloseBands = true;
    private basis = new URLSearchParams(window.location.search).get('supportBasis') ?? 'banks';
    private frameSplit = false;
    private comparison = false;
    get displayedModel() {
        return this.frameSplit ? (this.mode==='core' ? 'core line model' : this.mode==='jumps' ? 'jump model' : this.mode==='supported' ? 'locally supported pairs' : 'candidate span model') : undefined;
    }
    splitParents: ReadonlySet<CascadeVizData['loops'][number]> = new Set();
    private showMeasurements = false;
    private fieldView:FieldView='signature';
    private fieldScale=1;
    private selection?: Evidence;
    selectedRecoveryBounds?: number[][];
    private visibility?: VisibilityState;
    private entries: Evidence[] = [];
    constructor(scene: THREE.Scene, container: HTMLElement, privateFocus: (point: Point)=>void, privateRefresh: ()=>void) {
        const preview = Number(new URLSearchParams(window.location.search).get('candidateGap'));
        if (gapPercentages.includes(preview)) {
            this.gapPercent=preview;
            if (!new URLSearchParams(window.location.search).has('supportBasis')) this.basis='footprint';
            if (this.basis!=='banks' || preview!==80) this.mode='explore';
        }
        const initial=new URLSearchParams(location.search).get('fccField');
        if (initial && ['off','sites','jumps','signature','contributors'].includes(initial)) this.fieldView=initial as FieldView;
        scene.add(this.group); this.panel.className='fcc-evidence'; this.panel.hidden=true; container.append(this.panel);
        this.focus=privateFocus; this.refresh=privateRefresh;
    }
    private focus: (p: Point)=>void;
    private refresh: ()=>void;
    render(frame: CascadeVizData, planes: THREE.Plane[]) {
        for (const obj of this.group.children) {
            if (obj instanceof THREE.InstancedMesh) obj.dispose();
            if (obj instanceof THREE.Mesh) obj.geometry.dispose();
            if (obj instanceof THREE.Sprite) obj.material.map?.dispose();
            (obj as THREE.Mesh<THREE.BufferGeometry,THREE.Material>).material.dispose();
        }
        this.group.clear(); this.panel.replaceChildren(); this.selection=undefined; this.selectedRecoveryBounds=undefined;
        this.comparison=Boolean(frame.comparison);
        const canUseCenters=Number.isFinite(frame.latticeConst) && frame.latticeConst>0;
        const activeBasis=this.mode==='explore' ? this.basis : 'banks';
        const useCenters=['centers','field','banks'].includes(activeBasis) && canUseCenters;
        const fieldAvailable=(frame.rimJunctions??[]).some(j=>Array.isArray(j.facingJumpCenter));
        const useField=useCenters && ['field','banks'].includes(activeBasis) && fieldAvailable;
        const bankAvailable=(frame.rimJunctions??[]).some(j=>Array.isArray(j.facingTransitionEnds));
        const useBanks=useField && activeBasis==='banks' && bankAvailable;
        const core = coreLineModel(frame);
        const coreContent = core.edges.length>0 || Object.values(core.savi).some(v=>v>0) || core.freeOutlines>0;
        const split = this.mode==='core' ? {edges:core.edges,replaced:core.replaced,compactAtBlue:new Map()}
            : splitDisplay(frame,this.mode==='explore' ? this.gapPercent/100 : .8,useCenters,useField,useBanks,
            this.mode==='explore' ? 'explore' : this.mode==='supported' ? 'supported' : 'spread');
        this.frameSplit = this.mode!=='native' && (split.edges.length > 0 || (this.mode==='core' && coreContent));
        this.splitParents = this.frameSplit ? split.replaced : new Set();
        this.entries=fccEvidence(frame,this.frameSplit ? split.compactAtBlue : undefined);
        if (this.frameSplit) {
            const splitSides = new Set(split.edges.filter(e=>e.layer==='Modeled Shockley sides' || e.layer==='Merged perfect sides').map(e=>e.record));
            this.entries=this.entries.filter(e=>e.layer!=='Glide-side traces' || !splitSides.has(e.record));
            this.entries.push(...split.edges);
        }
        const hasRecords = frame.structure === 'fcc' && (Array.isArray(frame.rimJunctions) || this.entries.length>0);
        const dxa=frame.structure==='fcc' ? frame.lines.filter(l=>l.lineSource==='dxa') : [];
        this.panel.hidden=!hasRecords && dxa.length===0 && !frame.fccDisplacementField;
        if (this.panel.hidden) return;
        const junctionCount=frame.rimJunctions?.length;
        const summary=document.createElement('summary');
        summary.textContent='FCC interpretation';
        this.panel.append(summary);
        if (split.edges.length || coreContent) {
            const label=document.createElement('label'), mode=document.createElement('select');
            mode.setAttribute('aria-label','FCC representation');
            mode.add(new Option('Core line model (measured)','core'));
            mode.add(new Option('Jump model','jumps'));
            mode.add(new Option('Pair only locally supported sides','supported'));
            mode.add(new Option('Explore candidate junction spans','explore'));
            mode.add(new Option('Saved contours and evidence','native'));
            mode.value=this.mode;
            mode.onchange=()=>{this.mode=mode.value;this.render(frame,planes);this.update();this.refresh();};
            label.append('Representation',mode);this.panel.append(label);
            if (this.mode==='core') {
                // per-family totals of exactly what is drawn, beside DXA when the frame carries it
                const table=document.createElement('table'); table.className='fcc-core-table';
                const hasDxa=Object.values(core.dxa).some(v=>v>0);
                table.innerHTML='<tr><th>Family</th><th>SAVI (Å)</th>'+(hasDxa ? '<th>DXA (Å)</th>' : '')+'</tr>'+CORE_FAMILIES
                    .filter(k=>core.savi[k]>0 || core.dxa[k]>0)
                    .map(k=>'<tr><td>'+(k==='1/6<112>' ? '1/6<112> partials' : k)+'</td><td>'+core.savi[k].toFixed(1)+'</td>'+(hasDxa ? '<td>'+core.dxa[k].toFixed(1)+'</td>' : '')+'</tr>').join('')
                    +(core.freeOutlines>0 ? '<tr><td>1/6<112> free fault outlines</td><td>'+core.freeOutlines.toFixed(1)+'</td>'+(hasDxa ? '<td></td>' : '')+'</tr>' : '');
                const note=document.createElement('p');
                note.textContent='Lines as the core measured them: compact ½⟨110⟩ runs and the two partials of each split span, the Frank lines, stair-rods and Shockley paths of Frank rims, the resolved junction lines. Unsplit loops count their contour.';
                this.panel.append(table,note);
            }
            if (this.mode==='jumps' || this.mode==='supported') {
                const sides=split.edges.filter(e=>e.layer==='Merged perfect sides' || e.layer==='Modeled Shockley sides');
                const note=document.createElement('p');
                const paired=sides.filter(e=>e.layer==='Modeled Shockley sides').length;
                const local=split.edges.filter(e=>e.layer==='Local perfect segments');
                const localLength=local.reduce((sum,e)=>sum+e.paths[0].slice(1).reduce((n,p,i)=>n+new THREE.Vector3(...p).distanceTo(new THREE.Vector3(...e.paths[0][i])),0),0);
                note.textContent=(local.length ? local.length+' local ½⟨110⟩ segments ('+localLength.toFixed(2)+' Å) · ' : '')+paired+' paired sides · '+(sides.length-paired)+' merged ½⟨110⟩ sides. '+(this.mode==='jumps' ? 'Spread and ribbon sides show paired Shockleys. Compact sides show their signed sum.' : 'Pairing requires local strip or junction evidence.')+' Separation between endpoints is modeled.';
                this.panel.append(note);
            }
            const nodes=new Set(split.edges.flatMap(e=>e.joinedNodes ?? []));
            if (nodes.size) {
                const label=document.createElement('label'), join=document.createElement('input');
                join.type='checkbox';join.checked=this.joinCloseBands;
                join.onchange=()=>{
                    const selected=this.panel.querySelector<HTMLSelectElement>('[aria-label="Inspect FCC record"]')?.value;
                    this.joinCloseBands=join.checked;this.render(frame,planes);this.update();this.refresh();
                    const select=this.panel.querySelector<HTMLSelectElement>('[aria-label="Inspect FCC record"]');
                    if (selected && select) {select.value=selected;select.dispatchEvent(new Event('change'));}
                };
                label.append(join,' Join close bands at junctions');
                label.title='Taper close Shockley pipes into a shared point at '+[...nodes].join(', ')+'. Lengths use the original model paths.';
                this.panel.append(label);
            }
            if (this.mode==='explore') {
                const basis=document.createElement('select'), basisLabel=document.createElement('label');
                basis.setAttribute('aria-label','Candidate span basis');
                basis.add(new Option('Saved support footprint','footprint'));
                basis.add(new Option('Facing bond centers (model)','centers')); basis.disabled=!canUseCenters;
                if(fieldAvailable)basis.add(new Option('Local jump center (Hirth model)','field'));
                if(bankAvailable)basis.add(new Option('Inner jump flanks (unscaled model)','banks'));
                basis.value=useBanks ? 'banks' : useField ? 'field' : useCenters ? 'centers' : 'footprint';
                basis.onchange=()=>{this.basis=basis.value;this.render(frame,planes);this.update();this.refresh();};
                basisLabel.append('Candidate span basis',basis); this.panel.append(basisLabel);
                const gapLabel=document.createElement('label');
                const gap=document.createElement('select');
                gap.setAttribute('aria-label','Candidate span scale');
                for (const percent of gapPercentages) {
                    gap.add(new Option(percent===100 ? '100% · unscaled' : percent+'%',String(percent)));
                }
                gap.value=String(this.gapPercent);
                gap.onchange=()=>{
                    this.gapPercent=Number(gap.value);
                    this.render(frame,planes);
                    this.update();
                    this.refresh();
                    this.panel.querySelector<HTMLSelectElement>('[aria-label="Candidate span scale"]')?.focus();
                };
                gapLabel.append('Candidate span scale',gap);
                this.panel.append(gapLabel);
                const note = document.createElement('p');
                note.textContent = 'Modeled Shockley sides: compact = one merged ½⟨110⟩ pipe, spread = two medium pipes, ribbon = two thick pipes. Bond centers removes the half-spacing at each end before scaling. Candidate spans are hypotheses, not traced line lengths. Bond-supported stretches use their saved endpoints.';
                if(useBanks)note.textContent+=' Inner flanks are used at their saved positions. Scaling applies only to fallback spans.';
                if(useField)note.textContent+=' Inferred Hirth pipes with local jump evidence move sideways; J markers retain the saved plane-intersection sites.';
                this.panel.append(note);
            }
        }
        const layers=document.createElement('div'); this.panel.append(layers);
        const groups=new Set(this.entries.map(e=>e.layer));
        for (const layer of groups) {
            const label=document.createElement('label'), input=document.createElement('input');
            input.type='checkbox'; input.checked=!this.disabled.has(layer);
            input.onchange=()=>{if(input.checked)this.disabled.delete(layer);else this.disabled.add(layer);this.update();this.refresh();};
            label.append(input,' '+layer); layers.append(label);
        }
        for (const e of this.entries) {
            const family=orientation(e.family), color=getOrientationColor(family,family,'fcc');
            const material=()=>new THREE.MeshBasicMaterial({color,clippingPlanes:planes});
            const attach=(obj: THREE.Object3D, symbol: string)=>{
                obj.userData={fccEvidence:e,symbol}; this.group.add(obj);
            };
            if (e.position) {
                const m=new THREE.Mesh(new THREE.OctahedronGeometry(.35),material());
                m.position.fromArray(e.position); attach(m,'diamond');
                if (e.label && (junctionCount??0)<=16) {
                    const s=caption(e.label); s.position.copy(m.position); s.material.clippingPlanes=planes; attach(s,'label');
                }
            }
            const splitTube=this.frameSplit && ['Local perfect segments','Merged perfect sides','Modeled Shockley sides','Candidate junction spans','Registry-estimated spans','Bond-supported stretches','Frank rim lines','Frank stair-rods','Frank Shockley partials','Core ½⟨110⟩ segments','Core Shockley partials','Core unread rim','Joined fault patches','Free fault outlines'].includes(e.layer);
            if (splitTube) {
                const radius=e.layer==='Merged perfect sides' ? (e.record.state==='compact' ? .17 : .24) : e.layer==='Modeled Shockley sides' ? (e.record.state==='compact' ? .17 : e.record.state==='ribbon' ? .34 : .24) : e.layer==='Bond-supported stretches' ? .36 : e.layer==='Core unread rim' || e.layer==='Joined fault patches' ? .12 : e.layer==='Free fault outlines' ? .2 : e.layer==='Frank Shockley partials' || e.layer==='Core Shockley partials' ? .24 : e.layer==='Frank rim lines' || e.layer==='Core ½⟨110⟩ segments' ? .3 : .28;
                const paired=e.layer==='Modeled Shockley sides';
                const visiblePaths=this.joinCloseBands && e.drawingPaths ? e.drawingPaths : e.paths;
                for (const [index,path] of visiblePaths.entries()) for (const {points:run,stations} of tubeRuns(path,frame)) {
                    const partner=e.paths[index^1];
                    const gaps=paired ? e.paths[index].map((p,k)=>new THREE.Vector3(...p).distanceTo(new THREE.Vector3(...partner[k]))) : [];
                    const curve=run.length===2 ? new THREE.LineCurve3(run[0],run[1])
                        : new THREE.CatmullRomCurve3(run,false,'centripetal');
                    const tube=new THREE.TubeGeometry(curve,Math.max(1,2*(run.length-1)),radius,16,false);
                    const firstEnd=stations[0]===0, lastEnd=Math.abs(stations.at(-1)!-(path.length-1))<1e-8;
                    const endRadii=[radius,radius];
                    // Leave a visible gap between closely spaced modeled partials.
                    // Change only the painted radius, never their centerlines.
                    if (paired) {
                        const steps=tube.parameters.tubularSegments, pos=tube.attributes.position;
                        const at=(a:number[],t:number)=>{
                            t=Math.max(0,Math.min(t,a.length-1));
                            const i=Math.floor(t);
                            return THREE.MathUtils.lerp(a[i],a[Math.min(i+1,a.length-1)],t-i);
                        };
                        const point=new THREE.Vector3(), center=new THREE.Vector3();
                        const length=curve.getLength();
                        for (let k=0;k<=steps;k++) {
                            const u=k/steps;
                            const t=run.length===2 ? u : curve.getUtoTmapping(u,0);
                            const gap=at(gaps,at(stations,t*(run.length-1)));
                            // Where paired centerlines actually coalesce, keep the
                            // last pipe diameter solid into the shared endpoint.
                            const startFill=firstEnd && gaps[0]<1e-6 ? 1-u*length/(2*radius) : 0;
                            const endFill=lastEnd && gaps.at(-1)!<1e-6 ? 1-(1-u)*length/(2*radius) : 0;
                            const factor=Math.min(1,Math.max(.25*gap/radius,startFill,endFill));
                            if (k===0) endRadii[0]=factor*radius;
                            if (k===steps) endRadii[1]=factor*radius;
                            if (factor===1) continue;
                            curve.getPointAt(u,center);
                            for (let j=0;j<=16;j++) {
                                const n=k*17+j;
                                point.fromBufferAttribute(pos,n).sub(center).multiplyScalar(factor).add(center);
                                pos.setXYZ(n,point.x,point.y,point.z);
                            }
                        }
                    }
                    const finish = () => e.layer === 'Joined fault patches'
                        ? new THREE.MeshBasicMaterial({color, clippingPlanes: planes, transparent: true, opacity: 0.25, depthWrite: false})
                        : new THREE.MeshPhongMaterial({color, clippingPlanes: planes, shininess: 55});
                    attach(new THREE.Mesh(tube,finish()),'line');
                    // Open tube rings leave a wedge between adjoining sides with
                    // different tangents. Round real ends, including joined arms.
                    for (const [i,atEnd] of [firstEnd,lastEnd].entries()) {
                        if (!atEnd || endRadii[i]<=0) continue;
                        const cap=new THREE.Mesh(new THREE.SphereGeometry(endRadii[i],16,12),finish());
                        cap.position.copy(i===0 ? run[0] : run[run.length-1]);
                        attach(cap,'line');
                    }
                }
                continue;
            }
            for (const path of e.paths) for(let i=1;i<path.length;i++) {
                for(const [a,b] of segments(path[i-1],path[i],frame)) {
                    const p=new THREE.Vector3(...a), q=new THREE.Vector3(...b), delta=q.clone().sub(p);
                    if (!delta.lengthSq()) continue;
                    const rad=e.layer==='Bond-supported stretches' ? .19 : e.layer==='Modeled Shockley sides' ? .105 : .065;
                    const m=new THREE.Mesh(new THREE.CylinderGeometry(rad,rad,delta.length(),8),material());
                    m.position.copy(p).lerp(q,.5); m.quaternion.setFromUnitVectors(new THREE.Vector3(0,1,0),delta.normalize());
                    attach(m,'line');
                }
            }
        }
        for (const l of frame.loops) {
            this.entries.push({title:'SAVI loop '+l.loopIndex+' · '+fccBurgersLabel(l.burgersType,false),
                layer:'SAVI contours',family:l.burgersType,paths:[l.points],rows:[['Family',fccBurgersLabel(l.burgersType)],
                    ['Contour length (Å)',String(l.length)],['Glide sides',l.glideSides?.state??'Unrecorded']],
                record:{...l}});
        }
        // DXA already owns its rendered polylines. Index the same objects for inspection.
        for (const [i,l] of dxa.entries()) {
            this.entries.push({title:'DXA ' + (l.segmentId!=null ? 'segment '+l.segmentId : 'trace '+(i+1))+' · '+fccBurgersLabel(l.burgersType,false),
                layer:'DXA segments', paths:[l.mainPoints], rows:[
                    ['Family',fccBurgersLabel(l.burgersType)],['Signed b (lattice units)',l.burgersVector?.join(' ')??'Unrecorded'],
                    ['Topology',l.closed==null?'Unrecorded':l.closed?'Closed':'Open'],['Saved length (Å)',l.length?.toFixed(3)??'Unrecorded']
                ], record:{...l}});
        }
        // Locate only the newly supported arc, even when the model has joined
        // it into a longer perfect line. Mark true tips in their rendered image.
        const recoveryBounds=new Map<Evidence,number[][]>();
        for (const e of split.edges) {
            if (!e.recoveredPaths?.length || !this.frameSplit) continue;
            const bounds=new THREE.Box3();
            for (const [i,path] of e.recoveredPaths.entries()) {
                const runs=tubeRuns(path,frame);
                if (!runs.length) continue;
                for (const run of runs) for (const point of run.points) bounds.expandByPoint(point);
                const tips=[runs[0].points[0],runs.at(-1)!.points.at(-1)!];
                for (const [j,tip] of tips.entries()) {
                    const tag=caption((j===0 ? 'A' : 'B')+(e.recoveredPaths.length>1 ? String(i+1) : ''));
                    tag.position.copy(tip);tag.scale.multiplyScalar(1.7);tag.material.clippingPlanes=planes;
                    tag.userData={fccEvidence:e,symbol:'recovery'};this.group.add(tag);
                }
            }
            if (!bounds.isEmpty()) {
                bounds.expandByScalar(3);
                recoveryBounds.set(e,[0,1,2].map(k=>[bounds.min.getComponent(k),bounds.max.getComponent(k)]));
            }
        }
        const select=document.createElement('select');select.setAttribute('aria-label','Inspect FCC record');
        select.add(new Option('Inspect a saved record…',''));
        this.entries.forEach((e,i)=>select.add(new Option(e.title+(recoveryBounds.has(e) ? ' · recovered interval' : ''),String(i))));
        const detail=document.createElement('div');
        const toggle=document.createElement('input'), toggleLabel=document.createElement('label');
        toggle.type='checkbox'; toggle.checked=this.showMeasurements;
        toggleLabel.append(toggle,' Show supporting measurement dots');
        toggle.onchange=()=>{this.showMeasurements=toggle.checked; this.update();};
        const fieldBox=document.createElement('div'), fieldNote=document.createElement('div');
        const fieldSelect=document.createElement('select'), magnify=document.createElement('select');
        fieldSelect.setAttribute('aria-label','FCC displacement field');
        magnify.setAttribute('aria-label','Displacement arrow scale');
        const rawField=frame.fccDisplacementField;
        for (const [label,value] of [['Off','off'],['Selected bond signature','signature'],['Atoms contributing to selection','contributors'],
                    ['All sampled atom displacements','sites'],['All retained bond jumps','jumps']]) {
            const option=new Option(label,value);
            option.disabled=(value==='sites' || value==='contributors') && !rawField?.sites?.length;
            fieldSelect.add(option);
        }
        if (fieldSelect.querySelector<HTMLOptionElement>('option[value="'+this.fieldView+'"]')?.disabled) fieldSelect.value='signature';
        else fieldSelect.value=this.fieldView;
        for (const x of [1,2,4]) magnify.add(new Option(x+'×',String(x)));
        magnify.value=String(this.fieldScale);
        const fieldLabel=document.createElement('label'), scaleLabel=document.createElement('label');
        fieldLabel.append('Displacement field',fieldSelect);scaleLabel.append('Arrow length',magnify);
        fieldBox.append(fieldLabel,scaleLabel,fieldNote);
        const planeSelect=document.createElement('select'),planeLabel=document.createElement('label');
        planeSelect.setAttribute('aria-label','Signature glide plane');planeLabel.append('Glide plane',planeSelect);
        fieldBox.insertBefore(planeLabel,fieldNote);
        const drawn:THREE.InstancedMesh[]=[];
        const drawField=()=>{
            for (const m of drawn.splice(0)) {
                this.group.remove(m);m.dispose();m.geometry.dispose();(m.material as THREE.Material).dispose();
            }
            const view=fieldSelect.value as FieldView;
            const local=view==='signature' || view==='contributors';
            const entry=this.selection;
            const previous=planeSelect.value;
            const {arrows,notes,planes:available}=displacementView(frame,view,entry,previous);
            planeLabel.hidden=available.length<2;
            planeSelect.replaceChildren(new Option('Both / all planes',''));
            for (const p of available) planeSelect.add(new Option('('+p+')',p));
            planeSelect.value=available.includes(previous) ? previous : '';
            const evidence:Evidence=local && entry ? entry : {title:'Sampled FCC field',layer:'Displacement field',record:{},rows:[],paths:[]};
            const orient=orientation(evidence.family ?? (evidence.layer==='Glide-side traces' ? '1/6<112>' : undefined));
            const hue=new THREE.Color(orient ? getOrientationColor(orient,orient,'fcc') : '#394f65');
            const objects=vectorGlyphs(arrows,frame,this.fieldScale,hue,planes);
            for (const m of objects) {m.userData={fccEvidence:evidence,symbol:'vector'};this.group.add(m);drawn.push(m);}
            fieldNote.textContent=view==='off' ? '' : [arrows.length+' vectors · '+this.fieldScale+'× length',...notes].join(' ');
            this.update();
        };
        planeSelect.onchange=drawField;
        fieldSelect.onchange=()=>{this.fieldView=fieldSelect.value as FieldView;drawField();};
        magnify.onchange=()=>{this.fieldScale=Number(magnify.value);drawField();};
        const markers:THREE.InstancedMesh[]=[];
        select.onchange=()=>{
            const e=select.value!=='' ? this.entries[Number(select.value)] : undefined;
            for (const marker of markers.splice(0)) {
                this.group.remove(marker);marker.dispose();marker.geometry.dispose();
                (marker.material as THREE.Material).dispose();
            }
            this.selectedRecoveryBounds=e && recoveryBounds.get(e);
            this.selection=e; planeSelect.value=''; detail.replaceChildren(); drawField();
            toggle.disabled=true;
            if (!e) return;
            const rows=[...e.rows];
            if (this.selectedRecoveryBounds) rows.unshift(['A–B','Two-plane recovery on the solid SAVI perfect line.']);
            if (e.joinedNodes?.length && this.joinCloseBands) rows.push(['Display join',e.joinedNodes.join(', ')+' · lengths use the untapered paths.']);
            const measurements=supportingMeasurements(e,frame);
            const family=orientation(e.family ?? (e.layer==='Glide-side traces' ? '1/6<112>' : undefined));
            const hue=new THREE.Color(getOrientationColor(family,family,'fcc'));
            for (const {label,points,strong} of measurements) {
                rows.push([label,String(points.length)]);
                if (!points.length) continue;
                toggle.disabled=false;
                const marker=new THREE.InstancedMesh(new THREE.SphereGeometry(strong ? .24 : .14,10,8),
                    new THREE.MeshBasicMaterial({color:strong ? hue : hue.clone().lerp(new THREE.Color(0xffffff),.45),clippingPlanes:planes}),points.length);
                const matrix=new THREE.Matrix4(), origin=frame.boxOrigin ?? [0,0,0];
                points.forEach((p,i)=>{
                    const xyz=p.map((v,k)=>frame.cellCorners || !(frame.boxSize[k]>0) ? v :
                        origin[k]+THREE.MathUtils.euclideanModulo(v-origin[k],frame.boxSize[k]));
                    marker.setMatrixAt(i,matrix.makeTranslation(xyz[0],xyz[1],xyz[2]));
                });
                marker.userData={fccEvidence:e,symbol:'measurement'};
                markers.push(marker);this.group.add(marker);
            }
            if (measurements.some(g=>g.label.includes('step')))
                rows.push(['Marker key','Large dots reach half a Shockley step. Small dots fall below it. Positions are measured bond midpoints.']);
            else if (!measurements.length && e.layer!=='DXA segments')
                rows.push(['Supporting markers','No per-site positions saved for this record.']);
            this.update();
            if (e.label && e.position && frame.comparison) {
                const near=nearestDxa(e,frame);
                if (near) rows.push(['Nearest DXA with same b (±)', near.title+' · '+near.distance.toFixed(2)+' Å from site']);
            }
            for(const [key,value] of rows) {
                const row=document.createElement('div');row.textContent=key+' · '+value;detail.append(row);
            }
            const sideCenter = e.record.centroid;
            const p=e.position ?? (Array.isArray(sideCenter) && sideCenter.length===3 && sideCenter.every(Number.isFinite)
                ? sideCenter as Point : e.paths[0]?.[Math.floor((e.paths[0]?.length??0)/2)]);
            if (this.selectedRecoveryBounds) document.dispatchEvent(new CustomEvent('savi-focus-bounds',{detail:this.selectedRecoveryBounds}));
            else if (p) this.focus(p);
            const raw=document.createElement('details'), head=document.createElement('summary'), pre=document.createElement('pre');
            head.textContent='Saved fields';pre.textContent=JSON.stringify(e.record,null,2);
            raw.append(head,pre);detail.append(raw);
        };
        toggle.disabled=true; this.panel.append(select);
        if (rawField) this.panel.append(fieldBox);
        this.panel.append(toggleLabel,detail);
        const requested=new URLSearchParams(location.search).get('fccRecord');
        const match=requested==='recovered-perfect' ? this.entries.findIndex(e=>recoveryBounds.has(e)) : requested ? this.entries.findIndex(e=>e.label===requested || e.title===requested) : -1;
        if (match>=0) {select.value=String(match);select.dispatchEvent(new Event('change'));}
        else drawField();
    }
    setVisibility(v: VisibilityState) { this.visibility=v; this.update(); }
    private update() {
        const v=this.visibility;
        for(const obj of this.group.children) {
            const e: Evidence=obj.userData.fccEvidence;
            const family=orientation(e.family) as keyof VisibilityState['orientationFilters'] | undefined;
            // Comparison mode's SAVI switch owns the entire SAVI overlay. In a
            // standalone view free fault strips and tetrahedra remain independent.
            const loopLayer=this.comparison || e.layer.startsWith('Junction sites') ||
                ['Glide-side traces','Local perfect segments','Merged perfect sides','Modeled Shockley sides','Candidate junction spans','Registry-estimated spans','Bond-supported stretches','Frank rim lines','Frank stair-rods','Frank Shockley partials','Core ½⟨110⟩ segments','Core Shockley partials','Core unread rim','Joined fault patches','Free fault outlines'].includes(e.layer);
            obj.visible=(!loopLayer || v?.showLoops!==false) && !this.disabled.has(e.layer) && !v?.fccPerfectOnly && (!family || v?.orientationFilters[family]!==false);
            if (obj.userData.symbol==='recovery') obj.visible &&= e===this.selection;
            if (obj.userData.symbol==='measurement') obj.visible &&= this.showMeasurements && v?.showLoops!==false;
            if (obj.userData.symbol==='diamond') obj.scale.setScalar(e===this.selection ? 1.8 : 1);
        }
    }
}

// Distance to the saved polyline in an orthogonal periodic cell. Compare the
// signed crystal vectors up to line sense; family alone is insufficient.
function nearestDxa(site: Evidence, frame: CascadeVizData) {
    const b=site.record.burgers_a6;
    if (!Array.isArray(b) || b.length!==3 || !b.every(Number.isFinite) || !site.position || frame.cellCorners) return;
    const center=new THREE.Vector3(...site.position);
    let best: {title: string; distance: number} | undefined;
    for (const [i,line] of frame.lines.filter(l=>l.lineSource==='dxa').entries()) {
        const v=line.burgersVector;
        if (line.burgersType!==site.family || !v || ![1,-1].some(sign=>b.every((n,k)=>Math.abs(n-sign*6*v[k])<.005))) continue;
        const points=line.mainPoints;
        const count=points.length+(line.closed && points.length>2 ? 1 : 0);
        for (let j=1;j<count;j++) {
            const a=points[j-1], q=points[j%points.length];
            if (!a || !q) continue;
            const box=frame.boxSize;
            const delta=q.map((n,k)=>n-a[k]-box[k]*Math.round((n-a[k])/box[k]));
            const start=new THREE.Vector3(...a.map((n,k)=>n-box[k]*Math.round((n+delta[k]/2-site.position![k])/box[k])));
            const seg=new THREE.Line3(start,start.clone().add(new THREE.Vector3(...delta)));
            const distance=seg.distanceSq() ? seg.closestPointToPoint(center,true,new THREE.Vector3()).distanceTo(center) : start.distanceTo(center);
            if (!best || distance<best.distance) best={title:line.segmentId!=null?'segment '+line.segmentId:'trace '+(i+1),distance};
        }
    }
    return best;
}
