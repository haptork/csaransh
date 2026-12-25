import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {createRequire} from 'node:module';
const require=createRequire(new URL('../../csaransh2/package.json',import.meta.url));
const ts=require('typescript');
const source=await readFile(new URL('../../csaransh2/src/utils/comparisonStyle.ts',import.meta.url),'utf8');
const js=ts.transpileModule(source,{compilerOptions:{target:ts.ScriptTarget.ES2020,module:ts.ModuleKind.ESNext}}).outputText;
const {comparisonShade,comparisonDashes}=await import('data:text/javascript;base64,'+Buffer.from(js).toString('base64'));

test('DXA shade retains family channel order and raises lightness',()=>{
    for(const hex of ['#007bff','#28a745','#c94c4c']){
        const shade=comparisonShade(hex);
        const rgb=h=>h.match(/[0-9a-f]{2}/g).map(c=>parseInt(c,16));
        assert.ok(rgb(shade).every((c,i)=>c>=rgb(hex)[i]));
        const order=v=>v.map((c,i)=>[c,i]).sort((a,b)=>a[0]-b[0]).map(v=>v[1]);
        assert.deepEqual(order(rgb(shade)),order(rgb(hex)));
    }
});
test('dashes stay on the curve interval and include explicit gaps',()=>{
    const dashes=comparisonDashes(10);
    assert.deepEqual(dashes[0],[0,.24]);
    assert.ok(dashes.every(([a,b],i)=>a>=0&&b<=1&&b>a&&(!i||a>dashes[i-1][1])));
    assert.deepEqual(comparisonDashes(0),[]);
});

const familySource=await readFile(new URL('../../csaransh2/src/utils/fccFamilySelection.ts',import.meta.url),'utf8');
const familyJs=ts.transpileModule(familySource,{compilerOptions:{target:ts.ScriptTarget.ES2020,module:ts.ModuleKind.ESNext}}).outputText;
const {isFccPerfectFamily}=await import('data:text/javascript;base64,'+Buffer.from(familyJs).toString('base64'));
test('strict FCC selection distinguishes Frank and stair-rod from perfect vectors',()=>{
    for(const family of ['1/2<110>','½⟨110⟩','1/2 <110>'])assert.equal(isFccPerfectFamily(family),true);
    for(const family of ['1/3<111>','1/6<110>','1/6<112>','undetermined','110',undefined])assert.equal(isFccPerfectFamily(family),false);
});

const splitSource = await readFile(new URL('../../csaransh2/src/utils/fccSplit.ts',import.meta.url),'utf8');
const threeUrl=new URL('../../csaransh2/node_modules/three/build/three.module.js',import.meta.url).href;
const splitJs = ts.transpileModule(splitSource.replace("'three'",JSON.stringify(threeUrl)),{compilerOptions:{target:ts.ScriptTarget.ES2022,module:ts.ModuleKind.ESNext}}).outputText;
const {splitDisplay} = await import('data:text/javascript;base64,'+Buffer.from(splitJs).toString('base64'));

test('rim arcs meet linked junction endpoints and retain the width fallback elsewhere',()=>{
    const points=[[5,0,0],[0,5,0],[-5,0,0],[0,-5,0],[5,0,0]];
    const sides=points.slice(0,4).map((centroid,i)=>({state:'spread',plane:[1,-1,1],
        centroid, points:[[20,20,20],[23,23,20]], equivalent_width:.4+i*.2,
        leading_partial:[1,2,1],trailing_partial:[2,1,-1]}));
    const loop={clusterId:'a',loopIndex:2,points,glideSides:{sides}};
    const j={kind:'meeting',line:3,state:'inferred',sides:[{loop:['a',2],side:0},{loop:['a',2],side:1}],
        position:[3,3,0],line_direction:[1,1,0],length:4,burgers_a6:[1,-1,0],type:'1/6<110>'};
    const frame={structure:'fcc',boxSize:[100,100,100],loops:[loop],rimJunctions:[j]};
    const saved=JSON.stringify(frame);
    const {edges,replaced}=splitDisplay(frame);
    assert.ok(replaced.has(loop));
    assert.equal(edges.length,5);
    for(const [k,e] of edges.slice(0,4).entries()){
        const [a,b]=e.paths;
        assert.ok(a.length>4);
        for(let i=1;k>=2 && i<a.length-1;i++){
            const d=b[i].map((v,j)=>v-a[i][j]);
            assert.ok(Math.abs(Math.hypot(...d)-sides[k].equivalent_width)<1e-9);
            assert.ok(Math.abs(d[0]-d[1]+d[2])<1e-9);
            assert.ok(Math.abs(a[i][2]+b[i][2])<1e-9);
        }
        const next=edges[(k+1)%4].paths;
        for(const arc of e.paths) assert.ok(next.some(n=>Math.hypot(...n[0].map((v,i)=>v-arc.at(-1)[i]))<1e-10));
    }
    function checkEnds(features,expected) {
        for (const point of expected) {
            for (const side of features.slice(0,2)) {
                const ends=side.paths.flatMap(p=>[p[0],p.at(-1)]);
                assert.ok(ends.some(p=>Math.hypot(...p.map((x,i)=>x-point[i]))<1e-10));
            }
        }
    }
    checkEnds(edges,edges[4].paths[0]);
    const scaled=splitDisplay(frame,.9).edges;
    const [a,b]=scaled[4].paths[0];
    assert.ok(Math.abs(Math.hypot(...b.map((v,k)=>v-a[k]))-3.6)<1e-12);
    assert.deepEqual(a.map((v,k)=>(v+b[k])/2),j.position);
    checkEnds(scaled,[a,b]);
    const centered=splitDisplay({...frame,latticeConst:Math.SQRT2},.8,true).edges;
    const [ca,cb]=centered[4].paths[0];
    assert.ok(Math.abs(Math.hypot(...cb.map((x,k)=>x-ca[k]))-2.4)<1e-9);
    checkEnds(centered,[ca,cb]);
    assert.equal(splitDisplay({...frame,latticeConst:6},.8,true).edges.length,4);
    const local={...j,type:'1/3<100>',facingJumpCenter:[2,4,0]};
    const field=splitDisplay({...frame,latticeConst:Math.SQRT2,rimJunctions:[local]},.8,true,true).edges;
    const [fa,fb]=field[4].paths[0];
    assert.deepEqual(fa.map((x,k)=>(x+fb[k])/2),local.facingJumpCenter);
    checkEnds(field,[fa,fb]);
    assert.deepEqual(local.position,[3,3,0]);
    const inner=[[1.5,3.5,0],[2.8,4.8,0]];
    for(const scale of [.8,1]){
      const f=splitDisplay({...frame,latticeConst:Math.SQRT2,rimJunctions:[{...local,facingTransitionEnds:inner}]},scale,true,true,true);
      assert.deepEqual(f.edges[4].paths[0],inner); checkEnds(f.edges,inner);
    }
    // Integrated spread has one path unless a saved ribbon or a linked span supports a pair.
    const interpreted = (j,inputs=sides)=>splitDisplay({...frame,latticeConst:3.6,
        loops:[{...loop,glideSides:{sides:inputs}}],rimJunctions:[j]},.8,true,true,true,true).edges;
    const unresolved=interpreted(j);
    assert.deepEqual(unresolved.map(e=>e.paths.length),[1,1,1,1]);
    assert.ok(unresolved.every(e=>e.layer==='Merged perfect sides' && e.family==='1/2<110>' && e.record.state==='spread'));
    const registered=interpreted({...j,state:'junction',local_support:'stacking_registry',stacking_support:{reading:'same'}});
    assert.deepEqual(registered.map(e=>e.paths.length),[2,2,1,1]);
    assert.ok(registered[0].rows.some(([k,v])=>k==='Side evidence' && v.includes('registry')));
    const oneSide=interpreted({...j,sides:j.sides.map((x,i)=>({...x,facing_fault_bonds:i===0?6:1}))});
    assert.deepEqual(oneSide.map(e=>e.paths.length),[2,1,1,1]);
    assert.ok(oneSide[2].rows.some(([k,v])=>k==='Burgers sum (a/6)' && v.includes('[3,3,0]')));
    const reversed=interpreted(j,sides.map(s=>({...s,leading_partial:s.leading_partial.map(v=>-v),trailing_partial:s.trailing_partial.map(v=>-v)})));
    assert.ok(reversed[0].rows.some(([k,v])=>k==='Burgers sum (a/6)' && v.includes('[-3,-3,0]')));
    assert.equal( interpreted(j,sides.map(s=>({...s,trailing_partial:s.leading_partial}))).length,0);
    const spreadModel=splitDisplay({...frame,latticeConst:3.6,rimJunctions:[local]},.8,true,true,true,'spread').edges;
    assert.equal(spreadModel.length,4);
    assert.ok(spreadModel.every(e=>e.paths.length===2 && e.family==='1/6<112>'));
    const nearJump=spreadModel[0].paths.map(p=>p.at(-1));
    assert.ok(Math.hypot(...nearJump[0].map((v,k)=>v-nearJump[1][k]))>0);
    for (const [side,tip] of [[0,-1],[1,0]]) {
        const e=spreadModel[side];
        assert.deepEqual(e.joinedNodes,['J3']);
        for (const [i,path] of e.drawingPaths.entries()) {
            assert.ok(Math.hypot(...path.at(tip).map((v,k)=>v-local.position[k]))<1e-9);
            assert.deepEqual(path.at(tip===0 ? -1 : 0),e.paths[i].at(tip===0 ? -1 : 0));
        }
    }
    const protectedSpan=splitDisplay({...frame,latticeConst:3.6,rimJunctions:[{...local,resolved_points:inner}]},.8,true,true,true,'spread');
    assert.ok(protectedSpan.edges.every(e=>!e.drawingPaths));
    const opened=splitDisplay({...frame,latticeConst:3.6,rimJunctions:[local],loops:[{...loop,
        glideSides:{sides:sides.map(s=>({...s,equivalent_width:1.7}))}}]},.8,true,true,true,'spread');
    const tips=opened.edges[0].paths.map(p=>p.at(-1));
    assert.ok(Math.hypot(...tips[0].map((v,k)=>v-tips[1][k]))>3.6/(2*Math.SQRT2));
    for (const [i,end] of [[0,-1],[1,0]]) {
        assert.deepEqual(opened.edges[i].joinedNodes,['J3']);
        for (const rail of opened.edges[i].drawingPaths)
            assert.ok(Math.hypot(...rail.at(end).map((v,k)=>v-local.position[k]))<1e-9);
    }
    const measured={...local,line:4,state:'junction',resolved_points:inner};
    const overlap=(records)=>splitDisplay({...frame,latticeConst:3.6,rimJunctions:records},.8,true,true,true,'spread').edges;
    checkEnds(overlap([local,measured]),inner);
    checkEnds(overlap([measured,local]),inner);
    const ambiguous=overlap([measured,{...measured,line:5,resolved_points:inner.map(p=>p.map(x=>x+1))}]);
    assert.ok(ambiguous.every(e=>!e.paths.some(path=>path.some(p=>p.every((x,k)=>x===inner[0][k])))));
    const wide=splitDisplay({...frame,latticeConst:3.6,rimJunctions:[local],loops:[{...loop,
        glideSides:{sides:sides.map(s=>({...s,equivalent_width:5}))}}]},.8,true,true,true,'spread');
    assert.ok(wide.edges.every(e=>!e.drawingPaths));
    const withInner=interpreted({...local,facingTransitionEnds:inner});
    assert.deepEqual(withInner.map(e=>e.paths.length),[2,2,1,1,1]);
    checkEnds(withInner,inner);
    const registryEdge={...j,state:'junction',local_support:'stacking_registry',stacking_support:{
        reading:'same',estimated_spans:[{points:inner}]}};
    const withRegistry=interpreted(registryEdge);
    assert.equal(withRegistry.length,4);  // The evidence layer owns the registry tube.
    checkEnds(withRegistry,inner);
    const separated=interpreted({...registryEdge,stacking_support:{reading:'same',estimated_spans:[{points:inner},{points:inner}]}});
    assert.ok(separated.every(e=>e.paths.every(p=>!p.some(x=>x.every((v,k)=>v===inner[0][k])))));
    const confirmed=interpreted({...j,resolved_points:inner});
    assert.deepEqual(confirmed.map(e=>e.paths.length),[2,2,1,1]);
    checkEnds(confirmed,inner);
    const ribbon=interpreted(j,[{...sides[0],state:'ribbon'},...sides.slice(1)]);
    assert.deepEqual(ribbon.map(e=>e.paths.length),[2,1,1,1]);
    const [r1,r2]=ribbon[0].paths, mid=Math.floor(r1.length/2);
    assert.ok(Math.hypot(...r1[mid].map((v,i)=>v-r2[mid][i]))>.9*sides[0].equivalent_width);
    for (const rail of ribbon[0].paths) assert.deepEqual(rail.at(-1),ribbon[1].paths[0][0]);
    const resolved=[[3,2.8,.25],[3.5,3.3,.25]];
    checkEnds(splitDisplay({...frame,rimJunctions:[{...j,resolved_points:resolved}]},.9).edges,resolved);
    checkEnds(splitDisplay({...frame,latticeConst:3.6,rimJunctions:[{...j,resolved_points:resolved}]},.8,true).edges,resolved);
    assert.equal(edges[4].title,'J3 · candidate span');
    assert.equal(JSON.stringify(frame),saved);
    assert.equal(splitDisplay({...frame,rimJunctions:[{...j,resolved_points:[[0,0,0],[1,1,0]]}]}).edges.length,4);
    const partial={...loop,glideSides:{sides:[{...sides[0],state:'compact'},...sides.slice(1)]}};
    const mixed=splitDisplay({...frame,loops:[partial]});
    assert.ok(mixed.replaced.has(partial));
    assert.equal(mixed.edges[0].record.state,'compact');
    assert.equal(mixed.edges[0].family,'1/2<110>');
    assert.deepEqual(mixed.edges.slice(0,4).map(e=>e.paths.length),[1,2,2,2]);
    const compact=mixed.edges[0].paths[0];
    const near=(p,q)=>Math.hypot(...p.map((x,i)=>x-q[i]))<1e-9;
    assert.ok([compact[0],compact.at(-1)].some(p=>near(p,j.position)));
    // Away from an anchor the merged arc follows the center of the rim.
    const plain=splitDisplay({...frame,rimJunctions:[]}).edges[0].paths;
    const merged=splitDisplay({...frame,loops:[partial],rimJunctions:[]}).edges[0].paths[0];
    merged.slice(1,-1).forEach((p,i)=>assert.ok(near(p,plain[0][i+1].map((x,k)=>(x+plain[1][i+1][k])/2))));
    const unknown={...loop,glideSides:{sides:[{...sides[0],state:'unknown'},...sides.slice(1)]}};
    assert.equal(splitDisplay({...frame,loops:[unknown]}).replaced.size,0);
    assert.equal(splitDisplay({...frame,structure:'bcc'}).edges.length,0);
});

test('compact rim intervals stay separate and only the interval at a blue junction is excluded',()=>{
    const points=[[8,0,0],[0,8,0],[-8,0,0],[0,-8,0],[8,0,0]];
    const sides=points.slice(0,4).map(centroid=>({state:'ribbon',plane:[1,-1,1],centroid,
        equivalent_width:1,leading_partial:[1,2,1],trailing_partial:[2,1,-1]}));
    const runs=[[[6,2,0],[5.7,2.3,0]], [[5,3,0],[3,5,0]], [[-8,1,0],[-8,-1,0]]]
        .map(points=>({points,cells:1,min_bonds:5}));
    const loop={clusterId:'a',loopIndex:0,burgersType:'1/2<110>',orientFull:[1,1,0],points,
        glideSides:{sides,compact_runs:runs}};
    const j={kind:'meeting',line:1,type:'1/3<100>',state:'inferred',position:[4,4,0],
        sides:[{loop:['a',0],side:0},{loop:['a',0],side:1}]};
    const frame={structure:'fcc',boxSize:[100,100,100],latticeConst:3.6,loops:[loop],rimJunctions:[j]};
    const read=frame=>splitDisplay(frame,.8,true,true,true,'spread').edges;
    const edges=read(frame);
    const compact=edges.filter(e=>e.layer==='Local perfect segments');
    assert.deepEqual(compact.map(e=>e.paths[0]),[runs[0].points,runs[2].points]);
    const {compactAtBlue}=splitDisplay(frame,.8,true,true,true,'spread');
    assert.deepEqual(compactAtBlue.get(j),[{length:Math.sqrt(8),counted:false}]);
    const red=read({...frame,rimJunctions:[{...j,type:'1/6<110>'}]});
    assert.deepEqual(red.filter(e=>e.layer==='Local perfect segments').map(e=>e.paths[0]),runs.map(r=>r.points));
    const rails=edges.filter(e=>e.layer==='Modeled Shockley sides').flatMap(e=>e.paths);
    for (const r of [runs[0],runs[2]]) for (const end of r.points) {
        assert.equal(rails.filter(path=>[path[0],path.at(-1)].some(p=>p.every((x,k)=>Math.abs(x-end[k])<1e-8))).length,2);
    }
    const confirmed=read({...frame,rimJunctions:[{...j,state:'junction'}]});
    assert.deepEqual(confirmed.filter(e=>e.layer==='Local perfect segments').map(e=>e.paths[0]),[runs[0].points,runs[2].points]);
    const tentative={...j,local_support:'bonds_apart',stacking_support:{reading:'silent'}};
    const repeated={points:[[5,3,0],[4,4,0],[3,5,0]],cells:2,min_bonds:5};
    const withRun={...frame,loops:[{...loop,glideSides:{sides,compact_runs:[repeated]}}],rimJunctions:[tentative]};
    const model=frame=>splitDisplay(frame,.8,true,true,true,'spread');
    const perfect=frame=>model(frame).edges.filter(e=>e.layer==='Local perfect segments').length;
    assert.equal(perfect(withRun),1);
    assert.equal(model(withRun).compactAtBlue.get(tentative)[0].counted,true);
    assert.equal(perfect({...withRun,latticeConst:6}),0);
    for (const protectedEvidence of [{state:'junction'}, {state:'provisional'}, {resolved_points:[[0,0,0],[1,0,0]]},
        {facingTransitionEnds:[[0,0,0],[1,0,0]]}, {local_support:'individual_bonds'}, {stacking_support:{reading:'same'}}, {stacking_support:{reading:'same_class'}}]) {
        assert.equal(perfect({...withRun,rimJunctions:[{...tentative,...protectedEvidence}]}),0);
    }
    for (const key of ['record','resolved']) {
        assert.equal(perfect({...withRun,fccClosure:{[key]:{0:{reading:'matches'}}}}),0);
        assert.equal(perfect({...withRun,fccClosure:{[key]:{0:{reading:'insufficient',path_vectors_a6:[[0,0,2]]}}}}),0);
    }
    assert.equal(perfect({...withRun,rimJunctions:[tentative,{...tentative,state:'junction',position:[-8,0,0]}]}),0);

});

test('only supported gaps between accepted perfect patches become one connected pipe',()=>{
    const points=[[8,0,0],[0,8,0],[-8,0,0],[0,-8,0],[8,0,0]];
    const sides=points.slice(0,4).map(centroid=>({state:'ribbon',plane:[1,-1,1],centroid,
        equivalent_width:1,leading_partial:[1,2,1],trailing_partial:[2,1,-1]}));
    const runs=[[[7,1,0],[6,2,0]],[[5,3,0],[4,4,0]],[[3,5,0],[2,6,0]]]
        .map(points=>({points,cells:1,min_bonds:5}));
    function bridge(index) {
        return {points:[runs[index].points[1],runs[index+1].points[0]],cells:1,
            min_bonds:4,max_transverse_fraction:.4,transverse_limit:.5};
    }
    runs[0].bridge_to_next=bridge(0);
    runs[1].bridge_to_next=bridge(1);
    const loop={clusterId:'a',loopIndex:0,burgersType:'1/2<110>',orientFull:[1,1,0],points,glideSides:{sides,compact_runs:runs}};
    const frame={structure:'fcc',boxSize:[100,100,100],latticeConst:3.6,loops:[loop],rimJunctions:[]};
    const edges=()=>splitDisplay(frame,.8,true,true,true,'spread').edges;
    const pipes=()=>edges().filter(e=>e.layer==='Local perfect segments');
    assert.deepEqual(pipes().map(e=>e.paths),[[runs.flatMap(r=>r.points)]]);
    assert.ok(pipes()[0].rows.some(([k,v])=>k==='Joined intervals' && v==='2'));
    const rails=edges().filter(e=>e.layer==='Modeled Shockley sides').flatMap(e=>e.paths);
    for (const r of [runs[0].points[0],runs[2].points[1]]) {
        assert.equal(rails.filter(p=>[p[0],p.at(-1)].some(q=>q.every((v,k)=>Math.abs(v-r[k])<1e-7))).length,2);
    }
    runs[0].bridge_to_next.max_transverse_fraction=.5;
    assert.equal(pipes().length,2);
    runs[0].bridge_to_next=bridge(0);
    frame.rimJunctions=[{kind:'meeting',line:0,type:'1/3<100>',state:'junction',position:[5.5,2.5,0],
        sides:[{loop:['a',0],side:0},{loop:['a',0],side:1}]}];
    assert.equal(pipes().length,2);
});

test('collective slip needs an independent sample or an accepted adjoining compact patch',()=>{
    const points=[[8,0,0],[0,8,0],[-8,0,0],[0,-8,0],[8,0,0]];
    const sides=points.slice(0,4).map(centroid=>({state:'ribbon',plane:[1,-1,1],centroid,
        equivalent_width:1,leading_partial:[1,2,1],trailing_partial:[2,1,-1]}));
    const field={points:[[6,2,0],[5,3,0],[4,4,0],[3,5,0]],min_plane_bonds:4,independent_from:[-1,-1,0],undersampled_at:[0,2]};
    const glideSides={sides,compact_field_runs:[field],compact_runs:[]};
    const loop={clusterId:'a',loopIndex:0,burgersType:'1/2<110>',orientFull:[1,1,0],points,glideSides};
    const frame={structure:'fcc',boxSize:[100,100,100],latticeConst:3.6,loops:[loop],rimJunctions:[]};
    const pipes=()=>splitDisplay(frame,.8,true,true,true,'spread').edges.filter(e=>e.layer==='Local perfect segments');
    assert.deepEqual(pipes().map(e=>e.paths),[[field.points]]);
    field.independent_from=[-1,-1,-1];
    assert.equal(pipes().length,0);
    glideSides.compact_runs.push({points:[[7,1,0],[6,2,0]],cells:1,min_bonds:4});
    assert.deepEqual(pipes().map(e=>e.paths),[[[[7,1,0],...field.points]]]);
    assert.ok(pipes()[0].rows.some(([label])=>label==='Collective-field length (Å)'));
    const single={points:field.points.slice(0,2),min_plane_bonds:4,extension_from:'start'};
    glideSides.compact_field_runs=[single];
    assert.deepEqual(pipes()[0].paths,[[[7,1,0],...single.points]]);
    single.extension_from='end';
    assert.deepEqual(pipes()[0].paths,[glideSides.compact_runs[0].points]);
    glideSides.compact_field_runs=[field];
    field.bracketed=true;
    assert.equal(pipes().length,1);
    assert.deepEqual(pipes()[0].paths,[glideSides.compact_runs[0].points]);
    glideSides.compact_runs.push({points:[[3,5,0],[2,6,0]],cells:1,min_bonds:4});
    assert.deepEqual(pipes()[0].paths,[[[7,1,0],...field.points,[2,6,0]]]);
    delete field.bracketed;
    glideSides.compact_runs.pop();
    frame.rimJunctions.push({kind:'meeting',line:0,type:'1/3<100>',state:'junction',position:[4.5,3.5,0],
        sides:[{loop:['a',0],side:0},{loop:['a',0],side:1}]});
    assert.ok(pipes()[0].paths[0].every(p=>p[0]>=5));
    field.two_plane_limb=true;
    assert.deepEqual(pipes().map(e=>e.paths),[[glideSides.compact_runs[0].points]]);
    frame.rimJunctions=[];
    glideSides.compact_runs=[];
    field.independent_from=[-1,-1,0];
    assert.deepEqual(pipes().map(e=>e.paths),[[field.points]]);

});

const displacementSource=await readFile(new URL('../../csaransh2/src/utils/fccDisplacement.ts',import.meta.url),'utf8');
const displacementJs=ts.transpileModule(displacementSource,{compilerOptions:{target:ts.ScriptTarget.ES2022,module:ts.ModuleKind.ESNext}}).outputText;
const {displacementView}=await import('data:text/javascript;base64,'+Buffer.from(displacementJs).toString('base64'));

test('FCC specimen field keeps site displacements and signed cross-plane jumps distinct',()=>{
    const frame={boxSize:[20,20,20],latticeConst:4,loops:[],fccDisplacementField:{
        sites:[[1,1,0,0.2,0,0],[-1,-1,0,0.6,0,0]],jumps:[[0,0,0,-1,-1,0,0.4,0,0]],endpoints:[[0,1]]}};
    const record={layer:'Modeled Shockley sides',record:{plane:[1,1,1],jump_samples:[[20,0,0,0.6]]}};
    const jump=displacementView(frame,'signature',record).arrows;
    assert.equal(jump.length,1);assert.equal(jump[0].delta[0],-0.4);assert.ok(jump[0].strong);
    const atoms=displacementView(frame,'contributors',record).arrows;
    assert.deepEqual(atoms.map(a=>a.delta[0]),[0.2,0.6]);
    assert.equal(displacementView(frame,'jumps').arrows[0].delta[0],0.4);
    assert.equal(displacementView(frame,'signature',{layer:'DXA segments',record:{}}).arrows.length,0);
    record.record.jump_samples=[[20.1,0,0,0.6]];
    assert.equal(displacementView(frame,'signature',record).arrows.length,0);
});
