import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {createRequire} from 'node:module';
const require=createRequire(new URL('../../csaransh2/package.json',import.meta.url));
const ts=require('typescript');
const source=await readFile(new URL('../../csaransh2/src/utils/fccCore.ts',import.meta.url),'utf8');
const js=ts.transpileModule(source,{compilerOptions:{target:ts.ScriptTarget.ES2020,module:ts.ModuleKind.ESNext}}).outputText;
const {coreLineModel,pathLength}=await import('data:text/javascript;base64,'+Buffer.from(js).toString('base64'));

const square=(s,z=0)=>[[0,0,z],[s,0,z],[s,s,z],[0,s,z]];
function frame(){
    const perfect={clusterId:'1',loopIndex:0,burgersType:'1/2<110>',points:square(10),glideSides:{kind:'perfect',
        compact_runs:[{points:[[0,0,0],[4,0,0]],cells:2}],
        rim_partition:{unread:[{points:[[10,4,0],[10,10,0]],length:6}]},
        sides:[{plane:[1,1,1],rim_spans:[{length:6,partials:[{points:[[4,0,0],[7,1,0],[10,0,0]]},{points:[[4,0,0],[7,-1,0],[10,0,0]]}],partials_a6:[[1,1,-2],[2,-1,-1]]}]},
               {plane:[1,-1,1],rim_spans:[{length:5}]},
               {plane:[-1,1,1],rim_spans:[{length:4,line:[[10,0,0],[10,4,0]]}]}]}};
    const unsplit={clusterId:'2',loopIndex:0,burgersType:'1/2<110>',points:square(3),glideSides:{kind:'perfect',compact_runs:[],sides:[{plane:[1,1,1]}]}};
    const frank={clusterId:'3',loopIndex:0,burgersType:'1/3<111>',points:square(8),glideSides:{kind:'frank',frank_lines:{
        frank:[{points:[[0,0,5],[0,8,5],[8,8,5]],cells:6}],
        stair_rods:[{side:0,plane:[1,1,-1],burgers_a6:[1,1,0],points:[[8,8,5],[8,0,5]]}],
        shockley:[{side:0,plane:[1,1,-1],burgers_a6:[1,1,2],width_rows:1,points:[[8,8,5],[9,4,5],[8,0,5]]}]}}};
    const face={clusterId:'shockley',loopIndex:0,burgersType:'1/6<112>',points:square(2),isChild:true,childRole:'tetrahedron_face',parentComposite:'tetrahedron:0'};
    const free={clusterId:'shockley',loopIndex:1,burgersType:'1/6<112>',points:square(2)};
    return {structure:'fcc',loops:[perfect,unsplit,frank,face,free],lines:[{lineSource:'dxa',burgersType:'1/6<110>',length:7.5,mainPoints:[[0,0,0],[7.5,0,0]]}],
        rimJunctions:[],fccRimFaultContent:{junction_length:{'1/6<110>':12,'1/3<100>':2}}};
}

test('the core model draws only measured lines and counts exactly what it draws',()=>{
    const f=frame();
    const m=coreLineModel(f);
    const layers=m.edges.map(e=>e.layer).sort();
    assert.deepEqual(layers,['Core Shockley partials','Core Shockley partials','Core Shockley partials','Core unread rim','Core ½⟨110⟩ segments','Frank Shockley partials','Frank rim lines','Frank stair-rods','Free fault outlines','Joined fault patches']);
    // split loops are replaced by their lines; an unsplit loop keeps its contour, counted as perfect line
    assert.ok(Math.abs(m.savi['1/2<110>']-(4+12))<1e-9);                       // run + unsplit contour
    // two drawn partials, the side without measured partials as twice its span, the Frank Shockley path, the free fault contour
    // the unresolved pair is drawn once on the rim and counted twice; the unread rim is drawn, not counted;
    // the free fault outline is shown and counted apart, the joined face patch is shown and not counted
    const partials=m.edges.filter(e=>e.layer==='Core Shockley partials' || e.layer==='Frank Shockley partials').reduce((n,e)=>n+pathLength(e.paths[0]),0);
    assert.ok(Math.abs(m.savi['1/6<112>']-(partials+4+2*5))<1e-9);
    assert.equal(m.edges.find(e=>e.layer==='Joined fault patches').family, '1/6<112>');
    assert.equal(m.freeOutlines,8);
    assert.deepEqual([...m.replaced].map(l=>l.clusterId+'/'+l.loopIndex).sort(),['1/0','3/0','shockley/0','shockley/1']);
    assert.ok(Math.abs(m.savi['1/3<111>']-16)<1e-9);
    // junction families as the core counts them (the stair-rod is a junction record there too)
    assert.equal(m.savi['1/6<110>'],12);
    assert.equal(m.savi['1/3<100>'],2);
    assert.equal(m.dxa['1/6<110>'],7.5);
});

test('frames of other structures give an empty model',()=>{
    const m=coreLineModel({...frame(),structure:'bcc'});
    assert.equal(m.edges.length,0);
    assert.equal(Object.values(m.savi).reduce((a,b)=>a+b,0),0);
});

test('without the core summary, stretches of a tetrahedron edge are counted with the edge',()=>{
    const f={structure:'fcc',loops:[],lines:[],rimJunctions:[
        {state:'junction',type:'1/6<110>',kind:'meeting',length:12.8,within_tetrahedron:0},
        {state:'junction',type:'1/6<110>',kind:'tetrahedron_edge',length:19.3},
        {state:'junction',type:'1/6<110>',kind:'meeting',length:5.0}]};
    const m=coreLineModel(f);
    assert.ok(Math.abs(m.savi['1/6<110>']-24.3)<1e-9);
    // with the summary, the summary is what is counted
    const g=coreLineModel({...f,fccRimFaultContent:{junction_length:{'1/6<110>':115.5}}});
    assert.equal(g.savi['1/6<110>'],115.5);
});
