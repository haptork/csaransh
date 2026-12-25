import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {createRequire} from 'node:module';
const require=createRequire(new URL('../../csaransh2/package.json',import.meta.url));
const ts=require('typescript');
const tr=async f=>ts.transpileModule(await readFile(new URL('../../csaransh2/src/'+f,import.meta.url),'utf8'),
    {compilerOptions:{target:ts.ScriptTarget.ES2020,module:ts.ModuleKind.ESNext}}).outputText;
const url=js=>'data:text/javascript;base64,'+Buffer.from(js).toString('base64');
const types=url(await tr('types.ts'));
const {fccEvidence,tetrahedronEdgeRows}=await import(url((await tr('utils/fccEvidence.ts')).replace("'../types'","'"+types+"'")));

// one closed tetrahedron (081-cu-50-4 pattern): an upper edge with no measured line near it whose circuit
// matches, and a base edge that lies along a measured stair-rod but whose circuit reads zero
function frame(){
    const up=[[0,0,0],[10,0,0]], base=[[0,10,0],[10,10,0]];
    return {structure:'fcc',loops:[],rimJunctions:[
        {kind:'frank_edge',line:7,state:'junction',type:'1/6<110>',burgers_a6:[1,0,1],position:[5,10,0],bond_extent:{points:base}},
        {kind:'tetrahedron_edge',edge:'upper',state:'junction',type:'1/6<110>',burgers_a6:[1,1,0],length:10,points:up,position:[5,0,0],
         supported_fraction:0,supported_length:0,support:[]},
        {kind:'tetrahedron_edge',edge:'base',state:'junction',type:'1/6<110>',burgers_a6:[1,0,1],length:10,points:base,position:[5,10,0],
         supported_fraction:1,supported_length:10,support:[0]}],
        fccClosure:{record:{1:{reading:'insufficient',usable_circuits:2},2:{reading:'different',circuit_b6:[0,0,0],usable_circuits:2}},
                    separate:{1:{reading:'matches',circuit_b6:[1,1,0],usable_circuits:3},
                              2:{reading:'different',circuit_b6:[0,0,0],usable_circuits:2,conditional:true,all_support_reading:'matches',all_support_b6:[1,0,1]}}},
        faultTetrahedra:[{state:'closed',vacancies:15,edge_length:10,apex:[0,0,5],edges:[
            {kind:'upper',burgers_a6:[1,1,0],length:10,points:up,type:'1/6<110>'},{kind:'base',burgers_a6:[1,0,1],length:10,points:base,type:'1/6<110>'}]}]};
}

test('a tetrahedron edge shows its support and its circuit apart, with a plain reading',()=>{
    const f=frame();
    const up=tetrahedronEdgeRows(f,1), base=tetrahedronEdgeRows(f,2);
    assert.equal(up['Near measured lines'],'0 % (0.0 of 10.0 Å)');
    assert.equal(up['Measured lines it lies along'],'none of this vector in the stage’s pool');
    assert.match(up['Circuit, one network'],/^insufficient/);
    assert.match(up['Circuit, model and measured lines apart'],/^matches \[1 1 0\]/);
    assert.equal(up['Reading'],'Circuit confirms this edge');
    assert.equal(base['Near measured lines'],'100 % (10.0 of 10.0 Å)');
    assert.equal(base['Measured lines it lies along'],'J7');
    assert.equal(base['Reading'],'Local conflict: the circuit about this edge reads [0 0 0] (a/6)');
    assert.equal(base['Conditional on ownership'],'yes: setting aside every nearby support line reads matches [1 0 1]');
    assert.equal(up['Conditional on ownership'],undefined);
});

test('an insufficient reading says whether paths were built at all',()=>{
    const f=frame();
    f.fccClosure.separate[1]={reading:'insufficient',usable_circuits:3,distinct_target_only_paths:1};
    const r=tetrahedronEdgeRows(f,1);
    assert.equal(r['Reading'],'Insufficient independent target-only paths (1 of the 2 needed, from 3 atomic paths) (no vote either way)');
    assert.equal(r['Circuit, model and measured lines apart'],'insufficient · atomic paths 3 · target-only 1');
    f.fccClosure.separate[1]={reading:'insufficient',usable_circuits:0,distinct_target_only_paths:0};
    assert.equal(tetrahedronEdgeRows(f,1)['Reading'],'No usable atomic path (no vote either way)');
    f.fccClosure.separate[1]={reading:'insufficient',usable_circuits:3};
    assert.equal(tetrahedronEdgeRows(f,1)['Reading'],'Insufficient independent target-only paths (no vote either way)');
});

test('the drawn edge of the tetrahedron carries the same rows as its junction record',()=>{
    const rows=Object.fromEntries(fccEvidence(frame()).filter(e=>e.layer==='Tetrahedron edges').flatMap(e=>e.rows.map(([k,v])=>[e.record.kind+'|'+k,v])));
    assert.equal(rows['upper|Reading'],'Circuit confirms this edge');
    assert.match(rows['base|Reading'],/^Local conflict/);
    assert.equal(rows['base|Near measured lines'],'100 % (10.0 of 10.0 Å)');
});
