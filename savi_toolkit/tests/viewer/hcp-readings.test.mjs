import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {createRequire} from 'node:module';
const require=createRequire(new URL('../../csaransh2/package.json',import.meta.url));
const ts=require('typescript');
const src=await readFile(new URL('../../csaransh2/src/types.ts',import.meta.url),'utf8');
const js=ts.transpileModule(src,{compilerOptions:{target:ts.ScriptTarget.ES2020,module:ts.ModuleKind.ESNext}}).outputText;
const T=await import('data:text/javascript;base64,'+Buffer.from(js).toString('base64'));
const python=await readFile(new URL('./studio_labels.py',import.meta.url),'utf8');
const table=name=>Object.fromEntries([...python.match(new RegExp(name+' = \\{([^}]*)\\}'))[1].matchAll(/'([^']+)': '([^']+)'/g)].map(m=>[m[1],m[2]]));

test('the viewer and the statistics name the composite readings alike',()=>{
    assert.deepEqual(table('COMPOSITE_READING'),T.HCP_COMPOSITE_READING);
    assert.equal(Object.keys(T.HCP_COMPOSITE_READING).length,5);
    assert.ok(!/UNDETERMINED_READING/.test(python));            // no "tentative" category left in the statistics
});
test('a contour without a single vector is named by the family its members fix, as contour_class',()=>{
    const u=(status,more={})=>({burgersType:'undetermined',burgersAnnotation:{status,...more}});
    const c=status=>({burgersType:'||#',burgersAnnotation:{status}});
    assert.equal(T.hcpReadingLabel(u('tentative_half_step',{family:'c/2+p'})),'c/2+p');
    assert.equal(T.hcpReadingLabel(u('tentative_ca',{family:'c+a'})),'c+a');
    assert.equal(T.hcpReadingLabel(u('member_direction_distribution',{members:4,halfStepMembers:4})),'c/2+p');
    assert.equal(T.hcpReadingLabel(u('member_direction_distribution',{family:'c'})),'c');
    assert.equal(T.hcpReadingLabel(u('partial_outside_mode',{family:'c/2'})),'c/2');
    assert.equal(T.hcpReadingLabel(u('tentative_half_step')),'Insufficient directional evidence');
    assert.equal(T.hcpBurgersFamily(u('tentative_ca',{family:'c+a'})),'c+a');
    assert.equal(T.hcpContourClass({status:'tentative_c',family:'c'}).scope,'members and their resultant; fewer members than a standard assignment asks');
    // the class the export attached wins
    assert.equal(T.hcpReadingLabel({...u('tentative_ca'),burgersEvidenceClass:{label:'c+a',family:'c+a',basis:'tentative_ca'}}),'c+a');
    for(const l of ['tentative_half_step','tentative_ca','tentative_c','member_direction_distribution','partial_outside_mode'].map(st=>T.hcpReadingLabel(u(st,{family:'c'}))))
        assert.ok(!/tentative|unassigned|perfect-only/i.test(l),l);
    assert.equal(T.hcpReadingLabel(c('c_ca_composite')),'Mixed (c and c+a)');
    assert.equal(T.hcpReadingLabel(c('two_ca_composite')),'Mixed (two c+a)');
    assert.equal(T.hcpReadingLabel(u('c_ca_composite')),'Insufficient directional evidence');
    assert.equal(T.hcpReadingLabel(c('tentative_ca')),undefined);
    assert.equal(T.hcpReadingLabel({burgersType:'1/3<11-23>',burgersAnnotation:{status:'tentative_ca'}}),undefined);
    assert.equal(T.hcpReadingLabel({burgersType:'undetermined'}),undefined);
});
test('the evidence row says what the family rests on, then the sentence the loop stage wrote',()=>{
    const reason='3 of 4 members read one half-step, 1/6<20-23> (c/2+p), a partial vector.';
    assert.equal(T.hcpReadingEvidence({burgersType:'undetermined',burgersAnnotation:{status:'tentative_half_step',reason}}),reason);
    assert.equal(T.hcpReadingEvidence({burgersType:'undetermined',burgersAnnotation:{status:'tentative_half_step',family:'c/2+p',reason}}),
        'Members and their resultant; fewer members than a standard assignment asks. '+reason);
    const old={burgersType:'undetermined',burgersAnnotation:{status:'tentative_ca',nonbasalMembers:8,standardMinimum:10}};
    assert.match(T.hcpReadingEvidence(old),/8 non-basal members; a standard assignment asks 10/);
    assert.equal(T.hcpReadingEvidence({burgersType:'1/3<11-20>',burgersAnnotation:{status:'tentative_ca',reason}}),undefined);
});
test('the viewer counts what the statistics count: outlines that count no line are named apart',()=>{
    const p={burgersType:'1/3<10-10>',length:98,basalShear:{previous:'1/3<11-20>',parent:{burgers_type:'1/3<11-23>',length:170,shown:'parent'}}};
    assert.equal(T.hcpUncounted(p),T.WITH_PARENT);
    assert.deepEqual(T.hcpCountedRecords(p),[]);
    const partial={...p,basalShear:{...p.basalShear,parent:{...p.basalShear.parent,shown:'partials'}}};
    assert.equal(T.hcpUncounted(partial),null);
    assert.deepEqual(T.hcpCountedRecords(partial),[{family:'p',length:98}]);
    const lone={burgersType:'1/3<10-10>',length:40,basalShear:{previous:'1/3<11-20>'}};
    assert.deepEqual(T.hcpCountedRecords(lone),[{family:'p',length:40}]);
    const small={burgersType:'1/3<11-23>',length:30,smallUnread:{reason:'fewer atoms than two layers',interstitials:5,read_as:'1/3<11-23>'}};
    assert.equal(T.hcpUncounted(small),T.TOO_FEW_ATOMS);
    assert.deepEqual(T.hcpCountedRecords(small),[]);
    assert.equal(T.hcpUncounted({burgersType:'1/3<11-20>',collective:{verdict:'not collective'}}),T.NOT_COLLECTIVE);
    assert.equal(T.hcpUncounted({...small,isChild:true}),null);
});
test('tentative readings share one morphology mark and composites keep theirs',()=>{
    for(const s of ['tentative_ca','tentative_c','tentative_half_step']) assert.equal(T.loopMorphology({burgersType:'undetermined',burgersAnnotation:{status:s}}),'||-!');
    assert.equal(T.loopMorphology({burgersType:'undetermined',burgersAnnotation:{status:'partial_outside_mode'}}),undefined);
    assert.equal(T.loopMorphology({burgersType:'||#',burgersAnnotation:{status:'c_dominated_composite'}}),'||#c');
    assert.equal(T.loopMorphology({burgersType:'||#',burgersAnnotation:{status:'c_ca_composite'}}),'||#');
});

test('a measured periodic rim keeps each physical chord and its segment index for picking', async () => {
    const {fileURLToPath} = await import('node:url');
    const three = require('three');
    const result = require('esbuild').buildSync({
        entryPoints: [fileURLToPath(new URL('../../csaransh2/src/renderers/LoopRenderer.ts', import.meta.url))],
        platform: 'node', format: 'cjs', packages: 'external', bundle: true, write: false
    });
    const module = {exports: {}};
    new Function('require', 'module', 'exports', result.outputFiles[0].text)(require, module, module.exports);
    const scene = new three.Scene();
    const renderer = new module.exports.LoopRenderer(scene);
    const points = [[9, 4, 3], [1, 4, 3], [1, 6, 5], [9, 4, 3]];
    const loop = {points, clusterId: 1, loopIndex: 0, loopType: 'interstitial',
        burgersType: '<0001>', displayFamily: '<c>', displayOrientation: '<c>', isSignificant: true,
        rimSurface: {model: 'two_planes_shared_crease'},
        characterAnalysis: {segments: points.slice(1).map(() => ({screw_fraction: 0}))}};
    renderer.render([loop], 'hcp', [10, 10, 10]);
    const meshes = scene.getObjectByName('loops').children;
    assert.deepEqual(meshes.map(m => m.userData.measuredSegmentIndex), [0, 1, 2]);
    assert.ok(meshes.every(m => m.userData.loopData === loop));
    assert.deepEqual(meshes.map(m => m.position.toArray()), [[10,4,3],[11,5,4],[10,5,4]]);
    assert.deepEqual(meshes.map(m => m.geometry.parameters.height), [2, Math.sqrt(8), Math.sqrt(12)]);
});

test('a qualified HCP family is counted once with its own evidence label and parent hue',()=>{
    const label='c/2+p-type (tentative)';
    const loop={burgersType:'undetermined',length:25.4,burgersEvidenceClass:{label,family:'c/2+p',basis:'tentative_half_step'}};
    assert.deepEqual(T.hcpCountedRecords(loop),[{family:label,length:25.4}]);
    assert.equal(T.hcpReadingLabel(loop),label);
    assert.equal(T.hcpFamilyColour(label),T.HCP_FAMILY_COLOURS['c/2+p']);
});

test('the summary of a contour says what is counted and names its Burgers vector first',async()=>{
    const {readFile}=await import('node:fs/promises');
    const {createRequire}=await import('node:module');
    const require=createRequire(new URL('../../csaransh2/package.json',import.meta.url));
    const ts=require('typescript');
    const src=await readFile(new URL('../../csaransh2/src/types.ts',import.meta.url),'utf8');
    const js=ts.transpileModule(src,{compilerOptions:{target:ts.ScriptTarget.ES2020,module:ts.ModuleKind.ESNext}}).outputText;
    const T=await import('data:text/javascript;base64,'+Buffer.from(js).toString('base64'));
    const seg=(cls,name,length,role)=>({cls,name,length,role,closed:false,points:[[0,0,0],[1,0,0]]});
    const base={clusterId:'3',points:[[0,0,0],[1,0,0],[1,1,0]],loopType:'interstitial'};
    // 3 nm c+a at NVT 3000 (Zr MA3), strict perfect: one sheet counted by its segments, a c+a contour, a tube wall, a disordered sheet
    const sheet={...base,loopIndex:5,burgersType:'||#',length:59.4,nSia:12,compositeId:'3:5',composite:{segments:[
        seg('half','Frank 1/6[20-23]',29.3,'rim'),seg('half','Frank 1/6[0-223]',30.1,'rim'),
        seg('a','<a> 1/3[11-20]: division between c/2+p at 30 deg and c/2+p at 270 deg',17.0,'division'),seg('p','p 1/3[-1010]',7.8,'division')]}};
    let s=T.hcpLoopSummary(sheet);
    assert.equal(s.kind,'Composite loop'); assert.equal(s.counted,true); assert.equal(s.status,'Counted');
    assert.deepEqual(s.countedBy.map(r=>[r.family,Math.round(r.length*10)/10]),[['c/2+p',59.4],['a',17],['p',7.8]]);
    assert.equal(s.vector,'by rim segment: c/2+p, a, p'); assert.equal(s.vectorFamily,null);
    s=T.hcpLoopSummary({...base,loopIndex:3,burgersType:'1/3<11-23>',displayOrientation:'<c+a> [2 -1 -1 3]',length:46.9,nSia:7});
    assert.equal(s.kind,'Loop'); assert.equal(s.counted,true); assert.equal(s.vectorFamily,'c+a');
    assert.equal(s.vector,'<c+a> [2 -1 -1 3]'); assert.deepEqual(s.countedBy,[{family:'c+a',length:46.9}]);
    s=T.hcpLoopSummary({...base,loopIndex:2,burgersType:'||#',length:61.2,isChild:true,childRole:'tube_wall',parentComposite:'3:5',
        composite:{segments:[seg('unresolved','unresolved',61.2)]}});
    assert.equal(s.kind,'Tube wall'); assert.equal(s.counted,false);
    assert.equal(s.status,'Not counted: wall of the fault tube, attached to loop 5'); assert.deepEqual(s.countedBy,[]); assert.equal(s.vector,'none counted');
    s=T.hcpLoopSummary({...sheet,loopIndex:4,collective:{verdict:'not collective'}});
    assert.equal(s.kind,'Disordered cluster outline'); assert.equal(s.status,'Not counted: no collective displacement'); assert.deepEqual(s.countedBy,[]);
    s=T.hcpLoopSummary({...base,loopIndex:0,burgersType:'1/6<20-23>',length:71.5,partialOf:{burgers_type:'<0001>',length:102.2,pieces:4}});
    assert.equal(s.kind,'Partial loop'); assert.equal(s.counted,true); assert.equal(s.vectorFamily,'c/2+p');
});
test('linked partial lines are counted once each and their piece outlines count nothing (HD-005)',()=>{
    const pts=[[0,0,0],[10,0,0]];
    const net=(family,length,more={})=>({lineType:'free',lineSource:'hcp_partial',mainPoints:pts,burgersType:family,length,
        network:{cluster:'1',line:0,counted:true,...more}});
    const lines=[net('1/3<10-10>',59.5),net('c/2+p',21.3),net('1/3<10-10>',44.2,{counted:false}),net('1/3<10-10>',5,{bridge:true,counted:false}),
        {lineType:'free',lineSource:'hcp_partial',mainPoints:pts,burgersType:'1/3<10-10>',length:30,rimModel:{cluster:'1',loopIndex:0}}];
    assert.deepEqual(T.hcpLinkedRecords(lines),[{family:'p',length:59.5},{family:'c/2+p',length:21.3}]);
    assert.ok(lines.every(T.isHcpNetworkLine)); assert.deepEqual(lines.map(T.isHcpLinkedLine),[true,true,true,true,false]);
    // a linked line takes its family colour in and out of a comparison
    assert.equal(T.getDislocationLineColor(lines[0],'hcp'),T.hcpFamilyColour('p'));
    assert.equal(T.getDislocationLineColor(lines[1],'hcp'),T.hcpFamilyColour('c/2+p'));
    const piece={clusterId:'1',loopIndex:0,points:[[0,0,0],[1,0,0],[1,1,0]],loopType:'interstitial',burgersType:'1/6<20-23>',length:64,
        partialOf:{burgers_type:'1/3<11-23>',length:149,pieces:8},networkOutline:{lines:12,counts:'all measured partial lines'}};
    assert.equal(T.hcpUncounted(piece),T.NETWORK_OUTLINE); assert.ok(T.hcpContextOutline(piece)); assert.deepEqual(T.hcpCountedRecords(piece),[]);
    const s=T.hcpLoopSummary(piece);
    assert.equal(s.kind,'Outline of the atoms'); assert.equal(s.status,'Not counted: its partial lines are drawn and counted as measured');
    assert.equal(T.hcpPartialFamily('1/3<11-23>'),'c+a');
});
test('a parent loop is not counted on top of its partial lines; c+p, rim stretches and required lines are counted (HD-005)',async()=>{
    const pts=[[0,0,0],[10,0,0]];
    const net=(family,length,more={})=>({lineType:'free',lineSource:'hcp_partial',mainPoints:pts,burgersType:family,length,
        network:{cluster:'1',line:0,counted:true,...more}});
    // a c+p line, a stretch of the parent's own rim, the c+a line two nodes require, a resolved partial and a fragment
    const lines=[net('c+p',143,{inferred_length:41}),net('1/3<11-23>',22,{rim:true,loop:0}),net('1/3<11-23>',10,{between_nodes:[1,3],inferred_length:10}),
        net('c/2+p',53,{counted:false,not_counted:'one of the two partials of the c+p line beside it, which is counted'}),
        net('1/3<10-10>',7.6,{counted:false,not_counted:'fragment shorter than three lattice spacings that joins no line'})];
    assert.deepEqual(T.hcpLinkedRecords(lines),[{family:'c+p',length:143},{family:'c+a',length:22},{family:'c+a',length:10}]);
    assert.match(T.HCP_FAMILY_COLOURS['c+p'],/^#[0-9a-f]{6}$/);
    assert.equal(T.getDislocationLineColor(lines[0],'hcp'),T.hcpFamilyColour('c+p'));
    assert.notEqual(T.hcpFamilyColour('c+p'),T.hcpFamilyColour('c/2+p'));
    const parent={clusterId:'1',loopIndex:0,points:[[0,0,0],[1,0,0],[1,1,0]],loopType:'interstitial',burgersType:'1/3<11-23>',length:170,
        networkOutline:{lines:18,counts:'all measured partial lines',parent:true,covered:1,own_length:0}};
    assert.equal(T.hcpUncounted(parent),T.NETWORK_PARENT); assert.deepEqual(T.hcpCountedRecords(parent),[]);
    const s=T.hcpLoopSummary(parent);
    assert.equal(s.kind,'Parent loop'); assert.equal(s.status,'Not counted: counted as its measured partial lines');
    // the outlines the lines replace follow the context-outline switch, as every other uncounted outline does
    const renderer=await readFile(new URL('../../csaransh2/src/renderers/LoopRenderer.ts',import.meta.url),'utf8');
    assert.match(renderer,/const contextVisible = this\.currentVisibility\.showContextOutlines !== false \|\| !hcpUncounted\(loop\);/);
    // the hover states the part of a line followed by Burgers circuits alone, as it states the part across gaps
    const tooltip=await readFile(new URL('../../csaransh2/src/ui/Tooltip.ts',import.meta.url),'utf8');
    assert.match(tooltip,/\(n\.traced_length \?\? 0\) >= 0\.5 \? this\.detailRow\('Of it by circuits alone'/);
    assert.match(tooltip,/\(n\.inferred_length \?\? 0\) >= 0\.5 \? this\.detailRow\('Of it across gaps'/);
});
