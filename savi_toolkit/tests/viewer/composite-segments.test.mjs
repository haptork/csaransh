import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {createRequire} from 'node:module';
const require=createRequire(new URL('../../csaransh2/package.json',import.meta.url));
const ts=require('typescript');
const read=name=>readFile(new URL('../../csaransh2/src/'+name,import.meta.url),'utf8');
const js=ts.transpileModule(await read('types.ts'),{compilerOptions:{target:ts.ScriptTarget.ES2020,module:ts.ModuleKind.ESNext}}).outputText;
const T=await import('data:text/javascript;base64,'+Buffer.from(js).toString('base64'));
const python=await readFile(new URL('./studio_labels.py',import.meta.url),'utf8');
const seg=(cls,name=cls,length=10,robust=.5)=>({cls,name,length,closed:false,robust_class:robust,points:[[0,0,0],[1,0,0]]});
const half=(length=10,robust=.5)=>seg('half','1/6<20-23>-type, variants mixed',length,robust);

test('the viewer and the comparison statistics share one HCP family palette',()=>{
    const block=python.match(/HCP_FAMILY_COLOURS = \{([^}]*)\}/)[1];
    const py=Object.fromEntries([...block.matchAll(/'([^']+)':'(#[0-9a-f]{6})'/g)].map(m=>[m[1].replace('Unassigned Burgers family','Unassigned'),m[2]]));
    assert.deepEqual(py,T.HCP_FAMILY_COLOURS);
});
test('a saved Burgers type maps to the family the statistics use',()=>{
    const names=[...python.match(/def comparison_family[\s\S]*?\.get\(family, family\)/)[0].matchAll(/'([^']+)':'([^']+)'/g)];
    assert.ok(names.length>=7);
    for(const [,raw,family] of names) assert.equal(T.hcpBurgersFamily({burgersType:raw}),family);
    for(const raw of ['unclassified HCP vector','undetermined','Unknown','other']) assert.equal(T.hcpBurgersFamily({burgersType:raw}),'Unassigned');
    // the saved type wins over the display fields: a numeric c/2+p DXA segment exported with displayFamily unknown
    assert.equal(T.hcpBurgersFamily({burgersType:'1/6<20-23> (numeric c/2+p)',displayFamily:'unknown',displayOrientation:'unknown'}),'c/2+p');
});
test('a rim segment is named and coloured by its Burgers family',()=>{
    assert.equal(T.compositeSegmentFamily(half()),'c/2+p');
    assert.equal(T.compositeSegmentFamily(seg('half','Frank 1/6[20-23]')),'c/2+p');
    assert.equal(T.compositeSegmentFamily(seg('c+a','<c+a> 1/3<11-23>-type, variants mixed')),'c+a');
    assert.equal(T.compositeSegmentFamily(seg('unresolved')),'Unassigned');
    assert.equal(T.compositeSegmentColor(half()),T.HCP_FAMILY_COLOURS['c/2+p']);
    assert.equal(T.compositeSegmentColor(seg('unresolved')),T.HCP_FAMILY_COLOURS.Unassigned);
});
test('class stability uses the score for every class, unassigned included',()=>{
    assert.equal(T.isRobustSegment(half(10,.75)),true);
    assert.equal(T.isRobustSegment(half(10,.5)),false);
    assert.equal(T.isRobustSegment(seg('unresolved','unresolved',10,.875)),true);
    assert.equal(T.isRobustSegment({...seg('unresolved'),robust_class:null}),false);
});
test('counted records: contour once, composite as its segments, children never',()=>{
    const composite={burgersType:'||#',length:30,composite:{segments:[half(12),seg('unresolved','unresolved',18)]}};
    assert.deepEqual(T.hcpCountedRecords(composite),[{family:'c/2+p',length:12},{family:'Unassigned',length:18}]);
    assert.deepEqual(T.hcpCountedRecords({burgersType:'1/3<11-20>',length:40}),[{family:'a',length:40}]);
    assert.deepEqual(T.hcpCountedRecords({burgersType:'1/3<11-20>',length:40,isChild:true}),[]);
    // a parent composite without saved segments has no rim measurement: nothing is counted and it is flagged
    const bare={burgersType:'||#',length:50,composite:{segments:[]}};
    assert.deepEqual(T.hcpCountedRecords(bare),[]);
    assert.equal(T.hcpUnmeasuredComposite(bare),true);
    assert.equal(T.hcpUnmeasuredComposite({...bare,isChild:true}),false);
    assert.equal(T.hcpUnmeasuredComposite(composite),false);
    // the segment lengths add up to what is drawn and listed
    assert.equal(T.hcpCountedRecords(composite).reduce((n,r)=>n+r.length,0),30);
});
test('an archived envelope parent without a composite record is an unmeasured composite',()=>{
    // shape of H_ca_I 5.0 nm minfix_final (perfect-only pair 3): the parent has the marker and an id, no composite property
    const parent={burgersType:'||#',compositeId:'1:0',displayOrientation:'composite',length:143.66};
    const children=[100.64,74.99].map(length=>({burgersType:'1/3<11-20>',length,isChild:true,parentComposite:'1:0',childRole:'component geometry'}));
    assert.equal(T.isMixedComposite(parent),true);
    assert.equal(T.hcpUnmeasuredComposite(parent),true);
    assert.deepEqual(T.hcpCountedRecords(parent),[]);
    assert.equal(T.loopMorphology(parent),'||#');
    assert.deepEqual(children.flatMap(T.hcpCountedRecords),[]);
    assert.equal(children.some(T.hcpUnmeasuredComposite),false);
    // an ordinary contour is unaffected
    assert.equal(T.isMixedComposite({burgersType:'1/3<11-23>',length:160}),false);
});
test('composites are drawn as family-coloured segments by default, with no extra colouring mode',async()=>{
    const [renderer,controls,legend,stats,tooltip,lines]=await Promise.all(['renderers/LoopRenderer.ts','ui/Controls.ts','utils/sceneLegend.ts','ui/Stats.ts','ui/Tooltip.ts','renderers/LineRenderer.ts'].map(read));
    assert.match(renderer,/const detailed = !disordered && Boolean\(segments\?\.some\(s => s\.points\?\.length >= 2\)\)/);
    assert.match(renderer,/this\.ghostOutline = detailed/);
    // the outline is a hollow neutral shell and the segments are opaque, so the family hue is not tinted
    assert.match(renderer,/outlineShellMaterial\(\): THREE\.MeshBasicMaterial[\s\S]{0,160}color: 0x8a8f98, transparent: true, opacity: 0\.1, depthWrite: false, side: THREE\.BackSide/);
    assert.match(renderer,/const material = new THREE\.MeshPhongMaterial\(\{ color \}\);/);
    assert.doesNotMatch(renderer,/dashPieces|COMPOSITE_CLASS_COLORS/);
    assert.doesNotMatch(controls,/data-value="segments"/);
    assert.match(lines,/HCP_FAMILY_COLOURS\[hcpBurgersFamily\(line\)\]/);
    assert.match(legend,/Composite outline · not counted/);
    assert.match(legend,/Child contours · not counted/);
    assert.match(stats,/SAVI by Burgers family/);
    assert.match(stats,/DXA by Burgers family/);
    assert.match(stats,/countedLoops\.flatMap\(hcpCountedRecords\)/);
    assert.match(tooltip,/\$\{division \? 'division' : 'rim segment'\} \$\{same\.indexOf\(seg\) \+ 1\} of \$\{same\.length\}/);
    assert.match(tooltip,/Class stability/);
    // no measurement is said in the footer, the legend and the tooltip, and the frame total is then partial
    assert.match(stats,/countedLoops\.filter\(hcpUnmeasuredComposite\)/);
    assert.match(stats,/frame total unavailable/);
    assert.match(legend,/add\(NO_RIM_MEASUREMENT, 'composite outline · not counted'/);
    assert.match(tooltip,/hcpUnmeasuredComposite\(loop\) \? this\.detailRow\('Statistics'/);
    // a DXA comparison segment shows its family once: no repeated length, type or orientation-only description
    assert.match(tooltip,/line\.displayDescription && !hcpFamily/);
});
test('a comparison view can show SAVI defect lines without adding them to the frame statistics',async()=>{
    const [main,lines,controls]=await Promise.all(['main.ts','renderers/LineRenderer.ts','ui/Controls.ts'].map(read));
    assert.match(main,/this\.cascadeData\.saviPrimitives \?\? \[\]\)\.filter\(line => line\.lineSource !== 'dxa'/);
    assert.match(main,/render\(\[\.\.\.this\.cascadeData\.lines, \.\.\.saviLines\]/);
    assert.doesNotMatch(main,/cascadeData\.lines\s*=\s*\[\.\.\./);
    assert.match(lines,/line\.comparisonPrimitive\s*\? orientVisible && Boolean\(visibility\.showSaviLines\)/);
    assert.match(controls,/createCheckbox\('show-savi-lines', 'SAVI defect lines', false\)/);
    // hidden outside a comparison by display, because .checkbox-item sets display itself
    assert.match(controls,/saviLines\.style\.display = active \? '' : 'none'/);
    assert.match(controls,/this\.comparison \? '' : ' style="display:none"'/);
});

test('a fitted direction boundary is an annotation: two drawn tiers, never counted',()=>{
    const record=(verdict,points=[[0,0,0],[30,0,0]])=>({verdict,points,length:30,r2:.3,p:.0025});
    const composite=boundary=>({burgersType:'||#',length:30,composite:{segments:[half(12),seg('unresolved','unresolved',18)],directionBoundary:boundary}});
    assert.equal(T.directionBoundaryTier(composite(record('boundary'))),'boundary');
    assert.equal(T.directionBoundaryTier(composite(record('direction change, not localized'))),'unconstrained');
    assert.equal(T.directionBoundaryTier(composite(record('no boundary'))),null);
    assert.equal(T.directionBoundaryTier(composite({verdict:'not applicable'})),null);
    assert.equal(T.directionBoundaryTier(composite(undefined)),null);
    assert.equal(T.directionBoundaryTier({...composite(record('boundary')),isChild:true}),null);
    // the counted records and their total are the same with and without the annotation
    assert.deepEqual(T.hcpCountedRecords(composite(record('boundary'))),T.hcpCountedRecords(composite(undefined)));
    assert.equal(T.hcpCountedRecords(composite(record('boundary'))).reduce((n,r)=>n+r.length,0),30);
});
test('the direction boundary is drawn translucent and neutral, with its own legend entry and tooltip',async()=>{
    const [renderer,legend,tooltip,main,stats]=await Promise.all(['renderers/LoopRenderer.ts','utils/sceneLegend.ts','ui/Tooltip.ts','main.ts','ui/Stats.ts'].map(read));
    assert.match(renderer,/this\.renderDirectionBoundary\(loop\);/);
    assert.match(renderer,/const opacity = step \? 0\.25 : firm \? 0\.60 : 0\.35;/);
    assert.match(renderer,/new THREE\.MeshBasicMaterial\(\{ color: 0x8a8f98, transparent: true, opacity, depthWrite: false \}\)/);
    assert.match(renderer,/mesh\.userData = \{ loopData: loop, type: 'loop', directionBoundary: record \}/);
    assert.match(legend,/add\('Annotation · not counted', directionBoundaryLabel\(/);
    assert.match(main,/hoveredDirectionBoundary: object\.userData\.directionBoundary/);
    assert.match(tooltip,/if \(loop\.hoveredDirectionBoundary\) return this\.formatDirectionBoundary\(/);
    assert.match(tooltip,/'Burgers vector', 'None measured on this line'/);
    assert.match(tooltip,/not located junctions/);
    assert.doesNotMatch(stats,/directionBoundary/);
});

test('a boundary step is drawn only on a supported boundary with a typed step and a supported run',()=>{
    const step=(family='a',supported={points:[[0,0,0],[19.5,0,0]],length:19.5,length_68:[16,20],end_spread68:[.5,2]})=>({family,name:'1/3<11-20>',vector:[1.618,-2.803,0],azimuth_deg:120,
        sides:[{half:'<20-23>_6',share:.44,stability:.977},{half:'<20-23>_2',share:.45,stability:.93}],supported});
    const record=(verdict,st)=>({verdict,points:[[-8,0,0],[28,0,0]],length:36.5,step:st});
    const composite=(boundary,extra={})=>({burgersType:'||#',length:30,composite:{segments:[half(12),seg('unresolved','unresolved',18)],directionBoundary:boundary,...extra}});
    assert.equal(T.boundaryStep(composite(record('boundary',step()))).family,'a');
    assert.equal(T.boundaryStep(composite(record('direction change, not localized',step()))),null);
    assert.equal(T.boundaryStep(composite(record('boundary',step(null)))),null);
    assert.equal(T.boundaryStep(composite(record('boundary',step('a',null)))),null);
    assert.equal(T.boundaryStep(composite(record('boundary',{family:null,reason:'a side reading does not survive resampling'}))),null);
    assert.equal(T.boundaryStep({...composite(record('boundary',step())),isChild:true}),null);
    assert.equal(T.halfStepLabel('<20-23>_2'),'c/2+p at 90°');
    assert.equal(T.halfStepLabel('<20-23>_6'),'c/2+p at 330°');
    // contact pieces: evidence only; none on a child or a disordered outline
    const pieces=[{family:'a',halves:['<20-23>_6','<20-23>_2'],length:11.7,points:[[0,0,0],[11,0,0]]},{family:'p',halves:['<20-23>_5','<20-23>_6'],length:10.6,points:[[0,-5,0],[10,-8,0]]},
        {family:'none',halves:['<20-23>_1','<20-23>_4'],length:5,points:[[0,0,0],[5,0,0]]},{family:'p',halves:['<20-23>_1','<20-23>_2'],length:0,points:[[0,0,0]]}];
    const withPieces=composite(record('boundary',step()),{halfStepInterfaces:pieces});
    assert.deepEqual(T.halfStepInterfaces(withPieces).map(q=>q.family),['a','p']);
    assert.deepEqual(T.halfStepInterfaces({...withPieces,isChild:true}),[]);
    assert.deepEqual(T.halfStepInterfaces({...withPieces,collective:{verdict:'not collective'}}),[]);
    // never counted: the counted records and their total are unchanged
    assert.deepEqual(T.hcpCountedRecords(withPieces),T.hcpCountedRecords(composite(undefined)));
    assert.equal(T.hcpCountedRecords(withPieces).reduce((n,r)=>n+r.length,0),30);
});
test('the supported step is drawn in front in its family colour; contacts are an evidence layer off by default',async()=>{
    const [renderer,legend,tooltip,main,stats,controls]=await Promise.all(['renderers/LoopRenderer.ts','utils/sceneLegend.ts','ui/Tooltip.ts','main.ts','ui/Stats.ts','ui/Controls.ts'].map(read));
    assert.match(renderer,/if \(!disordered\) this\.renderHalfStepInterfaces\(loop\);/);
    assert.match(renderer,/new THREE\.MeshPhongMaterial\(\{ color: new THREE\.Color\(HCP_FAMILY_COLOURS\[step\.family!\]/);
    assert.match(renderer,/typed\.userData = \{ loopData: loop, type: 'loop', directionBoundary: record, boundaryStep: step \}/);
    assert.match(renderer,/mesh\.userData = \{ loopData: loop, type: 'loop', halfStepInterface: piece \}/);
    assert.match(renderer,/const evidenceVisible = !mesh\.userData\.halfStepInterface \|\| Boolean\(this\.currentVisibility\.showContactEvidence\);/);
    assert.match(controls,/'show-contact-evidence': 'showContactEvidence'/);
    assert.match(controls,/isHCP \? this\.createCheckbox\('show-contact-evidence', 'Half-step contacts · evidence', false\)/);
    assert.match(main,/hoveredBoundaryStep: object\.userData\.boundaryStep, hoveredHalfStepInterface: object\.userData\.halfStepInterface/);
    assert.match(legend,/' step · supported part of the fitted boundary'/);
    assert.match(legend,/add\('Evidence · not counted', 'half-step contact · '/);
    assert.match(tooltip,/a step inferred from two readings, not a circuit/);
    assert.match(tooltip,/the extent of the evidence, not located junctions/);
    assert.match(tooltip,/ends are the extent of the contacts, not located junctions/);
    assert.doesNotMatch(stats,/boundaryStep|halfStepInterface|halfStepInterfaces/);
});

test('a contour without collective displacement is a disordered cluster: outlined, never counted',async()=>{
    const composite={burgersType:'||#',length:68.3,composite:{segments:[half(30),seg('unresolved','unresolved',38.3)]}};
    const disordered={...composite,collective:{verdict:'not collective',lines:62,share:0,min_share:.3}};
    assert.equal(T.hcpNotCollective(disordered),true);
    assert.equal(T.hcpNotCollective({...composite,collective:{verdict:'collective',lines:160,share:.6}}),false);
    assert.equal(T.hcpNotCollective({...composite,collective:{verdict:'not judged',lines:11}}),false);
    assert.equal(T.hcpNotCollective(composite),false);                       // older exports carry no record
    assert.equal(T.hcpNotCollective({...disordered,isChild:true}),false);
    assert.deepEqual(T.hcpCountedRecords(disordered),[]);
    assert.equal(T.hcpUnmeasuredComposite({...disordered,composite:{segments:[]}}),false);   // a decided non-loop, not a missing measurement
    assert.deepEqual(T.hcpCountedRecords({burgersType:'1/3<11-20>',length:40,collective:{verdict:'not collective'}}),[]);
    const [renderer,legend,stats,tooltip]=await Promise.all(['renderers/LoopRenderer.ts','utils/sceneLegend.ts','ui/Stats.ts','ui/Tooltip.ts'].map(read));
    assert.match(renderer,/const detailed = !disordered && Boolean\(segments/);
    assert.match(renderer,/if \(!disordered\) this\.renderDirectionBoundary\(loop\)/);
    assert.match(renderer,/disorderedOutlineMaterial\(\): THREE\.MeshBasicMaterial[\s\S]{0,120}color: 0x8a8f98, transparent: true, opacity: 0\.4, depthWrite: false/);
    assert.match(legend,/add\(NOT_COLLECTIVE \+ ' · not counted', 'disordered cluster outline'/);
    assert.match(stats,/countedLoops = drawnLoops\.filter\(loop => !hcpUncounted\(loop\)\)/);   // named apart with the other outlines that count no line
    assert.match(tooltip,/NOT_COLLECTIVE\}: not counted as a loop/);
});
test('a division of a half-step domain composite is named a division in the tooltip, not a rim segment',async()=>{
    const [tooltip,types]=await Promise.all(['ui/Tooltip.ts','types.ts'].map(read));
    assert.match(types,/role\?: string;/);
    assert.match(types,/extended\?: boolean;/);
    assert.match(types,/carried\?: boolean;/);
    // the title counts within the hovered segment's role
    assert.match(tooltip,/division \? 'division' : 'rim segment'/);
    assert.match(tooltip,/filter\(s => \(s\.role === 'division'\) === division\)/);
    // a division's length is not given as a share of the rim; pieces through unread area say so
    assert.match(tooltip,/seg\.role === 'division'\s*\?\s*`\$\{seg\.length\.toFixed\(2\)\} Å \(a division between two half-step domains/);
    assert.match(tooltip,/if \(seg\.carried\)[\s\S]*else if \(seg\.extended\)/);
    assert.match(tooltip,/divided \? 'Rim and divisions by family' : 'Rim by family'/);
});

test('only measured rim edges can replace their own context outline', () => {
    const p = [0,0,0], q = [4,0,0], r = [2,2,0];
    const loop = {points:[p,q,r,p],composite:{segments:[{points:[q,p]}, {points:[p,r,q]}]}};
    assert.equal(T.rimCoversOutline(loop),true);
    loop.composite.segments[1].role='division';
    assert.equal(T.rimCoversOutline(loop),false);
    loop.composite.segments[1]={points:[p,[2,2,.01],q]};
    assert.equal(T.rimCoversOutline(loop),false);
});
