import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {createRequire} from 'node:module';
const require=createRequire(new URL('../../csaransh2/package.json',import.meta.url));
const ts=require('typescript');
const read=name=>readFile(new URL('../../csaransh2/src/'+name,import.meta.url),'utf8');
const js=ts.transpileModule(await read('utils/siaLine.ts'),{compilerOptions:{target:ts.ScriptTarget.ES2020,module:ts.ModuleKind.ESNext}}).outputText;
const S=await import('data:text/javascript;base64,'+Buffer.from(js).toString('base64'));

test('only SAVI dumbbell/crowdion line primitives are SIA lines; dislocation lines are not',()=>{
    for(const l of [{lineType:'main',lineSource:'triad'},{lineType:'main',lineSource:'vac_triad'},{lineType:'threshold',lineSource:'threshold'},{lineType:'free'},{lineType:'sub',lineSource:'triad'}])
        assert.equal(S.isSiaLine(l),true,JSON.stringify(l));
    for(const l of [{lineType:'free',lineSource:'hcp_partial'},{lineType:'main',lineSource:'dxa'},{lineType:'main',lineSource:'triad',comparisonMethod:'dxa'},{lineType:'loop',lineSource:'triad'}])
        assert.equal(S.isSiaLine(l),false,JSON.stringify(l));
});
test('a row saved out of order is ordered along its axis, and its length is its extent',()=>{
    const pts=[[0,0,0],[6,0,0],[2,0.05,0],[4,-0.05,0],[8,0,0]];
    const a=S.siaAxis(pts);
    assert.equal(a.collinear,true);
    const x=a.order.map(i=>pts[i][0]);
    assert.ok(x.every((v,i)=>i===0||v>x[i-1])||x.every((v,i)=>i===0||v<x[i-1]),String(x));
    assert.ok(Math.abs(a.span-8)<1e-2,String(a.span));
    assert.ok(Math.abs(S.siaLineLength(pts)-8)<1e-2);   // the saved-order path would be 6+4+2+4 = 16
});
test('a row across the periodic boundary is unwrapped for ordering only; no coordinate changes',()=>{
    const box=[100,100,100], pts=[[1,5,5],[99,5,5],[3,5,5],[97,5,5]], copy=JSON.parse(JSON.stringify(pts));
    const a=S.siaAxis(pts,box);
    assert.deepEqual(a.order.map(i=>pts[i][0]).join(),[97,99,1,3].join()===a.order.map(i=>pts[i][0]).join()?'97,99,1,3':'3,1,99,97');
    assert.ok(Math.abs(a.span-6)<1e-9);
    assert.ok(Math.abs(S.siaLineLength(pts,box)-6)<1e-9);
    assert.deepEqual(pts,copy);
});
test('a bent row is not straightened but is still ordered, never walked back and forth',()=>{
    const pts=[[0,0,0],[10,0,0],[5,3,0],[2.5,1.5,0],[7.5,1.5,0]];
    const a=S.siaAxis(pts);
    assert.equal(a.collinear,false);
    const t=a.order.map(i=>pts[i][0]);
    assert.ok(t.every((v,i)=>i===0||v>=t[i-1])||t.every((v,i)=>i===0||v<=t[i-1]),String(t));
    assert.ok(S.siaLineLength(pts)<12);   // saved order: 10 + 5.8 + 3.0 + 5 = 23.8
});
test('the renderer draws SIA lines straight and keeps the spline for dislocation lines; the tooltip uses the axis length',async()=>{
    const [renderer,tooltip]=await Promise.all(['renderers/LineRenderer.ts','ui/Tooltip.ts'].map(read));
    const sia=renderer.indexOf('if (isSiaLine(line)) {'), spline=renderer.indexOf("new THREE.CatmullRomCurve3(points, closed, 'catmullrom', 0.5)");
    assert.ok(sia>0&&spline>sia,'the SIA branch returns before the spline');
    assert.match(renderer,/const ordered = axis\.order\.map\(i => raw\[i\]\);/);
    assert.match(renderer,/axis\.collinear \? \[piece\[0\], piece\[piece\.length - 1\]\] : piece/);
    assert.match(renderer,/path\.add\(new THREE\.LineCurve3\(pts\[i - 1\], pts\[i\]\)\)/);
    assert.match(tooltip,/isSiaLine\(line\) \? siaLineLength\(line\.mainPoints, this\.boxSize\)/);
});
test('HCP partial tracks have their own switch, apart from the SIA defect lines',async()=>{
    const [renderer,controls,main]=await Promise.all(['renderers/LineRenderer.ts','ui/Controls.ts','main.ts'].map(read));
    assert.match(renderer,/mesh\.visible = line\.lineSource === 'hcp_partial'\s+\? orientVisible && Boolean\(visibility\.showPartialTracks\)/);
    assert.match(renderer,/line\.lineSource === 'hcp_full_basal'\s+\? visibility\.showLoops && orientVisible/);
    assert.match(renderer,/this\.lineGroup\.visible = visibility\.showLoops \|\| visibility\.showLines \|\| Boolean\(visibility\.showSaviLines\) \|\| Boolean\(visibility\.showPartialTracks\);/);
    assert.match(controls,/isHCP \? this\.createCheckbox\('show-partial-tracks', 'HCP partial tracks', true\)/);
    assert.match(controls,/'show-partial-tracks': 'showPartialTracks'/);
    assert.match(controls,/'show-partial-tracks': visibility\.showPartialTracks/);
    assert.match(main,/showPartialTracks: true,/);                       // single view: shown, as before
    assert.match(main,/this\.visibility\.showPartialTracks = false;/);   // comparison: off, as before
});
