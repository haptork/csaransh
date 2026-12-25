import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
const require = createRequire(new URL('../../csaransh2/package.json', import.meta.url));
const ts = require('typescript'), THREE = require('three');
const moduleUrl = source => 'data:text/javascript;base64,' + Buffer.from(ts.transpileModule(source, { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ESNext } }).outputText).toString('base64');
const read = path => readFile(new URL('../../csaransh2/src/' + path, import.meta.url), 'utf8');
const colormaps = moduleUrl(await read('utils/colormaps.ts'));
const { figureLayout, figureSvg } = await import(moduleUrl((await read('utils/figure.ts')).replace("'./colormaps'", JSON.stringify(colormaps))));
const typeUrl = moduleUrl(await read('types.ts'));
const { sceneLegends } = await import(moduleUrl((await read('utils/sceneLegend.ts')).replace("'../types'", JSON.stringify(typeUrl))));
const entry = (label, color = '#228844') => ({ id: 1, label, color, hidden: false, count: 1 });
const model = { key: 'sia', title: 'SIAs · orientation', kind: 'categorical', entries: [entry('<111>'), { ...entry('hidden'), hidden: true }] };

test('figures reserve space for their key and preserve exact output size and print text', () => {
    const right = figureLayout(2008, 1600, [model], 'right', 600 * 8 / 72);
    assert.equal(right.width, 2008); assert.equal(right.height, 1600);
    assert.ok(right.sceneWidth < right.blocks[0].x); assert.equal(right.sceneHeight, 1600);
    assert.equal(right.font, 600 * 8 / 72);
    const crowded = ['SIAs', 'Loops'].map(title => ({ ...model, title, entries: Array.from({ length: 10 }, (_, i) => entry('Cluster ' + i)) }));
    const auto = figureLayout(2008, 2008, crowded, 'auto', 600 * 8 / 72);
    assert.ok(auto.sceneHeight < auto.height);
    const physical = figureSvg('data:image/png;base64,eA==', right, { background: '#fff', scale: null, scaleBar: false, overlay: false, dpi: 600 });
    assert.match(physical, /width="85\.0053[^"]*mm"/);
    const below = figureLayout(2008, 1600, [model, { ...model, title: 'Lines' }], 'bottom', 600 * 8 / 72);
    assert.equal(below.sceneWidth, 2008); assert.ok(below.blocks.every(b => b.y >= below.sceneHeight));
    assert.ok(below.blocks.every(b => b.y + b.height <= below.height + 1));
    const svg = figureSvg('data:image/png;base64,eA==', right, { background: '#111111', scale: .1, scaleBar: true, overlay: false });
    assert.match(svg, /&lt;111&gt;/); assert.doesNotMatch(svg, />hidden</);
    assert.match(svg, /fill="#f5f7fa"/); assert.match(svg, /Å|nm/);
    assert.equal((svg.match(/<image /g) || []).length, 1);
    const clear = figureSvg('data:image/png;base64,eA==', right, { background: 'transparent', scale: null, scaleBar: false, overlay: false });
    assert.doesNotMatch(clear, /width="100%"/); assert.match(clear, /fill="#182230"/);
});

test('oversized keys report a layout problem instead of clipping labels', () => {
    assert.throws(() => figureLayout(1000, 300, [{ ...model, entries: Array.from({ length: 40 }, (_, i) => entry('Cluster ' + i)) }], 'right', 30), /legend needs more room/);
});

test('scalar exports use the same map, numerical range, and units as the live legend', () => {
    const scalar = { key: 'energy', title: 'Potential energy', kind: 'scalar', entries: [], scalar: { min: -5.25, max: -2.4, colormap: 'magma', unit: 'eV' } };
    const svg = figureSvg('data:image/png;base64,eA==', figureLayout(1800, 1200, [scalar], 'right', 30), { background: '#ffffff', scale: null, scaleBar: false, overlay: false });
    for (const text of ['#000004', '-5.25', '-2.4', 'eV']) assert.ok(svg.includes(text));
});

test('visible scene key follows rendered orientation, type, cluster, and loop colour modes', () => {
    const scene = new THREE.Scene(), group = new THREE.Group(); scene.add(group);
    const mesh = new THREE.InstancedMesh(new THREE.SphereGeometry(), new THREE.MeshBasicMaterial(), 1);
    mesh.setColorAt(0, new THREE.Color('#28a745'));
    mesh.userData = { defects: [{ type: 'sia', displayOrientation: '111', atomTypeName: 'W', clusterId: 7 }] }; group.add(mesh);
    const line = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial({ color: '#c94c4c' }));
    line.userData.lineData = { displayOrientation: '110' }; scene.add(line);
    let key = sceneLegends(scene, 'orientation', 'orientation', {});
    assert.equal(key[0].title, 'SIAs · orientation'); assert.equal(key[0].entries[0].label, '111'); assert.equal(key[0].entries[0].color, '#28a745');
    assert.equal(key[1].entries[0].symbol, 'line');
    assert.equal(sceneLegends(scene, 'type', 'orientation', {})[0].entries[0].label, 'W');
    assert.equal(sceneLegends(scene, 'cluster', 'orientation', {})[0].entries[0].label, 'Cluster 7');
    group.visible = false; assert.equal(sceneLegends(scene, 'orientation', 'orientation', {}).length, 1);
    line.visible = false;
    const loop = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial({ vertexColors: true })); loop.userData.loopData = {}; scene.add(loop);
    key = sceneLegends(scene, 'orientation', 'character', { edge: '#28a745', mixed: '#007bff', screw: '#dc3545' });
    assert.equal(key[0].title, 'Loops · character'); assert.deepEqual(key[0].entries.map(e => e.label), ['Edge', 'Mixed', 'Screw']);
});

const threeUrl = new URL('../../csaransh2/node_modules/three/build/three.module.js', import.meta.url).href;
const E = await import(threeUrl);
const { figureCamera } = await import(moduleUrl((await read('utils/figureCamera.ts')).replace("'three'", JSON.stringify(threeUrl))));
test('figure framing keeps every visible bound inside the image and leaves the live camera untouched', () => {
    const bounds = new E.Box3(new E.Vector3(-3,-8,-4), new E.Vector3(9,3,5));
    for (const source of [new E.PerspectiveCamera(50, 1.5, .1, 1000), new E.OrthographicCamera(-30,30,20,-20,.1,1000)]) {
        source.position.set(45,33,80); source.lookAt(3,-2,0); source.zoom=1.4;source.updateProjectionMatrix();source.updateMatrixWorld(true);
        const before=JSON.stringify(source.toJSON());
        for (const aspect of [.6,2]) {
            const camera=figureCamera(source,aspect,bounds);
            for (const x of [bounds.min.x,bounds.max.x]) for (const y of [bounds.min.y,bounds.max.y]) for (const z of [bounds.min.z,bounds.max.z]) {
                const p=new E.Vector3(x,y,z).project(camera);assert.ok(Math.abs(p.x)<1 && Math.abs(p.y)<1 && Math.abs(p.z)<1);
            }
        }
        assert.equal(JSON.stringify(source.toJSON()),before);
    }
});

const { AtomRenderer }=await import(moduleUrl((await read('renderers/AtomRenderer.ts')).replace("'three'",JSON.stringify(threeUrl)).replace("'../types'",JSON.stringify(typeUrl)).replace("'../utils/colormaps'",JSON.stringify(colormaps))));
test('boundary atoms get a numerical clipping margin without moving coordinates or shared planes', () => {
    const old=globalThis.document;
    globalThis.document={createElement:()=>({width:64,height:64,getContext:()=>({beginPath(){},arc(){},fill(){}})})};
    try {
        const scene=new E.Scene(),renderer=new AtomRenderer(scene);
        const planes=[new E.Plane(new E.Vector3(1,0,0),0),new E.Plane(new E.Vector3(-1,0,0),100)];
        renderer.setClippingPlanes(planes);
        renderer.render({positions:[[0,0,0],[100,0,0]],types:['W','W']});
        const points=scene.getObjectByName('latticeAtoms');
        assert.deepEqual([...points.geometry.getAttribute('position').array],[0,0,0,100,0,0]);
        assert.equal(planes[0].constant,0);assert.equal(planes[1].constant,100);
        assert.ok(points.material.clippingPlanes[0].constant>1e-5);
        assert.ok(points.material.clippingPlanes[0].constant<.001);
        planes[0].constant=-50;renderer.setClippingPlanes(planes);
        assert.ok(points.material.clippingPlanes[0].distanceToPoint(new E.Vector3(50,0,0))>0);
        assert.ok(points.material.clippingPlanes[0].distanceToPoint(new E.Vector3(49,0,0))<0);
        renderer.clear();
    } finally {globalThis.document=old;}
});

test('the established RGB orientation palette is preserved', async () => {
    const {DEFAULT_COLORS}=await import(typeUrl);
    assert.deepEqual(Object.fromEntries(['110','111','100'].map(k=>[k,DEFAULT_COLORS.cubicOrientations[k]])),{'110':'#c94c4c','111':'#28a745','100':'#007bff'});
});

test('composite rim and child symbols match the scene in figure export', () => {
    const scene = new THREE.Scene();
    const add = (userData, color) => {
        const mesh = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial({color}));
        mesh.userData = userData;
        scene.add(mesh);
    };
    // rim segments: family colour, full line when the class is stable (any class), thin when it is not
    add({ loopData: {}, compositeSegment: { cls: 'half', name: '1/6<20-23>-type, variants mixed', robust_class: .8 } }, '#a66c34');
    add({ loopData: {}, compositeSegment: { cls: 'unresolved', robust_class: .8 } }, '#817062');
    add({ loopData: {}, compositeSegment: { cls: 'unresolved', robust_class: .4 } }, '#817062');
    add({ loopData: { isChild: true, burgersType: '1/3<11-20>', displayFamily: '<a>' } }, '#6e62a8');
    // dashes are reserved for DXA in a comparison
    add({ lineData: { lineSource: 'dxa', comparisonMethod: 'dxa', burgersType: '1/6<20-23> (numeric c/2+p)' } }, '#bb905f');
    const key = sceneLegends(scene, 'orientation', 'orientation', {}, 'hcp');
    assert.deepEqual(key.map(section => section.entries.map(item => item.symbol)), [['line', 'line', 'thin'], ['thin'], ['dashed']]);
    assert.deepEqual(key.map(section => section.entries.map(item => item.label)), [['c/2+p', 'Unassigned', 'Unassigned · class not stable'], ['a'], ['c/2+p']]);
    const figure = figureLayout(1800, 1200, key, 'right', 30);
    const svg = figureSvg('data:image/png;base64,eA==', figure, { background: '#fff', scale: null, scaleBar: false });
    assert.match(svg, /stroke-dasharray=/);
    assert.match(svg, /stroke-opacity="\.55"/);
});

test('a composite rim crossing a periodic boundary draws both runs without a box-spanning tube', async () => {
    const source = (await read('renderers/LoopRenderer.ts')).replace("'three'", JSON.stringify(threeUrl)).replaceAll("'../types'", JSON.stringify(typeUrl)).replace("'../utils/fccFamilySelection'", JSON.stringify(moduleUrl(await read('utils/fccFamilySelection.ts'))));
    const { LoopRenderer } = await import(moduleUrl(source));
    const scene = new E.Scene();
    const renderer = new LoopRenderer(scene);
    const points = [[18, 3, 3], [19.5, 3, 3], [0.5, 3, 3], [2, 3, 3]];
    const segment = { cls: 'half', robust_class: .9, points };
    renderer.render([{ points: [], compositeId: '1:0', composite: { segments: [segment] } }], 'hcp', [20, 20, 20]);
    const bounds = [];
    scene.traverse(object => {
        if (!object.userData.compositeSegment) return;
        object.geometry.computeBoundingBox();
        const box = object.geometry.boundingBox;
        assert.ok(box.max.x - box.min.x < 4);
        bounds.push(box);
    });
    assert.equal(bounds.length, 2);
    assert.deepEqual(segment.points, [[18, 3, 3], [19.5, 3, 3], [0.5, 3, 3], [2, 3, 3]]);
});

test('FCC contours retain family and host multiplicity without inferring connectivity', async () => {
    const { contourHosts, fccBurgersLabel, loopFinding } = await import(typeUrl);
    const loops = Array.from({ length: 10 }, (_, i) => ({ loopIndex: i, clusterId: '1' }));
    const clusters = loops.map((_, i) => ({ id: String(i + 1) }));
    const shared = contourHosts({ loops, clusters });
    assert.deepEqual([...shared.counts], [['1', 10]]);
    assert.equal(contourHosts({ loops: loops.map((l, i) => ({ ...l, clusterId: clusters[i].id })), clusters }).counts.size, 10);
    const withRims = contourHosts({ loops: [...loops, { clusterId: '1', isChild: true }, { clusterId: 'shockley' }], clusters });
    assert.equal(withRims.counts.get('1'), 10);
    assert.equal(withRims.unassigned, 1);
    assert.equal(fccBurgersLabel('1/6<221>'), 'Other 1/6⟨221⟩');
    assert.equal(loopFinding(loops, shared), 'SAVI traced 10 loops in the same defect cluster');
    const separate = loops.map((l, i) => ({ ...l, clusterId: clusters[i].id }));
    assert.equal(loopFinding(separate, contourHosts({ loops: separate, clusters })), 'SAVI traced 10 loops across 10 defect clusters');
    const rims = ['fault_patch', 'fault_patch_inner'].map(lineSource => ({ lineSource }));
    assert.equal(loopFinding(rims, contourHosts({ loops: rims, clusters: [] })), 'SAVI traced 2 loops (one outer, one inner)');
    const scene = new THREE.Scene();
    const mesh = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial({color: '#28a745'}));
    mesh.userData.loopData = { burgersType: '1/3<111>' };
    scene.add(mesh);
    assert.equal(sceneLegends(scene, 'orientation', 'orientation', {}, 'fcc')[0].entries[0].label, 'Frank 1/3⟨111⟩');
});


test('strict FCC viewer selection hides Frank contours and preserves saved geometry', async () => {
    const source = (await read('renderers/LoopRenderer.ts')).replace("'three'", JSON.stringify(threeUrl)).replaceAll("'../types'", JSON.stringify(typeUrl)).replace("'../utils/fccFamilySelection'", JSON.stringify(moduleUrl(await read('utils/fccFamilySelection.ts'))));
    const { LoopRenderer } = await import(moduleUrl(source));
    const scene = new E.Scene(), renderer = new LoopRenderer(scene);
    const loops = ['1/2<110>','1/3<111>'].map(burgersType=>({points:[[2,2,2],[5,2,2],[3,5,2]],burgersType,componentSize:10,maxDiameter:5}));
    const saved = JSON.stringify(loops);
    renderer.render(loops,'fcc',[20,20,20]);
    renderer.setVisibility({showLoops:true,orientationFilters:{},fccPerfectOnly:true});
    const visible=[];scene.traverseVisible(o=>{if(o.userData.loopData)visible.push(o.userData.loopData.burgersType)});
    assert.deepEqual(visible,['1/2<110>']);
    assert.equal(JSON.stringify(loops),saved);
    renderer.setVisibility({showLoops:true,orientationFilters:{},fccPerfectOnly:false});
    const restored=[];scene.traverseVisible(o=>{if(o.userData.loopData)restored.push(o.userData.loopData.burgersType)});
    assert.equal(restored.length,2);
});

test('FCC family selector belongs to the refreshed Display controls only', async () => {
    const source=(await read('ui/Controls.ts')).replace("import './styles.css';",'').replaceAll("'../types'",JSON.stringify(typeUrl));
    const {ControlsPanel}=await import(moduleUrl(source));
    const model={currentStructure:'fcc',createCheckbox:ControlsPanel.prototype.createCheckbox,createColorCheckbox:ControlsPanel.prototype.createColorCheckbox};
    assert.match(ControlsPanel.prototype.renderDisplayContent.call(model),/id="fcc-perfect-only"/);
    model.currentStructure='bcc';
    assert.doesNotMatch(ControlsPanel.prototype.renderDisplayContent.call(model),/id="fcc-perfect-only"/);
});
