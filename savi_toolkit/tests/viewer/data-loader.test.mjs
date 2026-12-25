import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
const require = createRequire(new URL('../../csaransh2/package.json', import.meta.url));
const ts = require('typescript');
const source = await readFile(new URL('../../csaransh2/src/utils/DataLoader.ts', import.meta.url), 'utf8');
const js = ts.transpileModule(source, { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ESNext } }).outputText;
const { loadCascadeData } = await import('data:text/javascript;base64,' + Buffer.from(js).toString('base64'));
const originalFetch = globalThis.fetch;

test('cmp viz metadata and the earlier paired-export overlay keep exact geometry and method identity', async () => {
    const raw={structure:'bcc',boxSize:[10,10,10],defects:[],
        comparison:{name:'Earlier cmp viz',sourceFrame:292,loops:'SAVI',lines:'DXA'},
        loops:[{points:[[1,2,3],[4,5,6]],length:8}],
        lines:[{lineSource:'dxa',closed:false,mainPoints:[[2,3,4],[5,6,7]]}]};
    globalThis.fetch=async()=>new Response(JSON.stringify(raw));
    try {
        const frame=await loadCascadeData('/cmp.json');
        assert.equal(frame.comparison.sourceIndex,292);
        assert.equal(frame.comparison.saviContours,1);
        assert.equal(frame.comparison.dxaSegments,1);
        assert.equal(frame.lines[0].comparisonMethod,'dxa');
        assert.deepEqual(frame.lines[0].mainPoints,raw.lines[0].mainPoints);
        assert.deepEqual(frame.loops[0].points,raw.loops[0].points);
    } finally {globalThis.fetch=originalFetch;}
});

test('loading a served frame keeps lattice atoms, cell geometry, and source metadata', async () => {
    const raw = {
        structure: 'bcc', boxSize: [10,10,10], boxOrigin: [-1,-1,-1],
        cellCorners: [[-1,-1,-1],[9,-1,-1]], defects: [],
        xyzFile: 'tungsten.dump', atomTypeMap: {1:'W'},
        latticeAtoms: { positions: [[1,2,3]], types: ['W'], properties: { ptm: [3] } }
    };
    globalThis.fetch = async () => new Response(JSON.stringify(raw), { headers: {'Content-Type':'application/json'} });
    try {
        const frame = await loadCascadeData('/assets/frame.json');
        assert.deepEqual(frame.latticeAtoms, raw.latticeAtoms);
        assert.deepEqual(frame.boxOrigin, raw.boxOrigin);
        assert.deepEqual(frame.cellCorners, raw.cellCorners);
        assert.deepEqual(frame.atomTypeMap, raw.atomTypeMap);
        assert.equal(frame.xyzFile, raw.xyzFile);
    } finally { globalThis.fetch = originalFetch; }
});

test('existing defect-only frames and lazy manifests remain loadable', async () => {
    globalThis.fetch = async () => new Response(JSON.stringify({structure:'bcc',boxSize:[10,10,10],defects:[]}));
    try {
        const frame = await loadCascadeData('/old.json');
        assert.deepEqual(frame.lines, []);
        assert.equal(frame.latticeAtoms, undefined);
        const manifest = { isManifest:true, basePath:'./', items:[{fileName:'first.json',index:0}] };
        globalThis.fetch = async () => new Response(JSON.stringify(manifest));
        assert.deepEqual(await loadCascadeData('/manifest.json'), manifest);
    } finally { globalThis.fetch = originalFetch; }
});

test('analysis metadata written by Studio survives loading: property info, frame index, summaries', async () => {
    const raw = {
        structure: 'bcc', boxSize: [10, 10, 10], defects: [], frameIndex: 7, timestep: 7000, analyses: { csp: { mean: .1, min: 0, max: 4 } },
        latticeAtoms: { positions: [[1, 2, 3]], types: ['W'], properties: { csp: [.5] }, propertyInfo: { csp: { label: 'Centrosymmetry', kind: 'scalar', unit: 'Å²' } } }
    };
    globalThis.fetch = async () => new Response(JSON.stringify(raw), { headers: { 'Content-Type': 'application/json' } });
    try {
        const frame = await loadCascadeData('/assets/frame.json');
        assert.equal(frame.frameIndex, 7); assert.equal(frame.timestep, 7000);
        assert.deepEqual(frame.analyses, raw.analyses);
        assert.deepEqual(frame.latticeAtoms.propertyInfo, raw.latticeAtoms.propertyInfo);
    } finally { globalThis.fetch = originalFetch; }
});

test('signed HCP spans keep their coordinates and associations without duplicating exported lines', async () => {
    const branch = {
        line_id: 0, closed: false, points: [[1, 2, 3], [4, 5, 6]],
        burgers_type: 'c/2', burgers_vector: [0, 0, -2.5838],
        parent: { cluster: '1', loop_index: 0, contour_distance_A: 4.529 },
        rim_completion: [{ points: [[2, 0, 0], [3, 0, 0]], sign: null }],
    };
    const unsigned = { ...branch, line_id: 1, burgers_vector: null };
    const raw = {
        structure: 'hcp', boxSize: [10, 10, 10], defects: [],
        benchmark: { case: 'T68' },
        hcpPartialAnalysis: { branches: [branch, unsigned] },
    };
    globalThis.fetch = async () => new Response(JSON.stringify(raw));
    try {
        const fallback = await loadCascadeData('/old-hcp.json');
        assert.deepEqual(fallback.benchmark, raw.benchmark);
        assert.equal(fallback.lines.length, 1);
        assert.deepEqual(fallback.lines[0].mainPoints, branch.points);
        assert.deepEqual(fallback.lines[0].burgersVector, branch.burgers_vector);
        assert.deepEqual(fallback.lines[0].partialBranch.parent, branch.parent);
        raw.lines = [{ lineType: 'free', lineSource: 'hcp_partial', partialId: 0, mainPoints: branch.points }];
        const exported = await loadCascadeData('/new-hcp.json');
        assert.equal(exported.lines.length, 1);
        assert.deepEqual(exported.lines[0].partialBranch, branch);
        assert.equal(exported.loops.length, 0);
    } finally { globalThis.fetch = originalFetch; }
});

test('FCC comparison retains the saved sites and distinguishes DXA Burgers families with unknown orientation', async () => {
    const frame = {structure:'fcc', boxSize:[10,10,10], defects:[], comparison:{version:1},
        rimJunctions:[{line:3,state:'inferred',burgers_a6:[1,-1,0]}],
        fccClosure:{record:{3:{reading:'matches',usable_circuits:3}}},
        lines:[{lineSource:'dxa',burgersType:'1/6<110>',displayOrientation:'unknown',mainPoints:[]}]};
    globalThis.fetch = async () => new Response(JSON.stringify(frame));
    try {
        const loaded = await loadCascadeData('/fcc.json');
        assert.deepEqual(loaded.rimJunctions,frame.rimJunctions);
        assert.deepEqual(loaded.fccClosure,frame.fccClosure);
        assert.equal(loaded.lines[0].displayFamily,'110');
        assert.equal(loaded.lines[0].burgersType,'1/6<110>');
        assert.equal(loaded.comparison.dxaSegments,1);
    } finally { globalThis.fetch = originalFetch; }
});

test('a saved partial on an excluded outline returns to its measured stations in a comparison',async()=>{
    const pts=[[1,2,2],[1,4,4]], drawn=[[0,2,2],[0,4,4]];
    const src=[{lineSource:'hcp_rim',clusterId:'4',loopIndex:1,mainPoints:drawn},
        {lineSource:'hcp_partial',partialId:2,mainPoints:drawn,measuredPoints:pts,rimModel:{cluster:'4',loopIndex:1}}];
    const raw={structure:'hcp',boxSize:[10,10,10],defects:[],comparison:{version:1},saviPrimitives:src,
        loops:[{clusterId:'4',loopIndex:1,collective:{verdict:'not collective'},points:drawn}],lines:[]};
    globalThis.fetch=async()=>new Response(JSON.stringify(raw));
    try {
        const data=await loadCascadeData('/older.json');
        assert.equal(data.saviPrimitives.length,1);
        assert.deepEqual(data.saviPrimitives[0].mainPoints,pts);
        assert.equal(data.saviPrimitives[0].rimModel,undefined);
    } finally {globalThis.fetch=originalFetch;}
});
