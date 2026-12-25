// HCP partial view: a loop whose rim carries placed partials is drawn by those partials and its compact rim
// stretches, not by the plain contour (the cubic close-packed display does the same).
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {createRequire} from 'node:module';
const require = createRequire(new URL('../../csaransh2/package.json', import.meta.url));
const ts = require('typescript');
const src = await readFile(new URL('../../csaransh2/src/types.ts', import.meta.url), 'utf8');
const js = ts.transpileModule(src, {compilerOptions: {target: ts.ScriptTarget.ES2020, module: ts.ModuleKind.ESNext}}).outputText;
const { hcpReplacedLoops, getDislocationLineColor, getOrientationColor } = await import('data:text/javascript;base64,' + Buffer.from(js).toString('base64'));

const loops = [
    { clusterId: '4', loopIndex: 0, displayOrientation: '1/3<11-23>', displayFamily: '<c+a>' },
    { clusterId: '4', loopIndex: 1, displayOrientation: '1/3<11-23>', displayFamily: '<c+a>' },
    { clusterId: '7', loopIndex: 0, displayOrientation: '1/3<11-20>', displayFamily: '<a>' },
];
const placed = { lineSource: 'hcp_partial', lineType: 'free', mainPoints: [], rimModel: { cluster: '4', loopIndex: 0 } };
const measured = { lineSource: 'hcp_partial', lineType: 'free', mainPoints: [] };
const run = { lineSource: 'hcp_rim', lineType: 'free', mainPoints: [], clusterId: '7', loopIndex: 0, displayOrientation: '1/3<11-20>', displayFamily: '<a>' };

test('a loop with a placed partial is replaced, its neighbours are not', () => {
    assert.deepEqual([...hcpReplacedLoops(loops, [placed])], [loops[0]]);
});

test('a partial left as measured replaces no contour', () => {
    assert.equal(hcpReplacedLoops(loops, [measured]).size, 0);
});

test('a compact rim stretch names its loop', () => {
    assert.deepEqual([...hcpReplacedLoops(loops, [run])], [loops[2]]);
});

test('no partial lines, no replacement', () => {
    assert.equal(hcpReplacedLoops(loops, [{ lineSource: 'dxa', lineType: 'free', mainPoints: [] }]).size, 0);
});

test('a compact rim stretch takes the colour of its loop', () => {
    assert.equal(getDislocationLineColor(run, 'hcp'), getOrientationColor('1/3<11-20>', '<a>', 'hcp'));
});
