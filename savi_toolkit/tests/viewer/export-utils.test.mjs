import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import zlib from 'node:zlib';
import { createRequire } from 'node:module';
const require = createRequire(new URL('../../csaransh2/package.json', import.meta.url));
const ts = require('typescript');
const load = async name => {
    const source = await readFile(new URL(`../../csaransh2/src/${name}`, import.meta.url), 'utf8');
    const js = ts.transpileModule(source, { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ESNext } }).outputText;
    return import('data:text/javascript;base64,' + Buffer.from(js).toString('base64'));
};
const { setPngDpi } = await load('utils/png.ts');
const { sampleColormap, colormapCss, COLORMAPS } = await load('utils/colormaps.ts');

// smallest valid PNG: 1x1 RGBA
function tinyPng() {
    const chunk = (type, body) => { const t = Buffer.from(type), len = Buffer.alloc(4); len.writeUInt32BE(body.length); const crc = Buffer.alloc(4); crc.writeUInt32BE(zlib.crc32(Buffer.concat([t, body])) >>> 0); return Buffer.concat([len, t, body, crc]); };
    const ihdr = Buffer.alloc(13); ihdr.writeUInt32BE(1, 0); ihdr.writeUInt32BE(1, 4); ihdr[8] = 8; ihdr[9] = 6;
    return Buffer.concat([Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), chunk('IHDR', ihdr), chunk('IDAT', zlib.deflateSync(Buffer.from([0, 1, 2, 3, 4]))), chunk('IEND', Buffer.alloc(0))]);
}
function chunks(buf) {
    const out = []; let i = 8;
    while (i < buf.length) { const n = buf.readUInt32BE(i), type = buf.toString('latin1', i + 4, i + 8); out.push({ type, body: buf.subarray(i + 8, i + 8 + n), crc: buf.readUInt32BE(i + 8 + n), raw: buf.subarray(i + 4, i + 8 + n) }); i += 12 + n; }
    return out;
}

test('PNG export records its print resolution in a valid pHYs chunk right after IHDR', async () => {
    const png = tinyPng();
    const out = Buffer.from(await (await setPngDpi(new Blob([png], { type: 'image/png' }), 600)).arrayBuffer());
    const parts = chunks(out);
    assert.deepEqual(parts.map(c => c.type), ['IHDR', 'pHYs', 'IDAT', 'IEND']);
    const phys = parts[1];
    assert.equal(phys.body.readUInt32BE(0), 23622);            // 600 dpi in pixels per metre
    assert.equal(phys.body.readUInt32BE(4), 23622);
    assert.equal(phys.body[8], 1);                              // unit: metre
    for (const c of parts) assert.equal(zlib.crc32(c.raw) >>> 0, c.crc, `${c.type} CRC`);
    assert.deepEqual(out.subarray(out.length - 12), png.subarray(png.length - 12));   // trailing chunks untouched
});

test('colormaps hit their end colors, clamp out-of-range values and tolerate NaN', () => {
    const hex = rgb => '#' + rgb.map(v => Math.round(v * 255).toString(16).padStart(2, '0')).join('');
    assert.equal(hex(sampleColormap('viridis', 0)), COLORMAPS.viridis[0]);
    assert.equal(hex(sampleColormap('viridis', 1)), COLORMAPS.viridis.at(-1));
    assert.equal(hex(sampleColormap('viridis', -5)), COLORMAPS.viridis[0]);
    assert.equal(hex(sampleColormap('viridis', 7)), COLORMAPS.viridis.at(-1));
    assert.equal(hex(sampleColormap('viridis', NaN)), COLORMAPS.viridis[0]);
    assert.equal(hex(sampleColormap('coolwarm', .5)), COLORMAPS.coolwarm[2]);       // diverging midpoint is the neutral stop
    assert.equal(hex(sampleColormap('no-such-map', 0)), COLORMAPS.viridis[0]);      // unknown names fall back
    const mid = sampleColormap('plasma', .5); assert.ok(mid.every(v => v >= 0 && v <= 1));
    assert.match(colormapCss('magma'), /^linear-gradient\(90deg, #000004,/);
});
