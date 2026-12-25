import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {createRequire} from 'node:module';
const require=createRequire(new URL('../../csaransh2/package.json',import.meta.url));
const ts=require('typescript');
const load=async path=>{
    const src=await readFile(new URL('../../csaransh2/src/'+path,import.meta.url),'utf8');
    const js=ts.transpileModule(src,{compilerOptions:{target:ts.ScriptTarget.ES2020,module:ts.ModuleKind.ESNext}}).outputText;
    return import('data:text/javascript;base64,'+Buffer.from(js).toString('base64'));
};
const S=await load('utils/comparisonStyle.ts');
const T=await load('types.ts');

test('every family colour written on the status bar reads at 4.5:1 or better',()=>{
    // the two that did not (10 December): c+a under Loops by Burgers 1.6:1, <a> under SIA directions 2.8:1
    for(const hex of ['#343a40','#6f42c1',...Object.values(T.HCP_FAMILY_COLOURS)]){
        const shown=S.readableOnBar(hex);
        assert.ok(S.contrastRatio(shown,S.STATUS_BAR_BACKING)>=4.5,`${hex} -> ${shown}`);
    }
    for(const family of ['<a>','<c>','<c+a>','<c/2+p>','1/3<11-23>','1/3<11-20>','<0001>','1/6<20-23>','1/3<10-10>']){
        const raw=T.getOrientationColor(undefined,family,'hcp');
        if(/^#[0-9a-f]{6}$/i.test(raw)) assert.ok(S.contrastRatio(S.readableOnBar(raw),S.STATUS_BAR_BACKING)>=4.5,`${family} ${raw}`);
    }
    assert.equal(S.readableOnBar('#ffffff'),'#ffffff');           // a readable colour is left as it is
    assert.ok(Math.abs(S.contrastRatio('#000000','#ffffff')-21)<1e-9);
});
