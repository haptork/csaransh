/** Insert a pHYs chunk so the PNG carries its print resolution (LaTeX and Word then size it correctly). */
export async function setPngDpi(blob: Blob, dpi: number): Promise<Blob> {
    const bytes = new Uint8Array(await blob.arrayBuffer());
    const table = new Uint32Array(256).map((_, n) => { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; return c >>> 0; });
    const crc = (data: Uint8Array) => { let c = 0xffffffff; for (const b of data) c = table[(c ^ b) & 255] ^ (c >>> 8); return (c ^ 0xffffffff) >>> 0; };
    const ppm = Math.round(dpi / 0.0254);
    const chunk = new Uint8Array(21), view = new DataView(chunk.buffer);
    view.setUint32(0, 9); chunk.set([0x70, 0x48, 0x59, 0x73], 4);              // length, "pHYs"
    view.setUint32(8, ppm); view.setUint32(12, ppm); chunk[16] = 1;              // x, y pixels per metre, unit = metre
    view.setUint32(17, crc(chunk.subarray(4, 17)));
    const afterIhdr = 8 + 25;                                                       // signature + IHDR chunk
    const out = new Uint8Array(bytes.length + chunk.length);
    out.set(bytes.subarray(0, afterIhdr)); out.set(chunk, afterIhdr); out.set(bytes.subarray(afterIhdr), afterIhdr + chunk.length);
    return new Blob([out], { type: 'image/png' });
}
