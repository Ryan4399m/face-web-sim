// Minimal PNG writer (RGB8) for bench figures.
import { deflateSync } from 'node:zlib';
const table = new Int32Array(256).map((_, n) => { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; return c; });
const crc = (b: Uint8Array) => { let c = -1; for (const x of b) c = table[(c ^ x) & 255] ^ (c >>> 8); return (c ^ -1) >>> 0; };
function chunk(type: string, data: Uint8Array): Buffer {
  const t = Buffer.concat([Buffer.from(type, 'ascii'), Buffer.from(data)]);
  const len = Buffer.alloc(4); len.writeUInt32BE(data.length);
  const c = Buffer.alloc(4); c.writeUInt32BE(crc(t));
  return Buffer.concat([len, t, c]);
}
/** rgb: 0..1 floats (3 per pixel) or 0..255 bytes; flipY = rows stored bottom-up */
export function encodePNG(w: number, h: number, rgb: ArrayLike<number>, flipY = false, bytes = false): Buffer {
  const raw = Buffer.alloc((w * 3 + 1) * h);
  for (let y = 0; y < h; y++) {
    const sy = flipY ? h - 1 - y : y;
    raw[y * (w * 3 + 1)] = 0;
    for (let i = 0; i < w * 3; i++) {
      const v = rgb[sy * w * 3 + i];
      raw[y * (w * 3 + 1) + 1 + i] = bytes ? v : Math.max(0, Math.min(255, Math.round(v * 255)));
    }
  }
  const ihdr = Buffer.alloc(13); ihdr.writeUInt32BE(w, 0); ihdr.writeUInt32BE(h, 4); ihdr[8] = 8; ihdr[9] = 2;
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', ihdr), chunk('IDAT', deflateSync(raw)), chunk('IEND', new Uint8Array())]);
}
