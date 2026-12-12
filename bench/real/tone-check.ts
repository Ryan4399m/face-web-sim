import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { createServer } from 'vite';
const root = '/home/user/face-web-sim/';
const { chromium } = createRequire(root + 'package.json')('playwright');
const server = await createServer({ root, server: { port: 5201 }, logLevel: 'error' });
await server.listen();
const b = await chromium.launch(); const p = await b.newPage();
await p.goto('http://localhost:5201/bench/real/detect.html');
await p.waitForFunction('window.ready === true', null, { timeout: 180000 });
for (const f of process.argv.slice(2)) {
  const r = await p.evaluate(([u]: [string]) => (window as any).detect(u, 1280), ['data:image/png;base64,' + readFileSync(f).toString('base64')] as [string]);
  const t = r.tone; const s = (v: number[]) => v.map((x: number) => x.toFixed(3)).join(',');
  const srgb = (v: number[]) => v.map((c: number) => Math.round(255 * (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055))).join(',');
  console.log(f.split('/').slice(-3).join('/'), 'skin', s(t.skin), 'sclera', t.sclera && s(t.sclera), 'albedo', s(t.albedo), 'sRGB', srgb(t.albedo), '|', t.note);
}
await b.close(); await server.close(); process.exit(0);
