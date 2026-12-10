// Cheap "splatting-style" skin appearance: which representation of skin colour gives the
// best picture per byte and per millisecond on the simulated face? (decision log 29)
// Run: npx tsx bench/skin-look.ts   (writes bench/results/skin-look.md + .json + skin-look-albedo.png,
//      per-shot PNGs in bench/results/skin-look-shots/; then python3 bench/skin-look-grid.py for the figures)
//
// Ground truth. No photo of a person can be fetched into this container and none is
// committed, so the reference appearance is the procedural demo skin of
// src/sim/appearance.ts at 1024 x 1024 px in the MediaPipe UV chart (smooth cheeks and
// forehead, sharp lips / brows / lash lines, freckles, pore noise). Every representation is
// built from it; "texture 1024²" on the render skin is the reference picture.
//
// Part A (Node, texture space): each representation is decoded back to the 1024 px chart
// and compared with the ground truth over the chart's face triangles: PSNR (RGB) and mean
// SSIM (luma, 8 x 8 windows). Sizes: RGB8 texture 3 B/texel; BC1 (DXT1, the usual GPU
// block compression) 0.5 B/texel, our simple bounding-box encoder (a production encoder is
// ~0.5-1 dB better); splats 9 B each after quantisation (x, y 16 bit; log2 sigma 8 bit
// each; colour 8 bit x 3), checked by decoding the quantised splats.
//
// Part B (headless Chromium, SwiftShader WebGL, 768 x 768 px): each look of
// src/app/skinLook.ts drawn on the embedded render skin (Loop x2, about 7k vertices) of the
// full head, three poses solved quasi-statically by FaceSim, three views, lit by the app's
// lights. PSNR / SSIM vs the reference picture inside the face chart's silhouette (head cap excluded: all looks use the base tone there);
// coverage = fraction of silhouette pixels drawn at all. Frame time = median of 30 frames of
// (CPU update + splat pre-pass + draw + glFinish) with the skin moving every frame.
// SwiftShader is a CPU rasteriser: absolute times are not GPU times; ratios between looks
// of similar kind are indicative only (flagged in the log).
//
// Part C (same page): photo loop. The reference-textured face is rendered (front and yaw
// 40°), the MediaPipe Face Landmarker (float16, CPU) finds the 478 landmarks, unwrapPhoto
// maps the picture into the chart, and the result is compared with the true demo skin.
// Needs public/models/face_landmarker.task (npm run predev or prebuild downloads it).
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { createRequire } from 'node:module';
import { createServer } from 'vite';
import { FaceSim, type Pose } from '../src/sim/faceSim';
import { DEFAULT_FACE_OPTIONS, DEFAULT_HEAD } from '../src/sim/faceMesh';
import { deformRender, layerSurfaces, renderMeshes } from '../src/sim/layers';
import { chartMask, demoAlbedo, fitSplats, makeImg, mediapipeUV, psnr, renderSplats, resample, skinRenderUV, ssim, type Img, type Splat2 } from '../src/sim/appearance';
import { encodePNG } from './lib/png';

const { chromium } = createRequire(import.meta.url)('playwright');
const root = new URL('..', import.meta.url).pathname;
const obj = readFileSync(root + 'public/data/canonical_face_model.obj', 'utf8');
const out: Record<string, unknown> = { date: new Date().toISOString(), node: process.version };
const f2 = (v: number) => (Number.isFinite(v) ? v.toFixed(2) : '∞');
const f3 = (v: number) => (Number.isFinite(v) ? v.toFixed(3) : '1');
const kb = (b: number) => (b / 1024).toFixed(b < 10240 ? 1 : 0);
mkdirSync(root + 'bench/results/skin-look-shots', { recursive: true }); // per-shot PNGs (not committed; bench/skin-look-grid.py makes the committed figures)

// ------------------------------------------------------------------ part A: texture space
const N = 1024, FIT = 512;
const { uv, tris } = mediapipeUV(obj);
let t = performance.now();
const gt = demoAlbedo(N, uv, tris);
const albedoMs = performance.now() - t;
const M = gt.mask!;
const score = (img: Img) => ({ psnr: psnr(img.data, gt.data, N * N, M), ssim: ssim(img.data, gt.data, N, N, M) });

/** BC1 (DXT1) encode + decode, bounding-box endpoints in RGB565, 4-colour mode. */
function bc1(img: Img): Img {
  const W = img.w, o = makeImg(W, W);
  const q = (c: number[]) => [Math.round(c[0] * 31) / 31, Math.round(c[1] * 63) / 63, Math.round(c[2] * 31) / 31];
  for (let by = 0; by < W; by += 4) for (let bx = 0; bx < W; bx += 4) {
    const px: number[][] = [];
    for (let y = 0; y < 4; y++) for (let x = 0; x < 4; x++) { const i = ((by + y) * W + bx + x) * 3; px.push([img.data[i], img.data[i + 1], img.data[i + 2]]); }
    // principal axis by power iteration, endpoints = extreme projections (inset 1/16)
    const mean = [0, 1, 2].map((k) => px.reduce((a, p) => a + p[k], 0) / 16);
    let ax = [1, 1, 1];
    for (let it = 0; it < 8; it++) {
      const n = [0, 0, 0];
      for (const p of px) { const d = [p[0] - mean[0], p[1] - mean[1], p[2] - mean[2]]; const s = d[0] * ax[0] + d[1] * ax[1] + d[2] * ax[2]; for (let k = 0; k < 3; k++) n[k] += d[k] * s; }
      const l = Math.hypot(...n) || 1; ax = n.map((v) => v / l);
    }
    const pr = px.map((p) => (p[0] - mean[0]) * ax[0] + (p[1] - mean[1]) * ax[1] + (p[2] - mean[2]) * ax[2]);
    let lo = Math.min(...pr), hi = Math.max(...pr);
    const inset = (hi - lo) / 16; lo += inset; hi -= inset;
    const c0 = q(mean.map((m, k) => Math.max(0, Math.min(1, m + hi * ax[k])))), c1 = q(mean.map((m, k) => Math.max(0, Math.min(1, m + lo * ax[k]))));
    const pal = [c0, c1, c0.map((v, k) => (2 * v + c1[k]) / 3), c0.map((v, k) => (v + 2 * c1[k]) / 3)];
    px.forEach((p, j) => {
      let best = 0, bd = Infinity;
      pal.forEach((c, m) => { const d = (p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2 + (p[2] - c[2]) ** 2; if (d < bd) { bd = d; best = m; } });
      const i = ((by + (j >> 2)) * W + bx + (j & 3)) * 3;
      o.data.set(pal[best], i);
    });
  }
  return o;
}
const upsample = (small: Img) => {
  // bilinear back to N (same as resample's second half)
  const s = small.w, f = N / s, b = makeImg(N, N);
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const sx = Math.max(0, Math.min(s - 1.0001, (x + 0.5) / f - 0.5)), sy = Math.max(0, Math.min(s - 1.0001, (y + 0.5) / f - 0.5));
    const x0 = Math.floor(sx), y0 = Math.floor(sy), fx = sx - x0, fy = sy - y0;
    for (let k = 0; k < 3; k++) {
      const p = (yy: number, xx: number) => small.data[(yy * s + xx) * 3 + k];
      b.data[(y * N + x) * 3 + k] = (p(y0, x0) * (1 - fx) + p(y0, x0 + 1) * fx) * (1 - fy) + (p(y0 + 1, x0) * (1 - fx) + p(y0 + 1, x0 + 1) * fx) * fy;
    }
  }
  return b;
};
/** Quantise splats to the 9-byte storage format and back. */
function quantise(sp: Splat2[], fit: number): Splat2[] {
  const qs = (s: number) => 2 ** (Math.round(((Math.log2(Math.max(s, 0.25)) + 2) / 11) * 255) / 255 * 11 - 2); // 0.25 .. 512 px
  const qx = (x: number) => Math.round((x / fit) * 65535) / 65535 * fit;
  return sp.map((s) => ({ ...s, x: qx(s.x), y: qx(s.y), sx: qs(s.sx), sy: qs(s.sy), c: s.c.map((c) => Math.round(c * 255) / 255) as [number, number, number] }));
}

interface RowA { rep: string; bytes: number; psnr: number; ssim: number; ms?: number }
const rowsA: RowA[] = [];
const fitImg: Img = { ...resample(gt, FIT).small, mask: chartMask(FIT, uv, tris) };
for (const s of [64, 128, 256, 512]) {
  const r = resample(gt, s);
  rowsA.push({ rep: `RGB8 texture ${s}²`, bytes: s * s * 3, ...score(r.back) });
  rowsA.push({ rep: `BC1 texture ${s}²`, bytes: (s * s) / 2, ...score(upsample(bc1(r.small))) });
}
rowsA.push({ rep: 'BC1 texture 1024²', bytes: (N * N) / 2, ...score(bc1(gt)) });
const splatSets: Record<string, Splat2[]> = {};
for (const layout of ['adaptive', 'uniform'] as const)
  for (const k of [1024, 2048, 4096, 8192, 16384]) {
    t = performance.now();
    const sp = fitSplats(fitImg, k, { layout, overlap: 0.4, maxAspect: 4 });
    const ms = performance.now() - t;
    const q = quantise(sp, FIT);
    splatSets[`${layout} ${k}`] = sp;
    rowsA.push({ rep: `${layout} splats ${sp.length} (quantised 9 B)`, bytes: sp.length * 9, ms, ...score(renderSplats(q, FIT, N)) });
  }
// ablations at 4096 adaptive
const ablation: RowA[] = [];
for (const [label, o] of [
  ['overlap 0.4, aspect 4, 4 sweeps (default)', { overlap: 0.4, maxAspect: 4, sweeps: 4 }],
  ['no colour sweeps (cell means only)', { overlap: 0.4, maxAspect: 4, sweeps: 0 }],
  ['overlap 0.3', { overlap: 0.3, maxAspect: 4, sweeps: 4 }],
  ['overlap 0.55', { overlap: 0.55, maxAspect: 4, sweeps: 4 }],
  ['unlimited aspect', { overlap: 0.4, maxAspect: Infinity, sweeps: 4 }],
] as const) {
  t = performance.now();
  const sp = fitSplats(fitImg, 4096, o);
  ablation.push({ rep: label, bytes: sp.length * 9, ms: performance.now() - t, ...score(renderSplats(sp, FIT, N)) });
}
out.partA = { albedoMs, rows: rowsA, ablation };
writeFileSync(root + 'bench/results/skin-look-albedo.png', encodePNG(N, N, gt.data, true));
writeFileSync(root + 'bench/results/skin-look-shots/splats4k-chart.png', encodePNG(N, N, renderSplats(splatSets['adaptive 4096'], FIT, N).data, true));
writeFileSync(root + 'bench/results/skin-look-shots/tex128-chart.png', encodePNG(N, N, resample(gt, 128).back.data, true));
console.log('part A done');

// ------------------------------------------------------------------ part B: on the simulated face
const mesh = { ...DEFAULT_FACE_OPTIONS, head: { ...DEFAULT_HEAD, scalp: 'rigid' as const } };
const deg = Math.PI / 180;
const POSES: Record<string, Pose> = {
  neutral: { jaw: 0, landmarks: {}, muscles: {} },
  'smile, jaw 6°': { jaw: 6 * deg, landmarks: { 61: [-0.008, 0.007, -0.004], 291: [0.008, 0.007, -0.004] }, muscles: {} },
  'jaw open 14°, brows up': { jaw: 14 * deg, landmarks: {}, muscles: { 'frontalis R': 0.9, 'frontalis L': 0.9 } },
};
const sim0 = new FaceSim(obj, { mesh });
const render = renderMeshes(sim0.mesh, sim0.model, layerSurfaces(sim0.mesh, sim0.model.fiber)).skin;
const ruv = skinRenderUV(sim0.mesh.rest, sim0.mesh.skinTris, uv);
if (ruv.length / 3 !== render.rest.length / 3) throw new Error(`UV count ${ruv.length / 3} != render vertices ${render.rest.length / 3}`);
const posed: Record<string, number[]> = {};
for (const [name, pose] of Object.entries(POSES)) {
  const s = new FaceSim(obj, { mesh, h: Infinity, maxIters: 4000, gradTol: 1e-7 });
  s.setPose(pose);
  s.step();
  const o = new Float32Array(render.rest.length);
  deformRender(render, s.x, o);
  posed[name] = Array.from(o);
}
console.log('poses solved');

const server = await createServer({ root, server: { port: 5199 }, logLevel: 'error' });
await server.listen();
const browser = await chromium.launch({ args: ['--use-gl=swiftshader', '--enable-unsafe-swiftshader'] });
const page = await browser.newPage();
page.on('console', (m: { text(): string }) => console.log('[page]', m.text()));
await page.goto('http://localhost:5199/bench/skin-look/index.html');
await page.waitForFunction('window.loaded === true', null, { timeout: 180000 });
const info = await page.evaluate((d: unknown) => (window as any).setup(d), { rest: posed.neutral, tris: Array.from(render.tris), ruv: Array.from(ruv), poses: posed, albedoSize: N, fitSize: FIT });
const variants = await page.evaluate(() => (window as any).variantInfo());
const shots = ['smile, jaw 6°|mouth close-up', 'neutral|front', 'neutral|yaw 40°'];
const q = await page.evaluate((s: string[]) => (window as any).quality(s), shots);
const timing = await page.evaluate(([n, v]: [number, string]) => (window as any).timing(n, v), [30, 'front']);
const loop = await page.evaluate((v: string[]) => (window as any).photoLoop(v), ['front', 'yaw 40°']);
for (const r of loop) if (r.detected) {
  const slug = r.view.replace(/[^a-z0-9]+/gi, '-').toLowerCase();
  writeFileSync(root + `bench/results/skin-look-shots/photo-loop-unwrapped-${slug}.png`, Buffer.from(r.png.split(',')[1], 'base64'));
  writeFileSync(root + `bench/results/skin-look-shots/photo-loop-photo-${slug}.png`, Buffer.from(r.photo.split(',')[1], 'base64'));
}
await browser.close();
await server.close();
for (const [k, url] of Object.entries(q.pngs as Record<string, string>)) {
  const [v, pose, view] = k.split('|');
  if (!/reference|texture 128|adaptive splats 40|dense|rectangles|vertex|baked/.test(v)) continue;
  const slug = (v + '-' + pose + '-' + view).toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/-+$/, '');
  writeFileSync(root + `bench/results/skin-look-shots/${slug}.png`, Buffer.from(url.split(',')[1], 'base64'));
}
out.partC = loop.map(({ png, photo, ...r }: { png: string; photo: string }) => r);
out.partB = { info, variants, quality: q.out, timing, render: { vertices: render.rest.length / 3, triangles: render.tris.length / 3 } };
writeFileSync(root + 'bench/results/skin-look.json', JSON.stringify(out, null, 1));

// ------------------------------------------------------------------ report
let md = `# Skin appearance: textures vs adaptive splats vs 3DGS-style splats\n\n${out.date}, Node ${process.version}, headless Chromium + SwiftShader (CPU rasteriser), 4-core container, no GPU. Method: header of bench/skin-look.ts. Ground truth = procedural demo skin (not a photo).\n\n`;
md += `## A. Texture space (1024² chart, ${albedoMs.toFixed(0)} ms to generate the demo skin)\n\n| representation | bytes | PSNR (dB) | SSIM | fit (ms) |\n|---|---|---|---|---|\n`;
for (const r of [...rowsA].sort((a, b) => a.bytes - b.bytes)) md += `| ${r.rep} | ${kb(r.bytes)} KB | ${f2(r.psnr)} | ${f3(r.ssim)} | ${r.ms ? r.ms.toFixed(0) : ''} |\n`;
md += `\nAblation (adaptive, 4096 requested, unquantised):\n\n| setting | PSNR (dB) | SSIM | fit (ms) |\n|---|---|---|---|\n`;
for (const r of ablation) md += `| ${r.rep} | ${f2(r.psnr)} | ${f3(r.ssim)} | ${r.ms!.toFixed(0)} |\n`;
md += `\n## B. On the simulated face (render skin ${render.rest.length / 3} vertices, ${render.tris.length / 3} triangles)\n\nFit time in the browser (ms): ${Object.entries((info as any).fitMs).map(([k, v]) => `${k} ${(v as number).toFixed(0)}`).join(', ')}; demo skin ${(info as any).albedoMs.toFixed(0)} ms.\n\n`;
const qa = q.out as { variant: string; pose: string; view: string; psnr: number; ssim: number; coverage: number }[];
const mean = (a: number[]) => a.reduce((x, y) => x + y, 0) / a.length;
md += `| look | primitives | stored bytes | PSNR mean (dB) | PSNR worst | SSIM mean | coverage min | frame (ms, SwiftShader) | of which CPU update (ms) |\n|---|---|---|---|---|---|---|---|---|\n`;
for (const v of variants as { name: string; prims: string; bytes: number }[]) {
  const r = qa.filter((x) => x.variant === v.name), tm = (timing as { variant: string; frameMs: number; cpuMs: number }[]).find((x) => x.variant === v.name)!;
  md += `| ${v.name} | ${v.prims} | ${kb(v.bytes)} KB | ${f2(mean(r.map((x) => x.psnr)))} | ${f2(Math.min(...r.map((x) => x.psnr)))} | ${f3(mean(r.map((x) => x.ssim)))} | ${(Math.min(...r.map((x) => x.coverage)) * 100).toFixed(1)} % | ${tm.frameMs.toFixed(1)} | ${tm.cpuMs.toFixed(2)} |\n`;
}
md += `\nPer pose and view (PSNR dB / SSIM):\n\n| look | ${[...new Set(qa.map((x) => x.pose + ', ' + x.view))].join(' | ')} |\n|---|${[...new Set(qa.map((x) => x.pose + x.view))].map(() => '---').join('|')}|\n`;
for (const v of variants as { name: string }[]) md += `| ${v.name} | ${qa.filter((x) => x.variant === v.name).map((x) => `${f2(x.psnr)} / ${f3(x.ssim)}`).join(' | ')} |\n`;
md += `\n## C. Photo loop (render the reference face, detect with MediaPipe, unwrap into the chart, compare with the true demo skin)\n\nThe rendered "photo" has the app's lighting baked in, which the true albedo does not, so this measures detector + unwrap + baked shading together. Centre = chart within ±0.3 of its middle (eyes, nose, mouth, inner cheeks).\n\nRaw = as unwrapped; gain-corrected = after the best per-channel gain (exposure and white balance, fitted against the truth, so an upper bound on what an automatic exposure fix could give).\n\nDe-lit = delight() (self-quotient, sigma 24 px of 1024) on the skin pixels only (background seen through the eye and mouth holes of the rendered face excluded), next to the raw unwrap on the same pixels; this is the automatic option the app uses.\n\n| view | face found | unwrap (ms) | raw PSNR chart / centre (dB) | raw SSIM | gain (R, G, B) | gain-corrected PSNR chart / centre (dB) | gain-corrected SSIM | skin pixels: raw / de-lit PSNR (dB) | de-lit SSIM | skin pixels, gain-corrected: raw / de-lit PSNR (dB) |\n|---|---|---|---|---|---|---|---|---|---|---|\n`;
for (const r of out.partC as { view: string; detected: boolean; unwrapMs: number; psnr: number; ssim: number; psnrCentre: number; gain: number[]; psnrGain: number; psnrGainCentre: number; ssimGain: number; delit: { psnr: number; ssim: number; rawSkin: number; rawSkinGain: number; delitGain: number } }[]) md += r.detected ? `| ${r.view} | yes | ${r.unwrapMs.toFixed(0)} | ${f2(r.psnr)} / ${f2(r.psnrCentre)} | ${f3(r.ssim)} | ${r.gain.map((g) => g.toFixed(2)).join(', ')} | ${f2(r.psnrGain)} / ${f2(r.psnrGainCentre)} | ${f3(r.ssimGain)} | ${f2(r.delit.rawSkin)} / ${f2(r.delit.psnr)} | ${f3(r.delit.ssim)} | ${f2(r.delit.rawSkinGain)} / ${f2(r.delit.delitGain)} |\n` : `| ${r.view} | no | | | | | | | | | |\n`;
writeFileSync(root + 'bench/results/skin-look.md', md);
console.log(md);
