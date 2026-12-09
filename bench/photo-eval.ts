// Photo -> target pose: closed-loop accuracy and timing.
// Run: npx tsx bench/photo-eval.ts   (writes bench/results/photo.md + photo.json + photo-*.png)
//
// Method. We cannot get ground-truth 3-D landmarks for a real photo, so the
// simulator is its own ground truth:
//  1. solve a pose quasi-statically with FaceSim (known skin positions X_true);
//  2. render that skin with three.js (headless Chromium, SwiftShader WebGL,
//     768 x 768 px, perspective camera at 0.5 m unless stated);
//  3. run the MediaPipe Face Landmarker (float16 v1 model, CPU/WASM) on the image;
//  4. A: 2-D detector error = detected vs true projected vertex position (mm in
//     the image plane at the face; 768 px span 0.22 m);
//  5. B: 3-D target error = recovered target position (photoPose.ts, neutral
//     reference = detection of the rendered neutral) vs true X_true, for the
//     20 drivable target landmarks; jaw angle vs truth;
//  6. C: re-simulation = feed the recovered Pose back into FaceSim, solve, and
//     compare the resulting skin with X_true (RMS over the 468 skin nodes and
//     over the 20 targets), next to the "do nothing" error (neutral vs X_true).
// Limits (flagged): a rendered untextured mesh is not a photo of a person;
// the detector is trained on real faces, so its error here is a lower bound
// on domain match only in the sense that geometry is exact; the mesh topology
// is MediaPipe's own, which may flatter the detector.
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { createRequire } from 'node:module';
import { createServer } from 'vite';
import { FaceSim, type Pose } from '../src/sim/faceSim';
import { EYE_A, EYE_B } from '../src/sim/landmarks';
import { alignDetection, photoToPose, PHOTO_TARGET_IDS, PHOTO_REGIONS, type NormLandmark } from '../src/sim/photoPose';

const { chromium } = createRequire(import.meta.url)('playwright');
const root = new URL('..', import.meta.url).pathname;
const obj = readFileSync(root + 'public/data/canonical_face_model.obj', 'utf8');
const deg = Math.PI / 180;
const both = (n: string, a: number) => ({ [`${n} R`]: a, [`${n} L`]: a });

const POSES: Record<string, Pose> = {
  neutral: { jaw: 0, landmarks: {}, muscles: {} },
  'jaw open 12°': { jaw: 12 * deg, landmarks: {}, muscles: {} },
  'smile (lip-corner landmarks)': { jaw: 2 * deg, landmarks: { 61: [-0.008, 0.007, -0.004], 291: [0.008, 0.007, -0.004] }, muscles: {} },
  'brow raise (frontalis 0.9)': { jaw: 0, landmarks: {}, muscles: both('frontalis', 0.9) },
  'eyes closed (orb. oculi 1.0)': { jaw: 0, landmarks: {}, muscles: both('orbicularis oculi', 1) },
  'lip press (orb. oris 0.9)': { jaw: 0, landmarks: {}, muscles: { 'orbicularis oris': 0.9 } },
  'combined (jaw 8°, frontalis 0.6, smile)': { jaw: 8 * deg, landmarks: { 61: [-0.006, 0.005, -0.003], 291: [0.006, 0.005, -0.003] }, muscles: both('frontalis', 0.6) },
};
const LIP_IDS = [61,146,91,181,84,17,314,405,321,375,291,409,270,269,267,0,37,39,40,185,78,95,88,178,87,14,317,402,318,324,308,415,310,311,312,13,82,81,80,191,76,77,90,180,85,16,315,404,320,307,306,408,304,303,302,11,72,73,74,184,62,96,89,179,86,15,316,403,319,325,292,407,272,271,268,12,38,41,42,183];

function solve(pose: Pose): Float64Array {
  const s = new FaceSim(obj, { h: Infinity, maxIters: 4000, gradTol: 1e-7 });
  s.setPose(pose);
  s.step();
  return s.x.slice(0, s.mesh.nSurf * 3);
}
const sim0 = new FaceSim(obj, {});
const mesh = sim0.mesh;
const rest = mesh.rest, pivot = mesh.jawPivot, mouthY = mesh.mouthCenter[1];
const n = mesh.nSurf;
const dist3 = (a: ArrayLike<number>, b: ArrayLike<number>, i: number, j = i) => Math.hypot(a[i * 3] - b[j * 3], a[i * 3 + 1] - b[j * 3 + 1], a[i * 3 + 2] - b[j * 3 + 2]);
const rms = (v: number[]) => Math.sqrt(v.reduce((a, b) => a + b * b, 0) / v.length);
const f2 = (v: number) => v.toFixed(2);
const median = (v: number[]) => [...v].sort((a, b) => a - b)[Math.floor(v.length / 2)];

const server = await createServer({ root, server: { port: 5198 }, logLevel: 'error' });
await server.listen();
const browser = await chromium.launch({ args: ['--use-gl=swiftshader', '--enable-unsafe-swiftshader'] });
const page = await browser.newPage();
await page.goto('http://localhost:5198/bench/photo/eval.html');
await page.waitForFunction('window.ready === true', null, { timeout: 180000 });
const tris = Array.from(mesh.skinTris);
const colors: number[] = [];
const lip = new Set(LIP_IDS);
for (let i = 0; i < n; i++) colors.push(...(lip.has(i) ? [0.72, 0.38, 0.38] : [0.85, 0.65, 0.55]));

interface Shot { size: number; lms: NormLandmark[] | null; ms: number; proj: number[]; png: string }
async function shoot(x: Float64Array, yaw = 0, pitch = 0, persp = true, save?: string): Promise<Shot> {
  const pos = Array.from(x);
  const ctr = (ids: number[]) => [0, 1, 2].map((k) => ids.reduce((a, i) => a + rest[i * 3 + k], 0) / ids.length);
  const r: Shot = await page.evaluate((s: unknown) => (window as any).shoot(s), { neck: NECK, pos, tris, colors, eyes: [ctr(EYE_A), ctr(EYE_B)], yaw, pitch, persp, dist: 0.5 });
  if (save) writeFileSync(root + 'bench/results/' + save, Buffer.from(r.png.split(',')[1], 'base64'));
  return r;
}
const pxPerM = 768 / 0.22;
const NECK = process.env.NECK !== '0';
function detector2D(s: Shot, ids: number[]): number[] {
  return ids.map((i) => Math.hypot(s.lms![i].x - s.proj[i * 2], s.lms![i].y - s.proj[i * 2 + 1]) * 768 / pxPerM * 1000);
}

const out: Record<string, unknown> = { date: new Date().toISOString(), node: process.version, model: 'face_landmarker float16 v1', image: '768x768 px, SwiftShader WebGL, perspective camera 0.5 m' };
let md = `# Photo -> target pose: closed-loop evaluation\n\n${out.date}, Node ${process.version}, headless Chromium (SwiftShader), MediaPipe Face Landmarker float16 v1 on CPU (WASM, XNNPACK). Method: bench/photo-eval.ts header. Rendered simulator faces, not photos of people.\n\n`;
mkdirSync(root + 'bench/results', { recursive: true });

// --- timing
const truthNeutral = solve(POSES.neutral);
const times: number[] = [];
for (let k = 0; k < 12; k++) times.push((await shoot(truthNeutral)).ms);
out.detectMs = { first: times[0], median: median(times.slice(2)), min: Math.min(...times.slice(2)) };
md += `## Timing\n\nDetection on a 768 x 768 image, CPU delegate, 4-core Xeon 2.1 GHz container (no GPU): first call ${times[0].toFixed(0)} ms (warm-up), then median ${median(times.slice(2)).toFixed(0)} ms (min ${Math.min(...times.slice(2)).toFixed(0)} ms, 10 calls). Pose conversion (Procrustes + jaw fit + targets) is pure TypeScript, timed below.\n\n`;

// --- A, B, C per pose
const neutralShot = await shoot(truthNeutral, 0, 0, true, 'photo-neutral.png');
if (!neutralShot.lms) throw new Error('no face detected on the neutral render');
const W = 768;
const neutralFit = alignDetection(neutralShot.lms, W, W, rest);
md += `## Per-pose accuracy (frontal, perspective 0.5 m)\n\nA = 2-D detector error at the 20 target landmarks (image plane, mm). B = 3-D error of recovered target positions vs truth (mm) and jaw error. C = skin error after re-simulating the recovered pose, RMS over all 468 skin nodes and over the 20 targets (mm), with the "do nothing" error (neutral face vs truth) for scale. Neutral reference = the detected neutral render.\n\n| pose | true motion at targets, max (mm) | A detector mean / max | B target error mean / max | B jaw true / recovered (°) | C skin RMS: re-sim / do nothing | C targets RMS: re-sim / do nothing |\n|---|---|---|---|---|---|---|\n`;
const rows: unknown[] = [];
const dump: unknown[] = [];
const shots: { name: string; pose: Pose; truth: Float64Array; fit: ReturnType<typeof alignDetection> }[] = [];
let convMs: number[] = [];
for (const [name, pose] of Object.entries(POSES)) {
  const truth = solve(pose);
  const shot = await shoot(truth, 0, 0, true, name === 'combined (jaw 8°, frontalis 0.6, smile)' ? 'photo-combined.png' : undefined);
  if (!shot.lms) { md += `| ${name} | no face detected | | | | | |\n`; continue; }
  const A = detector2D(shot, PHOTO_TARGET_IDS);
  const t0 = performance.now();
  const fit = alignDetection(shot.lms, W, W, rest);
  const rec = photoToPose(fit, rest, pivot, mouthY, { neutral: neutralFit.aligned });
  convMs.push(performance.now() - t0);
  // B: recovered target world position = carrier + offset; truth = rest + (truth - truthNeutral)
  const B = PHOTO_TARGET_IDS.map((id) => {
    const c = [0, 1, 2].map((k) => rest[id * 3 + k]);
    // carrier of rec.jaw (lower face) — recompute as photoPose does
    const below = rest[id * 3 + 1] < mouthY - 0.001 && rec.jaw !== 0;
    if (below) {
      const y = rest[id * 3 + 1] - pivot[1], z = rest[id * 3 + 2] - pivot[2], cs = Math.cos(rec.jaw), sn = Math.sin(rec.jaw);
      c[1] = pivot[1] + cs * y - sn * z; c[2] = pivot[2] + sn * y + cs * z;
    }
    const got = c.map((v, k) => v + rec.landmarks[id][k]);
    const want = [0, 1, 2].map((k) => rest[id * 3 + k] + truth[id * 3 + k] - truthNeutral[id * 3 + k]);
    return Math.hypot(got[0] - want[0], got[1] - want[1], got[2] - want[2]) * 1000;
  });
  if (process.env.DUMP) dump.push({ name, pose, truth: Array.from(truth), lms: shot.lms, proj: shot.proj });
  const motion = Math.max(...PHOTO_TARGET_IDS.map((id) => dist3(truth, truthNeutral, id) * 1000));
  // C: re-simulate
  const resim = solve(rec);
  const all = Array.from({ length: n }, (_, i) => i);
  const C = { skin: rms(all.map((i) => dist3(resim, truth, i) * 1000)), skin0: rms(all.map((i) => dist3(truthNeutral, truth, i) * 1000)), tg: rms(PHOTO_TARGET_IDS.map((i) => dist3(resim, truth, i) * 1000)), tg0: rms(PHOTO_TARGET_IDS.map((i) => dist3(truthNeutral, truth, i) * 1000)) };
  const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;
  md += `| ${name} | ${f2(motion)} | ${f2(mean(A))} / ${f2(Math.max(...A))} | ${f2(mean(B))} / ${f2(Math.max(...B))} | ${(pose.jaw / deg).toFixed(1)} / ${(rec.jaw / deg).toFixed(1)} | ${f2(C.skin)} / ${f2(C.skin0)} | ${f2(C.tg)} / ${f2(C.tg0)} |\n`;
  shots.push({ name, pose, truth, fit });
  rows.push({ name, motionMax: motion, A, B, jawTrue: pose.jaw, jawRec: rec.jaw, C, rigidRms: fit.sim.rms, regions: Object.fromEntries(Object.entries(PHOTO_REGIONS).map(([r, ids]) => [r, mean(ids.map((id) => B[PHOTO_TARGET_IDS.indexOf(id)]))])) });
}
out.poses = rows;
if (process.env.DUMP) writeFileSync(process.env.DUMP, JSON.stringify({ neutral: { truth: Array.from(truthNeutral), lms: neutralShot.lms }, poses: dump }));
md += `\nPose conversion time (TypeScript, Node): median ${median(convMs).toFixed(2)} ms.\n\nB by region, mean mm (brows / eyelids / lips):\n\n`;
for (const r of rows as any[]) md += `- ${r.name}: ${f2(r.regions.brows)} / ${f2(r.regions.eyelids)} / ${f2(r.regions.lips)}\n`;

// --- expression-strength (gain) sweep: does scaling the measured motion compensate the detector's under-read?
md += `\n## Expression strength (gain) sweep\n\nThe detector reports only part of the true motion. Least-squares slope of detected vs true displacement over all non-neutral poses (aligned 3-D, 20 targets): GAIN_SLOPE. Below: re-simulated skin RMS error (mm, 468 nodes) for each gain, mean over the 6 expressions (do nothing: DO_NOTHING mm).\n\n| gain | mean skin RMS (mm) | mean target RMS (mm) | jaw open 12° recovered (°) |\n|---|---|---|---|\n`;
{
  let sxy = 0, sxx = 0;
  for (const sh of shots) for (const i of PHOTO_TARGET_IDS) for (let k = 0; k < 3; k++) { const t = sh.truth[i * 3 + k] - truthNeutral[i * 3 + k]; sxy += t * (sh.fit.aligned[i * 3 + k] - neutralFit.aligned[i * 3 + k]); sxx += t * t; }
  md = md.replace('GAIN_SLOPE', (sxy / sxx).toFixed(2));
  out.gainSlope = sxy / sxx;
  const ex = shots.filter((s) => s.name !== 'neutral');
  md = md.replace('DO_NOTHING', f2(ex.reduce((a, s) => a + rms(Array.from({ length: n }, (_, i) => dist3(truthNeutral, s.truth, i) * 1000)), 0) / ex.length));
  const sweep: unknown[] = [];
  for (const gain of [1, 1.25, 1.5, 1.75, 2]) {
    let skin = 0, tg = 0, jaw12 = 0;
    for (const sh of ex) {
      const rec = photoToPose(sh.fit, rest, pivot, mouthY, { neutral: neutralFit.aligned, gain });
      const rs = solve(rec);
      skin += rms(Array.from({ length: n }, (_, i) => dist3(rs, sh.truth, i) * 1000)) / ex.length;
      tg += rms(PHOTO_TARGET_IDS.map((i) => dist3(rs, sh.truth, i) * 1000)) / ex.length;
      if (sh.name.startsWith('jaw open')) jaw12 = rec.jaw / deg;
    }
    md += `| ${gain} | ${f2(skin)} | ${f2(tg)} | ${jaw12.toFixed(1)} |\n`;
    sweep.push({ gain, skin, tg, jaw12 });
  }
  out.gainSweep = sweep;
}

// --- head pose robustness: neutral face + combined expression under yaw / pitch, neutral reference frontal
md += `\n## Head-pose robustness\n\nSame person, neutral reference taken frontally; the expression photo is taken with the head turned. Metric: B target error mean / max (mm), jaw recovered (true 8°) for the combined pose; for the neutral face any non-zero target is pure error.\n\n| view | neutral: B mean / max | combined: B mean / max | combined: jaw (°) | rigid-fit RMS (mm) |\n|---|---|---|---|---|\n`;
const comb = POSES['combined (jaw 8°, frontalis 0.6, smile)'];
const truthComb = solve(comb);
const views: [string, number, number, boolean][] = [['frontal', 0, 0, true], ['yaw 15°', 15, 0, true], ['yaw 30°', 30, 0, true], ['yaw 45°', 45, 0, true], ['pitch +15° (up)', 0, -15, true], ['pitch -15° (down)', 0, 15, true]];
const vrows: unknown[] = [];
for (const [label, yaw, pitch, persp] of views) {
  const res: number[][] = [];
  let jawRec = NaN, rig = NaN;
  for (const truth of [truthNeutral, truthComb]) {
    const shot = await shoot(truth, yaw * deg, pitch * deg, persp, label === 'yaw 30°' && truth === truthComb ? 'photo-yaw30.png' : undefined);
    if (!shot.lms) { res.push([NaN]); continue; }
    const fit = alignDetection(shot.lms, W, W, rest);
    const rec = photoToPose(fit, rest, pivot, mouthY, { neutral: neutralFit.aligned });
    const sCheck = solveTargets(rec);
    res.push(PHOTO_TARGET_IDS.map((id) => Math.hypot(...[0, 1, 2].map((k) => sCheck[id * 3 + k] - (rest[id * 3 + k] + truth[id * 3 + k] - truthNeutral[id * 3 + k]))) * 1000));
    if (truth === truthComb) { jawRec = rec.jaw / deg; rig = fit.sim.rms * 1000; }
  }
  const mm = (v: number[]) => `${f2(v.reduce((a, b) => a + b, 0) / v.length)} / ${f2(Math.max(...v))}`;
  md += `| ${label} | ${mm(res[0])} | ${mm(res[1])} | ${jawRec.toFixed(1)} | ${f2(rig)} |\n`;
  vrows.push({ label, yaw, pitch, persp, neutral: res[0], combined: res[1], jawRec, rigidRms: rig });
}
out.views = vrows;

/** Target world positions implied by a Pose (carrier + offset), indexed by id. */
function solveTargets(p: Pose): Float64Array {
  const t = new Float64Array(468 * 3);
  for (const id of PHOTO_TARGET_IDS) {
    const c = [rest[id * 3], rest[id * 3 + 1], rest[id * 3 + 2]];
    if (rest[id * 3 + 1] < mouthY - 0.001 && p.jaw !== 0) {
      const y = c[1] - pivot[1], z = c[2] - pivot[2], cs = Math.cos(p.jaw), sn = Math.sin(p.jaw);
      c[1] = pivot[1] + cs * y - sn * z; c[2] = pivot[2] + sn * y + cs * z;
    }
    for (let k = 0; k < 3; k++) t[id * 3 + k] = c[k] + p.landmarks[id][k];
  }
  return t;
}

// --- without a neutral reference (generic mesh as neutral)
const rec0 = photoToPose(alignDetection(neutralShot.lms, W, W, rest), rest, pivot, mouthY);
const noRef = PHOTO_TARGET_IDS.map((id) => Math.hypot(...rec0.landmarks[id]) * 1000);
md += `\n## Without a neutral photo\n\nNeutral render, generic rest mesh used as the neutral: every target offset is error (detector bias + gravity sag of the rendered neutral). Mean ${f2(noRef.reduce((a, b) => a + b, 0) / noRef.length)} mm, max ${f2(Math.max(...noRef))} mm, jaw ${(rec0.jaw / deg).toFixed(1)}°. For a real person the face-shape difference to the generic mesh adds to this (unit test: an 8 % wider face gives several mm), so the app asks for a neutral photo first.\n`;
out.noReference = { offsetsMm: noRef, jaw: rec0.jaw };

writeFileSync(root + 'bench/results/photo.md', md);
writeFileSync(root + 'bench/results/photo.json', JSON.stringify(out, null, 1));
console.log(md);
await browser.close();
await server.close();
