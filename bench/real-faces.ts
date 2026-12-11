// Webcam/photo -> target pose, measured on REAL faces with measured 3-D ground truth.
// Run: MULTIFACE=/path/multiface.json[,more.json] npx tsx bench/real-faces.ts
// Writes bench/results/real-faces.{md,json}. Images and meshes are NOT committed
// (Multiface, CC BY-NC 4.0, Wuu et al. 2022); tools/multiface/ fetches the subset.
//
// Data: Multiface subjects in a calibrated multi-camera stage, per expression the
// peak frame (largest mean vertex motion from the first frame), its tracked mesh
// (7306 vertices, mm) with head pose, and photos from two near-frontal cameras.
//
// Method.
//  1. MediaPipe Face Landmarker (same model/options as the app) on every photo,
//     downscaled to 1280 px on the long side (webcam-like).
//  2. Ground-truth correspondence per camera: each of the 468 landmarks detected on
//     that camera's NEUTRAL photo is ray-cast onto the tracked neutral mesh
//     (nearest visible triangle under the pixel) -> barycentric point on the mesh.
//     The same barycentric point on the expression mesh, in head coordinates, gives
//     the TRUE 3-D motion of that landmark (detector error is excluded from truth).
//  3. Truth is mapped into the simulation frame with the similarity (scale s,
//     rotation) that best maps the person's neutral landmark points onto the generic
//     rest mesh (Umeyama, all 468), i.e. motion is normalised to the generic face size.
//  4. Methods predict the skin displacement of the evaluation landmarks (the lab
//     landmarks: lips, brows, eyelids, cheek; ARKIT_IDS):
//      A  current app: landmark offsets from the person's neutral photo x gain (1.5 default; 1.0 also shown)
//      B  MediaPipe expression scores (52 ARKit blendshape scores) -> weighted sum of the
//         Face Cap ARKit shapes (arkit.ts); scores relative to the neutral photo's scores
//      B0 as B with raw scores (no neutral photo)
//  5. Error = RMS over evaluation landmarks of |predicted - true| (mm, generic face size),
//     next to the "do nothing" error RMS |true|; jaw angle error vs the jaw fitted
//     to the true chin motion (same fitJaw as the app).
//  6. Simulation stage: each predicted pose is turned into muscle targets as the app
//     does and simulated (full head, collisions, 60 frames at 60 Hz from neutral); the
//     simulated skin is compared with the truth the same way.
import { readFileSync, writeFileSync, existsSync } from 'node:fs';
import { createRequire } from 'node:module';
import { createServer } from 'vite';
import { FaceSim, lerpPose, minJerk, NEUTRAL, type Pose } from '../src/sim/faceSim';
import { DEFAULT_FACE_OPTIONS, DEFAULT_HEAD } from '../src/sim/faceMesh';
import { decodeSkull } from '../src/sim/skull';
import { GENERIC_MUSCLES } from '../src/sim/anatomy';
import { ARKIT_IDS } from '../src/sim/arkitIds';
import { alignDetection, carrierOf, fitJaw, RIGID_IDS, fitSimilarity, applySimilarity, photoToPose, type NormLandmark } from '../src/sim/photoPose';
import { blendshapePose, scoresToWeights } from '../src/sim/blendshapePose';
import { applyGains } from '../src/sim/muscleTargets';
import { fitWeights, fittedPose, shapeBasis } from '../src/sim/blendshapeFit';
import { arkitMusclePose } from '../src/sim/arkitMuscle';
import { LAB_LANDMARKS } from '../src/sim/labPoses';
import { fitShapeWarp, landmarkNeighbours, mirrorMap, shapeOffsets, warpPoints } from '../src/sim/headShape';

const root = new URL('..', import.meta.url).pathname;
const files = (process.env.MULTIFACE ?? '/tmp/mf/set/6795937/multiface.json').split(',');
const SIMULATE = process.env.SIM !== '0';
const obj = readFileSync(root + 'public/data/canonical_face_model.obj', 'utf8');
const skull = decodeSkull(readFileSync(root + 'public/anatomy/skull.bin'));
const meshOpts = { ...DEFAULT_FACE_OPTIONS, head: { ...DEFAULT_HEAD, scalp: 'rigid' as const }, skull };
const sim = new FaceSim(obj, { h: 1 / 60, maxIters: 6, mesh: meshOpts, muscles: GENERIC_MUSCLES });
const rest = sim.mesh.rest.slice(0, 468 * 3);
const pivot = sim.mesh.jawPivot, mouthY = sim.mesh.mouthCenter[1];
const EVAL = ARKIT_IDS.filter((id) => id !== 152);
const ALL468 = Array.from({ length: 468 }, (_, i) => i);
const nb = landmarkNeighbours(sim.mesh.skinTris), mirror = mirrorMap(rest);
const basis = shapeBasis(rest, pivot, mouthY);
const VARIANTS = (process.env.VARIANTS ?? '').split(',').filter(Boolean);
const REGIONS: Record<string, number[]> = { lips: [61, 291, 0, 13, 40, 270, 14, 17, 91, 321], brows: [107, 336, 105, 334, 63, 293], eyes: [159, 386, 145, 374], cheeks: [230, 450] };

interface Det { w: number; h: number; scale: number; ms: number; lms: NormLandmark[] | null; shapes: Record<string, number>; matrix: number[] | null }
interface Cam { png: string; uvz: number[] }
interface Expr { frame: string; local: number[]; cams: Record<string, Cam> }
interface MF { tris: number[]; expr: Record<string, Expr> }

// ------------------------------------------------------------------ detection (cached)
const cachePath = '/tmp/mf/detections.json';
const cache: Record<string, Det> = existsSync(cachePath) ? JSON.parse(readFileSync(cachePath, 'utf8')) : {};
const sets = files.map((f) => ({ name: f.split('/').slice(-2, -1)[0], mf: JSON.parse(readFileSync(f, 'utf8')) as MF }));
const todo = sets.flatMap((s) => Object.values(s.mf.expr).flatMap((e) => Object.values(e.cams).map((c) => c.png))).filter((p) => !cache[p]);
if (todo.length) {
  const { chromium } = createRequire(import.meta.url)('playwright');
  const server = await createServer({ root, server: { port: 5199 }, logLevel: 'error' });
  await server.listen();
  const browser = await chromium.launch();
  const page = await browser.newPage();
  await page.goto('http://localhost:5199/bench/real/detect.html');
  await page.waitForFunction('window.ready === true', null, { timeout: 180000 });
  for (const p of todo) {
    const url = 'data:image/png;base64,' + readFileSync(p).toString('base64');
    cache[p] = await page.evaluate(([u, m]: [string, number]) => (window as any).detect(u, m), [url, 1280] as [string, number]);
    console.log('detected', p, cache[p].lms ? 'ok' : 'NO FACE', cache[p].ms.toFixed(0), 'ms');
  }
  writeFileSync(cachePath, JSON.stringify(cache));
  await browser.close();
  await server.close();
}

// ------------------------------------------------------------------ ground truth
/** barycentric hit of pixel (u, v) on the nearest visible triangle */
function rayHit(uvz: number[], tris: number[], u: number, v: number): { t: number; b: [number, number, number] } | undefined {
  let best: { t: number; b: [number, number, number] } | undefined, bz = Infinity;
  for (let t = 0; t < tris.length; t += 3) {
    const [a, b, c] = [tris[t], tris[t + 1], tris[t + 2]];
    const ax = uvz[a * 3], ay = uvz[a * 3 + 1], bx = uvz[b * 3], by = uvz[b * 3 + 1], cx = uvz[c * 3], cy = uvz[c * 3 + 1];
    const d = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy);
    if (Math.abs(d) < 1e-9) continue;
    const l1 = ((by - cy) * (u - cx) + (cx - bx) * (v - cy)) / d, l2 = ((cy - ay) * (u - cx) + (ax - cx) * (v - cy)) / d, l3 = 1 - l1 - l2;
    if (l1 < 0 || l2 < 0 || l3 < 0) continue;
    const z = l1 * uvz[a * 3 + 2] + l2 * uvz[b * 3 + 2] + l3 * uvz[c * 3 + 2];
    if (z < bz) { bz = z; best = { t, b: [l1, l2, l3] }; }
  }
  return best;
}
const at = (local: number[], tris: number[], h: { t: number; b: number[] }) => [0, 1, 2].map((c) => h.b.reduce((s, w, k) => s + w * local[tris[h.t + k] * 3 + c], 0) * 1e-3);

// ------------------------------------------------------------------ simulation stage
function simulate(p: Pose): Float64Array {
  sim.reset();
  sim.setPose(NEUTRAL);
  sim.step();
  for (let f = 1; f <= 60; f++) {
    sim.setPose(lerpPose(NEUTRAL, p, minJerk(Math.min(1, f / 20))));
    sim.step();
  }
  return sim.x.slice(0, 468 * 3);
}
const neutralSkin = simulate(NEUTRAL);

const rmsOver = (pred: (id: number) => number[], tru: (id: number) => number[], ids: number[]) =>
  Math.sqrt(ids.reduce((s, id) => { const p = pred(id), t = tru(id); return s + (p[0] - t[0]) ** 2 + (p[1] - t[1]) ** 2 + (p[2] - t[2]) ** 2; }, 0) / ids.length) * 1e3;
/** predicted skin displacement of a pose at id (jaw carry + offset) */
function poseDisp(p: Pose, id: number): number[] {
  const c = carrierOf(rest, id, p.jaw, pivot, mouthY);
  const d = p.landmarks[id] ?? [0, 0, 0];
  return [c[0] + d[0] - rest[id * 3], c[1] + d[1] - rest[id * 3 + 1], c[2] + d[2] - rest[id * 3 + 2]];
}

interface Row { set: string; expr: string; cam: string; trueRms: number; jawTrue: number; m: Record<string, { rms: number; jaw: number; regions: Record<string, number>; simRms?: number; simBasis?: number }> }
const rows: Row[] = [];
type SE = { all: number; xy: number; z: number };
const shapeRows: { set: string; cam: string; generic: SE; fitted: Record<string, SE>; scale: number; ref: string }[] = [];
const deg = 180 / Math.PI;

for (const { name, mf } of sets) {
  const neutralKey = Object.keys(mf.expr).find((k) => k.startsWith('E001'))!;
  const N = mf.expr[neutralKey];
  for (const cam of Object.keys(N.cams)) {
    const dn = cache[N.cams[cam].png];
    if (!dn.lms) { console.log('no face on neutral', name, cam); continue; }
    // correspondence on this camera's neutral photo
    const hits = ALL468.map((id) => rayHit(N.cams[cam].uvz, mf.tris, (dn.lms![id].x * dn.w) / dn.scale, (dn.lms![id].y * dn.h) / dn.scale));
    const ok = ALL468.filter((id) => hits[id]);
    // neutral truth points (head frame, m) -> sim frame similarity
    const tn = new Float64Array(468 * 3);
    for (const id of ok) tn.set(at(N.local, mf.tris, hits[id]!), id * 3);
    const S = fitSimilarity(tn, rest, ok);
    const toSim = (v: number[]) => { const R = S.R; return [0, 1, 2].map((r) => S.s * (R[r * 3] * v[0] + R[r * 3 + 1] * v[1] + R[r * 3 + 2] * v[2])); };
    const neutralFit = alignDetection(dn.lms, dn.w, dn.h, rest);

    // ---- identity: generic vs fitted head shape against the person's measured neutral (sim frame, generic size).
    // Truth correspondence comes from the OTHER camera's detection when there is one, so the
    // fitted shape is not scored against points defined by its own detection (that would make
    // its image-plane error zero by construction).
    const other = Object.keys(N.cams).find((c) => c !== cam && cache[N.cams[c].png].lms);
    const dref = other ? cache[N.cams[other].png] : dn;
    const hitsRef = other ? ALL468.map((id) => rayHit(N.cams[other].uvz, mf.tris, (dref.lms![id].x * dref.w) / dref.scale, (dref.lms![id].y * dref.h) / dref.scale)) : hits;
    const okRef = ALL468.filter((id) => hitsRef[id]);
    const tr = new Float64Array(468 * 3);
    for (const id of okRef) tr.set(at(N.local, mf.tris, hitsRef[id]!), id * 3);
    const truthN = applySimilarity(fitSimilarity(tr, rest, okRef), tr);
    const shapeErr = (pts: ArrayLike<number>) => {
      // re-align (similarity, all points) so only shape differences count; split image plane (x, y) / depth (z)
      const Sx = fitSimilarity(pts, truthN, okRef), q = applySimilarity(Sx, pts);
      let xy = 0, z = 0;
      for (const id of okRef) { xy += (q[id * 3] - truthN[id * 3]) ** 2 + (q[id * 3 + 1] - truthN[id * 3 + 1]) ** 2; z += (q[id * 3 + 2] - truthN[id * 3 + 2]) ** 2; }
      return { all: Math.sqrt((xy + z) / okRef.length) * 1e3, xy: Math.sqrt(xy / okRef.length) * 1e3, z: Math.sqrt(z / okRef.length) * 1e3 };
    };
    const fitted: Record<string, { all: number; xy: number; z: number }> = {};
    for (const [label, o] of Object.entries({ 'symmetric, smooth 2': {}, 'asymmetric, smooth 2': { symmetric: false }, 'symmetric, no smoothing': { smooth: 0 }, 'raw detection (no warp)': null })) {
      if (!o) { fitted[label] = shapeErr(neutralFit.aligned); continue; }
      const off = shapeOffsets(neutralFit.aligned, rest, nb, o, mirror);
      const W = fitShapeWarp(rest, off);
      fitted[label] = shapeErr(warpPoints(W, Float64Array.from(rest)));
    }
    shapeRows.push({ set: name, cam, generic: shapeErr(rest), fitted, scale: S.s, ref: other ?? cam });

    for (const [ek, E] of Object.entries(mf.expr)) {
      if (ek === neutralKey || !E.cams[cam]) continue;
      const de = cache[E.cams[cam].png];
      if (!de.lms) { console.log('no face', ek, cam); continue; }
      // expression points re-aligned to the neutral on the same bony landmarks the methods use
      // (rigid, no scale), so residual head-pose drift in the tracking is not counted as expression
      const te = new Float64Array(468 * 3);
      for (const id of ok) te.set(at(E.local, mf.tris, hits[id]!), id * 3);
      const rig = fitSimilarity(te, tn, RIGID_IDS.filter((i) => hits[i]));
      rig.s = 1;
      const tea = applySimilarity(rig, te);
      const tru = new Map<number, number[]>();
      for (const id of ok) tru.set(id, toSim([tea[id * 3] - tn[id * 3], tea[id * 3 + 1] - tn[id * 3 + 1], tea[id * 3 + 2] - tn[id * 3 + 2]]));
      const ids = EVAL.filter((id) => tru.has(id));
      const T = (id: number) => tru.get(id)!;
      const truePos = Float64Array.from(rest);
      for (const [id, d] of tru) for (let c = 0; c < 3; c++) truePos[id * 3 + c] += d[c];
      const jawTrue = Math.max(0, fitJaw(rest, truePos, pivot));
      const fit = alignDetection(de.lms, de.w, de.h, rest);
      const preds: Record<string, Pose> = {
        'A landmarks x1.5 (app)': photoToPose(fit, rest, pivot, mouthY, { neutral: neutralFit.aligned, gain: 1.5, ids: EVAL }),
        'A landmarks x1.0': photoToPose(fit, rest, pivot, mouthY, { neutral: neutralFit.aligned, gain: 1.0, ids: EVAL }),
        'B scores - neutral scores': blendshapePose(scoresToWeights(de.shapes, dn.shapes), EVAL),
        'B0 raw scores': blendshapePose(scoresToWeights(de.shapes), EVAL),
        'B swapped sides (check)': blendshapePose(scoresToWeights(de.shapes, dn.shapes, 1, true), EVAL),
      };
      const u = new Float64Array(468 * 3);
      for (let i = 0; i < u.length; i++) u[i] = fit.aligned[i] - neutralFit.aligned[i];
      const prior = scoresToWeights(de.shapes, dn.shapes);
      const wC = fitWeights(basis, u, prior);
      preds['C fit to landmarks + score prior'] = fittedPose(wC, EVAL);
      const wB = scoresToWeights(de.shapes, dn.shapes);
      // the muscle conversion used for the simulation stage: per-landmark gains (A, and B/C "gains") or the fitted muscle basis
      const musc: Record<string, () => Pose> = {
        'B scores - neutral scores': () => arkitMusclePose(wB, preds['B scores - neutral scores'].jaw, LAB_LANDMARKS),
        'C fit to landmarks + score prior': () => arkitMusclePose(wC, preds['C fit to landmarks + score prior'].jaw, LAB_LANDMARKS),
      };
      preds['C landmarks only'] = fittedPose(fitWeights(basis, u, {}, { alpha: 0 }), EVAL);
      for (const v of VARIANTS) {
        const [a, dw, g] = v.split(':').map(Number);
        preds[`C a${a} z${dw} g${g}`] = fittedPose(fitWeights(basis, u, prior, { alpha: a, depthWeight: dw, gain: g }), EVAL);
      }
      const zero = (id: number) => [0, 0, 0];
      const row: Row = { set: name, expr: ek, cam, trueRms: rmsOver(zero, T, ids), jawTrue: jawTrue * deg, m: {} };
      for (const [k, p] of Object.entries(preds)) {
        const regions: Record<string, number> = {};
        for (const [r, rid] of Object.entries(REGIONS)) { const ii = rid.filter((i) => tru.has(i)); regions[r] = rmsOver((id) => poseDisp(p, id), T, ii); }
        row.m[k] = { rms: rmsOver((id) => poseDisp(p, id), T, ids), jaw: p.jaw * deg - jawTrue * deg, regions };
        if (SIMULATE && !k.startsWith('A landmarks x1.0') && !k.startsWith('C a') && !k.startsWith('C landmarks only') && !k.startsWith('B0') && !k.startsWith('B swapped')) {
          const x = simulate(applyGains(p));
          row.m[k].simRms = rmsOver((id) => [0, 1, 2].map((c) => x[id * 3 + c] - neutralSkin[id * 3 + c]), T, ids);
          if (musc[k]) {
            const y = simulate(musc[k]());
            row.m[k].simBasis = rmsOver((id) => [0, 1, 2].map((c) => y[id * 3 + c] - neutralSkin[id * 3 + c]), T, ids);
          }
        }
      }
      rows.push(row);
      console.log(name, cam, ek.padEnd(36), 'true', row.trueRms.toFixed(2), Object.entries(row.m).map(([k, v]) => `${k.split(' ')[0]} ${v.rms.toFixed(2)}${v.simRms !== undefined ? '/' + v.simRms.toFixed(2) : ''}${v.simBasis !== undefined ? '/' + v.simBasis.toFixed(2) : ''}`).join('  '));
    }
  }
}

// ------------------------------------------------------------------ report
const methods = Object.keys(rows[0].m);
const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;
const f2 = (v: number) => v.toFixed(2);
const expl = (k: string, sim: false | 'gains' | 'basis' = false) => 1 - rows.reduce((a, r) => a + (sim === 'gains' ? r.m[k].simRms! : sim === 'basis' ? r.m[k].simBasis! : r.m[k].rms) ** 2, 0) / rows.reduce((a, r) => a + r.trueRms ** 2, 0);
const avgSE = (v: SE[]): SE => ({ all: mean(v.map((e) => e.all)), xy: mean(v.map((e) => e.xy)), z: mean(v.map((e) => e.z)) });
let md = `# Webcam -> pose on real faces (Multiface)\n\nGenerated by bench/real-faces.ts on ${new Date().toISOString().slice(0, 10)}. ${rows.length} expression photos (${sets.map((s) => s.name).join(', ')}; cameras ${[...new Set(rows.map((r) => r.cam))].join(', ')}). Errors in mm at generic face size over ${EVAL.length} lab landmarks (lips, brows, eyelids, cheeks). "do nothing" = RMS true motion. Simulated = skin after simulating the pose (app muscle conversion, 1 s).\n\n`;
md += `## Summary\n\nTarget error = mean over photos of the RMS error; explained = 1 - sum(error^2) / sum(true^2) over all photos (share of the true motion recovered; 0 = no better than doing nothing, negative = worse). Simulated: skin after simulating the pose with the per-landmark gain conversion (app's fallback for untabled poses) or with the fitted ARKit muscle basis.\n\n| method | target error (mm) | explained | jaw error (deg, mean abs) | simulated, gains: error (mm) / explained | simulated, muscle basis: error (mm) / explained |\n|---|---|---|---|---|---|\n`;
md += `| do nothing | ${f2(mean(rows.map((r) => r.trueRms)))} | 0.00 | ${f2(mean(rows.map((r) => r.jawTrue)))} | - | - |\n`;
for (const k of methods) { const hs = rows[0].m[k].simRms !== undefined, hb = rows[0].m[k].simBasis !== undefined; md += `| ${k} | ${f2(mean(rows.map((r) => r.m[k].rms)))} | ${f2(expl(k))} | ${f2(mean(rows.map((r) => Math.abs(r.m[k].jaw))))} | ${hs ? f2(mean(rows.map((r) => r.m[k].simRms!))) + ' / ' + f2(expl(k, 'gains')) : '-'} | ${hb ? f2(mean(rows.map((r) => r.m[k].simBasis!))) + ' / ' + f2(expl(k, 'basis')) : '-'} |\n`; }
md += `\n## Per person (explained share of the true motion: target / simulated with the muscle basis or, for A, the gains)\n\nPerson ${sets[0].name} was used to choose the fit settings (alpha); the others are held out.\n\n| method | ${sets.map((x) => x.name + ' (' + rows.filter((r) => r.set === x.name).length + ' photos)').join(' | ')} |\n|---|${sets.map(() => '---').join('|')}|\n`;
for (const k of methods) md += `| ${k} | ${sets.map((x) => { const rr = rows.filter((r) => r.set === x.name); const tt = rr.reduce((a, r) => a + r.trueRms ** 2, 0); const e = (f: (r: Row) => number | undefined) => (rr.every((r) => f(r) !== undefined) ? f2(1 - rr.reduce((a, r) => a + f(r)! ** 2, 0) / tt) : '-'); return `${e((r) => r.m[k].rms)} / ${e((r) => r.m[k].simBasis ?? r.m[k].simRms)}`; }).join(' | ')} |\n`;
md += `\n## By region (target error, mm)\n\n| method | ${Object.keys(REGIONS).join(' | ')} |\n|---|${Object.keys(REGIONS).map(() => '---').join('|')}|\n`;
md += `| do nothing | ${Object.keys(REGIONS).map(() => '').join(' | ')} |\n`;
for (const k of methods) md += `| ${k} | ${Object.keys(REGIONS).map((r) => f2(mean(rows.map((x) => x.m[k].regions[r])))).join(' | ')} |\n`;
md += `\n## Per photo (target error / simulated error, mm)\n\n| set | camera | expression | true motion | jaw true (deg) | ${methods.join(' | ')} |\n|---|---|---|---|---|${methods.map(() => '---').join('|')}|\n`;
for (const r of rows) md += `| ${r.set} | ${r.cam} | ${r.expr} | ${f2(r.trueRms)} | ${r.jawTrue.toFixed(1)} | ${methods.map((k) => f2(r.m[k].rms) + (r.m[k].simRms !== undefined ? ' / ' + f2(r.m[k].simRms!) : '')).join(' | ')} |\n`;
const se = (e: SE) => `${f2(e.all)} (${f2(e.xy)} / ${f2(e.z)})`;
md += `\n## Head shape (identity) error vs the measured neutral\n\nRMS over the 468 landmark points after a similarity re-alignment, mm at generic size: total (image plane x,y / depth z). Truth points from the other camera's detection.\n\n| set | camera | truth from | person/generic scale | generic head | ${Object.keys(shapeRows[0].fitted).join(' | ')} |\n|---|---|---|---|---|${Object.keys(shapeRows[0].fitted).map(() => '---').join('|')}|\n`;
for (const s of shapeRows) md += `| ${s.set} | ${s.cam} | ${s.ref} | ${f2(1 / s.scale)} | ${se(s.generic)} | ${Object.values(s.fitted).map(se).join(' | ')} |\n`;
md += `| mean | | | | ${se(avgSE(shapeRows.map((s) => s.generic)))} | ${Object.keys(shapeRows[0].fitted).map((k) => se(avgSE(shapeRows.map((s) => s.fitted[k])))).join(' | ')} |\n`;
writeFileSync(root + 'bench/results/real-faces.md', md);
writeFileSync(root + 'bench/results/real-faces.json', JSON.stringify({ rows, shapeRows }, null, 1));
console.log(md);
process.exit(0);
