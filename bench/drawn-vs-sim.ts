// Drawn (embedded, displacement-smoothed) skin vs simulated skin at the 709 skin nodes, and the cost of drawing (decision log 33).
// Run: npx tsx bench/drawn-vs-sim.ts
import { readFileSync } from 'node:fs';
import { FaceSim, lerpPose, minJerk, NEUTRAL } from '../src/sim/faceSim';
import { DEFAULT_FACE_OPTIONS, DEFAULT_HEAD } from '../src/sim/faceMesh';
import { decodeSkull } from '../src/sim/skull';
import { GENERIC_MUSCLES } from '../src/sim/anatomy';
import { LAB_POSES, labPose } from '../src/sim/labPoses';
import { DEFAULT_VISEMES } from '../src/sim/visemes';
import { layerSurfaces, renderMeshes } from '../src/sim/layers';
import { deformEmbedded, smoothDisplacement } from '../src/sim/embed';
const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
const skull = decodeSkull(readFileSync(new URL('../public/anatomy/skull.bin', import.meta.url)));
const sim = new FaceSim(obj, { h: 1 / 60, maxIters: 6, mesh: { ...DEFAULT_FACE_OPTIONS, head: { ...DEFAULT_HEAD, scalp: 'rigid' }, skull }, muscles: GENERIC_MUSCLES });
const m = sim.mesh, R = m.rest, S = m.nSurf; const sideOf = (id: number) => Math.sign(R[id * 3]) || 1;
const render = renderMeshes(m, sim.model, layerSurfaces(m, sim.model.fiber)); const RS = render.skin;
// map each sim skin node to the nearest drawn rest vertex
const near: number[] = [];
for (let i = 0; i < S; i++) { let b = 1e9, bi = -1; for (let v = 0; v < RS.rest.length / 3; v++) { const d = (RS.rest[v*3]-R[i*3])**2+(RS.rest[v*3+1]-R[i*3+1])**2+(RS.rest[v*3+2]-R[i*3+2])**2; if (d < b) { b = d; bi = v; } } near.push(bi); }
const out = new Float32Array(RS.rest.length);
for (const name of ['Phoneme AA', 'AU 6+12+25ii', 'Phoneme EH']) {
  const lp = LAB_POSES.find((p) => p.name === name)!; const pose = labPose(lp, DEFAULT_VISEMES, sideOf);
  sim.reset(); sim.setPose(NEUTRAL); sim.step();
  for (let f = 1; f <= 60; f++) { sim.setPose(lerpPose(NEUTRAL, pose, minJerk(Math.min(1, f / 20)))); sim.step(); }
  const dev = (o: Float32Array) => { const a: number[] = []; for (let i = 0; i < S; i++) { const v = near[i]; const du = [0,1,2].map((c) => (o[v*3+c]-RS.rest[v*3+c]) - (sim.x[i*3+c]-R[i*3+c])); a.push(Math.hypot(...du)*1e3); } a.sort((p,q)=>p-q); return { p50: +a[Math.floor(a.length/2)].toFixed(3), p95: +a[Math.floor(a.length*0.95)].toFixed(2), max: +a[a.length-1].toFixed(2) }; };
  deformEmbedded(RS.emb, sim.x, out); const e = dev(out); smoothDisplacement(RS.smooth, out); const s = dev(out);
  let t = performance.now(); for (let k = 0; k < 50; k++) { deformEmbedded(RS.emb, sim.x, out); } const te = (performance.now() - t) / 50;
  t = performance.now(); for (let k = 0; k < 50; k++) { smoothDisplacement(RS.smooth, out); } const ts = (performance.now() - t) / 50;
  console.log(JSON.stringify({ name, embeddingOnly: e, withSmoothing: s, embedMs: +te.toFixed(2), smoothMs: +ts.toFixed(2) }));
}
