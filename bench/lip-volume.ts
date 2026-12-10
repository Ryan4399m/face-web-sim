// Lip volume and pose realism over the 25 lab poses (decision log section 26).
// Run: npx tsx bench/lip-volume.ts   (OUT=<name>; POISSON=<nu> overrides tissue and skin
// Poisson ratio; NOFIT=1 drives the skin offsets directly instead of the fitted tables)
//
// Each pose: 20-frame min-jerk ramp from neutral + 40 hold frames (60 Hz, 6 L-BFGS
// iterations per frame, app defaults). Lip tets = lipRegion.lipTets (ellipse 30 x 17 mm
// about the mouth). Measures per pose:
//   upperVol/lowerVol  total lip volume / rest volume
//   J                  per-tet volume ratio; ninv J < 0 (inside-out), nlow J < 0.5, nhigh J > 1.5
//   thick0/thick17     skin-to-deepest-layer thickness at the upper / lower lip (mm; rest 11.4 / 8.7)
//   skinErr            distance of the skin at each landmark from the pose's skin goal (mm)
import { readFileSync, writeFileSync } from 'node:fs';
import { FaceSim, lerpPose, minJerk, NEUTRAL, type Pose } from '../src/sim/faceSim';
import { DEFAULT_FACE_OPTIONS, DEFAULT_HEAD } from '../src/sim/faceMesh';
import { DEFAULT_MATERIAL } from '../src/sim/model';
import { decodeSkull } from '../src/sim/skull';
import { GENERIC_MUSCLES } from '../src/sim/anatomy';
import { LAB_POSES, labPose, labSkinPose } from '../src/sim/labPoses';
import { DEFAULT_VISEMES } from '../src/sim/visemes';
import { lipTets } from '../src/sim/lipRegion';

const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
const skull = decodeSkull(readFileSync(new URL('../public/anatomy/skull.bin', import.meta.url)));
const nu = process.env.POISSON ? +process.env.POISSON : undefined;
const sim = new FaceSim(obj, {
  h: 1 / 60, maxIters: 6, muscles: GENERIC_MUSCLES,
  mesh: { ...DEFAULT_FACE_OPTIONS, head: { ...DEFAULT_HEAD, scalp: 'rigid' }, skull },
  ...(nu !== undefined ? { material: { ...DEFAULT_MATERIAL, poisson: nu }, skinMaterial: { youngs: 50e3, poisson: nu, density: 1100 } } : {}),
});
const R = sim.mesh.rest, T = sim.mesh.tets, S = sim.mesh.nSurf;
const sideOf = (id: number) => Math.sign(R[id * 3]) || 1;
const { upper, lower } = lipTets(sim.mesh);
const vol = (X: ArrayLike<number>, e: number) => {
  const p = [0, 1, 2, 3].map((a) => T[e * 4 + a] * 3), d = (i: number, c: number) => X[p[i] + c] - X[p[0] + c];
  const [ax, ay, az, bx, by, bz, cx, cy, cz] = [d(1, 0), d(1, 1), d(1, 2), d(2, 0), d(2, 1), d(2, 2), d(3, 0), d(3, 1), d(3, 2)];
  return (ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx)) / 6;
};
const sum = (X: ArrayLike<number>, l: number[]) => l.reduce((s, e) => s + vol(X, e), 0);
const V0u = sum(R, upper), V0l = sum(R, lower);
const thick = (X: ArrayLike<number>, id: number) => { const d = (sim.mesh.layers * S + id) * 3; return Math.hypot(X[d] - X[id * 3], X[d + 1] - X[id * 3 + 1], X[d + 2] - X[id * 3 + 2]) * 1e3; };
const carrier = new Float64Array(3);
const rows: Record<string, number | string>[] = [];
const t0 = performance.now();
for (const lp of LAB_POSES) {
  const skin = labSkinPose(lp, DEFAULT_VISEMES, sideOf);
  const pose: Pose = process.env.NOFIT ? skin : labPose(lp, DEFAULT_VISEMES, sideOf);
  sim.reset(); sim.setPose(NEUTRAL); sim.step();
  for (let f = 1; f <= 60; f++) { sim.setPose(lerpPose(NEUTRAL, pose, minJerk(Math.min(1, f / 20)))); sim.step(); }
  const x = sim.x;
  let jmin = Infinity, jmax = 0, ninv = 0, nlow = 0, nhigh = 0;
  for (const e of [...upper, ...lower]) { const j = vol(x, e) / vol(R, e); jmin = Math.min(jmin, j); jmax = Math.max(jmax, j); if (j < 0) ninv++; else if (j < 0.5) nlow++; else if (j > 1.5) nhigh++; }
  let es = 0, em = 0, n = 0, ask = 0;
  for (const [k, d] of Object.entries(skin.landmarks)) {
    const id = +k; sim.carrier(id, skin.jaw, carrier, 0);
    const e = Math.hypot(x[id * 3] - carrier[0] - d[0], x[id * 3 + 1] - carrier[1] - d[1], x[id * 3 + 2] - carrier[2] - d[2]) * 1e3;
    es += e; em = Math.max(em, e); n++; ask = Math.max(ask, Math.hypot(...d) * 1e3);
  }
  let tgt = 0; for (const d of Object.values(pose.landmarks)) tgt = Math.max(tgt, Math.hypot(...d) * 1e3);
  const r = { pose: lp.name, upperVol: +(sum(x, upper) / V0u).toFixed(3), lowerVol: +(sum(x, lower) / V0l).toFixed(3), Jmin: +jmin.toFixed(2), Jmax: +jmax.toFixed(2), ninv, nlow, nhigh,
    thick0: +thick(x, 0).toFixed(1), thick17: +thick(x, 17).toFixed(1), skinErrMean: +(es / Math.max(1, n)).toFixed(2), skinErrMax: +em.toFixed(2), maxSkinGoalMm: +ask.toFixed(1), maxTargetMm: +tgt.toFixed(1) };
  rows.push(r);
  console.log(JSON.stringify(r));
}
const agg = (k: string, f: (a: number[]) => number) => +f(rows.map((r) => r[k] as number)).toFixed(3);
const mean = (a: number[]) => a.reduce((s, v) => s + v, 0) / a.length;
const summary = {
  poisson: nu ?? DEFAULT_MATERIAL.poisson, fitted: !process.env.NOFIT, lipTets: { upper: upper.length, lower: lower.length },
  ninvTotal: agg('ninv', (a) => a.reduce((s, v) => s + v, 0)), nlowTotal: agg('nlow', (a) => a.reduce((s, v) => s + v, 0)), nhighTotal: agg('nhigh', (a) => a.reduce((s, v) => s + v, 0)),
  volMin: Math.min(agg('upperVol', (a) => Math.min(...a)), agg('lowerVol', (a) => Math.min(...a))), volMax: Math.max(agg('upperVol', (a) => Math.max(...a)), agg('lowerVol', (a) => Math.max(...a))),
  Jmin: agg('Jmin', (a) => Math.min(...a)), Jmax: agg('Jmax', (a) => Math.max(...a)), skinErrMean: agg('skinErrMean', mean), skinErrMax: agg('skinErrMax', (a) => Math.max(...a)),
  minutes: +((performance.now() - t0) / 60e3).toFixed(1),
};
console.log(JSON.stringify(summary));
if (process.env.OUT) writeFileSync(new URL(`results/lip-volume-${process.env.OUT}.json`, import.meta.url), JSON.stringify({ summary, rows }, null, 1));
