// How much of a pose do the muscles make, and how much the landmark springs? (decision log 49)
// Run: npx tsx bench/who-moves.ts
// Every fitted pose is simulated from neutral (20-frame ramp + 40-frame hold, app settings) four times:
//   full      = jaw + landmark springs + muscle activations (what the app plays)
//   muscles   = jaw + activations, no landmark springs
//   springs   = jaw + landmark springs, activations 0
//   jaw       = jaw only
// share(v) = <d_v - d_jaw, d_full - d_jaw> / |d_full - d_jaw|^2 over the 468 MediaPipe skin nodes:
// 1 = the variant makes the whole non-jaw motion, 0 = none of it. The two shares need not add to 1 (nonlinear).
// left(v) = |d_v - d_full| / |d_full - d_jaw|, the part of the non-jaw motion missing or wrong.
import { readFileSync, writeFileSync } from 'node:fs';
import { FaceSim, lerpPose, minJerk, NEUTRAL, type Pose } from '../src/sim/faceSim';
import { DEFAULT_FACE_OPTIONS, DEFAULT_HEAD } from '../src/sim/faceMesh';
import { decodeSkull } from '../src/sim/skull';
import { GENERIC_MUSCLES } from '../src/sim/anatomy';
import { LAB_POSES, labSkinPose } from '../src/sim/labPoses';
import { DEFAULT_VISEMES, visemeSkinPose } from '../src/sim/visemes';
import { MEASURED_VISEMES } from '../src/sim/speech';
import { muscleTargets, poseSignature } from '../src/sim/muscleTargets';
import { FITTED } from '../src/sim/muscleTargets.data';

const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
const skull = decodeSkull(readFileSync(new URL('../public/anatomy/skull.bin', import.meta.url)));
const sim = new FaceSim(obj, { h: 1 / 60, maxIters: 6, mesh: { ...DEFAULT_FACE_OPTIONS, head: { ...DEFAULT_HEAD, scalp: 'rigid' }, skull }, muscles: GENERIC_MUSCLES, teethSetback: 0.006 });
sim.setTeeth(false);
const rest = sim.x.slice(), side = (id: number) => Math.sign(rest[id * 3]) || 1;
const run = (p: Pose) => {
  sim.reset(); sim.setPose(NEUTRAL); sim.step();
  for (let f = 1; f <= 60; f++) { sim.setPose(lerpPose({ ...NEUTRAL }, p, minJerk(Math.min(1, f / 20)))); sim.step(); }
  return Array.from(sim.x.slice(0, 468 * 3));
};
const seen = new Set<string>(), list: { group: string; name: string; p: Pose }[] = [];
const add = (group: string, name: string, p: Pose) => { const s = poseSignature(p); if (FITTED[s] && !seen.has(s)) { seen.add(s); list.push({ group, name, p: muscleTargets(p) }); } };
for (const v of MEASURED_VISEMES) add('speech', v.name, visemeSkinPose(v, side));
for (const v of DEFAULT_VISEMES) add('hand-set viseme', v.name, visemeSkinPose(v, side));
for (const l of LAB_POSES) add('lab', l.name, labSkinPose(l, DEFAULT_VISEMES, side));
const rows: any[] = [];
for (const { group, name, p } of list) {
  const full = run(p), jaw = run({ jaw: p.jaw, landmarks: {}, muscles: {} });
  const mus = run({ jaw: p.jaw, landmarks: {}, muscles: p.muscles }), spr = run({ ...p, muscles: {} });
  const D = full.map((v, i) => v - jaw[i]), n2 = D.reduce((s, v) => s + v * v, 0);
  const share = (x: number[]) => x.reduce((s, v, i) => s + (v - jaw[i]) * D[i], 0) / n2;
  const left = (x: number[]) => Math.sqrt(x.reduce((s, v, i) => s + (v - full[i]) ** 2, 0) / n2);
  const r = { group, name, rmsMm: +(Math.sqrt(n2 / 468) * 1e3).toFixed(2), muscleShare: +share(mus).toFixed(3), springShare: +share(spr).toFixed(3), muscleLeft: +left(mus).toFixed(3), springLeft: +left(spr).toFixed(3) };
  rows.push(r); console.log(JSON.stringify(r));
}
const med = (a: number[]) => { const s = [...a].sort((x, y) => x - y), k = s.length >> 1; return s.length % 2 ? s[k] : (s[k - 1] + s[k]) / 2; };
const summary: any = {};
for (const g of [...new Set(rows.map((r) => r.group)), 'all']) {
  const q = rows.filter((r) => g === 'all' || r.group === g);
  summary[g] = { n: q.length, ...Object.fromEntries(['rmsMm', 'muscleShare', 'springShare', 'muscleLeft', 'springLeft'].map((k) => [k, +med(q.map((r) => r[k])).toFixed(3)])) };
}
console.log(JSON.stringify(summary, null, 1));
writeFileSync(new URL('./results/who-moves.json', import.meta.url), JSON.stringify({ node: process.version, summary, rows }, null, 1));
