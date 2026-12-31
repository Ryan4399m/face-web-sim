// Can the muscles make the speech and lab poses with NO landmark springs? (decision log 49)
// Run: SHARD=i/4 npx tsx bench/muscles-only.ts   (writes /tmp/muscles-only-<i>.json); MERGE=1 merges the four.
// Target per pose = the app's full pose (jaw + springs + activations) minus the jaw-only pose, 468 skin nodes.
// Activations in [0, 1] of all 31 muscles are refitted WITHOUT springs: bounded least squares on a linear basis
// (each muscle at 0.3, jaw 0), then up to 3 corrections with the same basis on the simulated residual, best kept.
// relErr = |sim - target| / |target| (1 = no better than jaw only); share = projection of sim on target;
// lipErr = mean error at the 14 lip landmarks (mm), lipJaw = the same with the jaw alone.
// A linear basis and few corrections make this a lower bound on what the muscles can do.
import { readFileSync, writeFileSync } from 'node:fs';
import { FaceSim, lerpPose, minJerk, NEUTRAL, type Pose } from '../src/sim/faceSim';
import { DEFAULT_FACE_OPTIONS, DEFAULT_HEAD } from '../src/sim/faceMesh';
import { decodeSkull } from '../src/sim/skull';
import { GENERIC_MUSCLES } from '../src/sim/anatomy';
import { LAB_POSES, labSkinPose } from '../src/sim/labPoses';
import { DEFAULT_VISEMES, LIP_LANDMARKS, visemeSkinPose } from '../src/sim/visemes';
import { MEASURED_VISEMES } from '../src/sim/speech';
import { muscleTargets, poseSignature } from '../src/sim/muscleTargets';
import { FITTED } from '../src/sim/muscleTargets.data';
const med = (a: number[]) => { const s = [...a].sort((x, y) => x - y), k = s.length >> 1; return s.length % 2 ? s[k] : (s[k - 1] + s[k]) / 2; };
if (process.env.MERGE) {
  const rows = [0, 1, 2, 3].flatMap((i) => JSON.parse(readFileSync(`/tmp/muscles-only-${i}.json`, 'utf8')));
  const summary: any = {};
  for (const g of ['speech', 'lab']) { const q = rows.filter((r: any) => r.group === g); summary[g] = { n: q.length, ...Object.fromEntries(['relErr', 'share', 'cos', 'lipErr', 'lipJaw', 'before'].map((k) => [k, +med(q.map((r: any) => r[k])).toFixed(3)])) }; }
  console.log(JSON.stringify(summary, null, 1));
  writeFileSync(new URL('./results/muscles-only.json', import.meta.url), JSON.stringify({ node: process.version, summary, rows }, null, 1));
  process.exit(0);
}
const [si, sn] = (process.env.SHARD ?? '0/1').split('/').map(Number);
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
const names = sim.muscleNames, A0 = 0.3;
const base = run({ jaw: 0, landmarks: {}, muscles: {} });
const J = names.map((n) => run({ jaw: 0, landmarks: {}, muscles: { [n]: A0 } }).map((v, i) => (v - base[i]) / A0));
const JtJ = J.map((a) => J.map((b) => a.reduce((s, v, k) => s + v * b[k], 0)));
const ridge = 1e-2 * JtJ.reduce((s, r, i) => s + r[i], 0) / J.length;
for (let i = 0; i < J.length; i++) JtJ[i][i] += ridge;
const step = (r: number[], a: number[]) => { // min |J(a+d) - J a - r|, 0 <= a+d <= 1, coordinate descent
  const g = J.map((c) => c.reduce((s, v, k) => s + v * r[k], 0)), d = new Array(J.length).fill(0);
  for (let it = 0; it < 3000; it++) for (let i = 0; i < d.length; i++) { let q = -g[i]; for (let k = 0; k < d.length; k++) q += JtJ[i][k] * d[k]; d[i] = Math.min(1 - a[i], Math.max(-a[i], d[i] - q / JtJ[i][i])); }
  return a.map((v, i) => v + d[i]);
};
const seen = new Set<string>(), list: { group: string; name: string; p: Pose }[] = [];
const add = (group: string, name: string, p: Pose) => { const s = poseSignature(p); if (FITTED[s] && !seen.has(s)) { seen.add(s); list.push({ group, name, p: muscleTargets(p) }); } };
for (const v of MEASURED_VISEMES) add('speech', v.name, visemeSkinPose(v, side));
for (const l of LAB_POSES) add('lab', l.name, labSkinPose(l, DEFAULT_VISEMES, side));
const rows: any[] = [];
list.forEach(({ group, name, p }, idx) => {
  if (idx % sn !== si) return;
  const full = run(p), jaw = run({ jaw: p.jaw, landmarks: {}, muscles: {} }), D = full.map((v, i) => v - jaw[i]);
  const nD = Math.sqrt(D.reduce((s, v) => s + v * v, 0));
  const lip = (x: number[]) => LIP_LANDMARKS.reduce((s, id) => s + Math.hypot(...[0, 1, 2].map((c) => x[id * 3 + c] - full[id * 3 + c])), 0) / LIP_LANDMARKS.length * 1e3;
  const rel = (x: number[]) => Math.sqrt(x.reduce((s, v, i) => s + (v - full[i]) ** 2, 0)) / nD;
  const before = rel(run({ jaw: p.jaw, landmarks: {}, muscles: p.muscles }));
  let a = names.map(() => 0), x = jaw, best = { e: 1, x: jaw, a };
  for (let it = 0; it < 4; it++) { a = step(full.map((v, i) => v - x[i]), a); x = run({ jaw: p.jaw, landmarks: {}, muscles: Object.fromEntries(names.map((n, i) => [n, a[i]])) }); const e = rel(x); if (e < best.e) best = { e, x, a }; else break; }
  const d = best.x.map((v, i) => v - jaw[i]), dot = d.reduce((s, v, i) => s + v * D[i], 0), nd = Math.sqrt(d.reduce((s, v) => s + v * v, 0));
  const r = { group, name, relErr: +best.e.toFixed(3), before: +before.toFixed(3), share: +(dot / nD ** 2).toFixed(3), cos: +(dot / (nD * nd + 1e-30)).toFixed(3), lipErr: +lip(best.x).toFixed(2), lipJaw: +lip(jaw).toFixed(2), saturated: best.a.filter((v) => v > 0.99).length };
  rows.push(r); console.log(JSON.stringify(r));
});
writeFileSync(`/tmp/muscles-only-${si}.json`, JSON.stringify(rows));
