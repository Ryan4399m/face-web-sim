// What every muscle does to the skin landmarks, for muscleDrive.ts (decision log 51). Two steps:
//   STEP=relaxed: stress-free shape with the lips together = the spring-driven face at rest without gravity, tets that
//                 came out nearly flat blended back towards the mesh as built.
//   STEP=map SHARD=k (0..3): for one jaw angle, passive skin displacement and displacement per unit activation (secant at 0.4,
//                 0.25 s ramp + 0.5 s hold, low viscosity so that it settles in that time), right side and midline muscles; left = mirror image.
//                 ROUND=1: the same again around rounded lips (both peripheral orbicularis parts at 0.5; decision log 56).
//   STEP=write: put the parts together into src/sim/muscleMap.data.ts.
//   PUCKER=1 with every step: the face whose lips can pout, into puckerMap.data.ts (decision log 57).
//   IT=12: more solver steps per frame. Around rounded lips a measurement can go wrong when the lips slide past each other; a sign of it is a
//   forehead muscle that moves the lips by millimetres. Check that before using a new puckerMap (decision log 61).
// Run: STEP=relaxed npx tsx tools/muscle-map.ts; for k in 0 1 2 3: STEP=map SHARD=$k [ROUND=1] npx tsx tools/muscle-map.ts; STEP=write npx tsx tools/muscle-map.ts
import { readFileSync, writeFileSync } from 'node:fs';
import { FaceSim, lerpPose, minJerk, NEUTRAL, type Pose } from '../src/sim/faceSim';
import { DEFAULT_FACE_OPTIONS, DEFAULT_HEAD } from '../src/sim/faceMesh';
import { decodeSkull } from '../src/sim/skull';
import { GENERIC_MUSCLES } from '../src/sim/anatomy';
import { CONTROL_LANDMARKS } from '../src/sim/landmarks';
import { LAB_LANDMARKS } from '../src/sim/labPoses';
import { DEFAULT_VISEMES, visemePose } from '../src/sim/visemes';
import { MUSCLE_ONLY, MUSCLE_ONLY_PUCKER, ROUNDING_MUSCLES } from '../src/sim/muscleDrive';

const JAW = [0, 6, 13, 22], A = 0.4, ROUND = +(process.env.ROUND ?? 0), LEVEL = 0.5, PUCKER = !!process.env.PUCKER, OUT = process.env.OUT ?? (PUCKER ? '/tmp/pucker-map' : '/tmp/muscle-map');
const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
const skull = decodeSkull(readFileSync(new URL('../public/anatomy/skull.bin', import.meta.url)));
const make = (o: object, teeth = false) => { const s = new FaceSim(obj, { h: 1 / 60, maxIters: 6, mesh: { ...DEFAULT_FACE_OPTIONS, head: { ...DEFAULT_HEAD, scalp: 'rigid' }, skull }, teethSetback: 0.006, ...o }); s.setTeeth(teeth); return s; };
const step = process.env.STEP;

if (step === 'relaxed') {
  const s = make({ muscles: GENERIC_MUSCLES, gravity: [0, 0, 0] }), r = s.mesh.rest, T = s.mesh.tets;
  const p = visemePose(DEFAULT_VISEMES[0], (id) => Math.sign(r[id * 3]) || 1);
  s.setPose(NEUTRAL);
  for (let f = 1; f <= 90; f++) { s.setPose(lerpPose(NEUTRAL, p, minJerk(Math.min(1, f / 30)))); s.step(); }
  const vol = (x: ArrayLike<number>, e: number) => {
    const i = T[e * 4] * 3, d = [1, 2, 3].map((q) => [0, 1, 2].map((c) => x[T[e * 4 + q] * 3 + c] - x[i + c]));
    return d[0][0] * (d[1][1] * d[2][2] - d[1][2] * d[2][1]) - d[0][1] * (d[1][0] * d[2][2] - d[1][2] * d[2][0]) + d[0][2] * (d[1][0] * d[2][1] - d[1][1] * d[2][0]);
  };
  const x = s.x.slice();
  for (let it = 0; it < 60; it++) {
    const nodes = new Set<number>();
    for (let e = 0; e < T.length / 4; e++) if (vol(x, e) < 0.15 * vol(r, e)) for (let q = 0; q < 4; q++) nodes.add(T[e * 4 + q]);
    if (!nodes.size) break;
    if (it === 59) throw new Error('flat tets left');
    for (const i of nodes) for (let c = 0; c < 3; c++) x[i * 3 + c] = 0.8 * x[i * 3 + c] + 0.2 * r[i * 3 + c];
  }
  const d: number[] = [];
  for (let i = 0; i < s.mesh.nNodes; i++) {
    const o = [0, 1, 2].map((c) => Math.round((x[i * 3 + c] - r[i * 3 + c]) * 1e6));
    if (Math.hypot(...o) >= 10) d.push(i, ...o);
  }
  writeFileSync(`${OUT}-relaxed.json`, JSON.stringify({ nNodes: s.mesh.nNodes, d }));
  console.log(d.length / 4, 'nodes moved; lip gap', ((x[13 * 3 + 1] - x[14 * 3 + 1]) * 1e3).toFixed(2), 'mm, was', ((r[13 * 3 + 1] - r[14 * 3 + 1]) * 1e3).toFixed(2));
} else if (step === 'map') {
  const k = +(process.env.SHARD ?? 0), jaw = (JAW[k] * Math.PI) / 180;
  const s = make({ ...(process.env.IT ? { maxIters: +process.env.IT } : {}), ...(PUCKER ? MUSCLE_ONLY_PUCKER : MUSCLE_ONLY), viscosity: 0.03, relaxed: JSON.parse(readFileSync(`${OUT}-relaxed.json`, 'utf8')) }, true), r = s.mesh.rest, tmp = new Float64Array(3);
  const ids = [...new Set([...LAB_LANDMARKS, ...CONTROL_LANDMARKS.map((c) => c.id)])];
  const mirror = ids.map((id) => { let b = 0, bd = Infinity; ids.forEach((q, j) => { const d = Math.hypot(r[q * 3] + r[id * 3], r[q * 3 + 1] - r[id * 3 + 1], r[q * 3 + 2] - r[id * 3 + 2]); if (d < bd) { bd = d; b = j; } }); if (bd > 1e-3) throw new Error(`no mirror for ${id}`); return b; });
  const run = (muscles: Record<string, number>) => {
    const p: Pose = { jaw, landmarks: {}, muscles };
    s.reset(); s.setPose(NEUTRAL); s.step();
    for (let f = 1; f <= 45; f++) { s.setPose(lerpPose(NEUTRAL, p, minJerk(Math.min(1, f / 15)))); s.step(); }
    return ids.flatMap((id) => { s.carrier(id, jaw, tmp, 0); return [0, 1, 2].map((c) => (s.x[id * 3 + c] - tmp[c]) * 1e6); });
  };
  const flip = (v: number[]) => mirror.flatMap((j) => [-v[j * 3], v[j * 3 + 1], v[j * 3 + 2]]);
  const base: Record<string, number> = ROUND ? Object.fromEntries(ROUNDING_MUSCLES.map((m) => [m, LEVEL])) : {};
  const b0 = run(base), f0 = flip(b0), even = b0.map((v, i) => (v + f0[i]) / 2);
  const gain = new Map<string, number[]>();
  for (const m of s.muscleNames) {
    if (m.endsWith(' L')) continue;
    const g = run({ ...base, [m]: (base[m] ?? 0) + A }).map((v, i) => (v - b0[i]) / A), fl = flip(g);
    if (m.endsWith(' R')) { gain.set(m, g.map(Math.round)); gain.set(m.replace(/ R$/, ' L'), fl.map(Math.round)); }
    else gain.set(m, g.map((v, i) => Math.round((v + fl[i]) / 2)));
  }
  // straight line through the base: what it would say at zero activation
  const passive = even.map((v, i) => Math.round(v - Object.entries(base).reduce((a, [m, q]) => a + q * gain.get(m)![i], 0)));
  writeFileSync(`${OUT}-${ROUND ? 'round-' : ''}${k}.json`, JSON.stringify({ ids, muscles: s.muscleNames, passive, gain: s.muscleNames.map((m) => gain.get(m)) }));
} else if (step === 'write') {
  const read = (t: string) => JAW.map((_, k) => JSON.parse(readFileSync(`${OUT}-${t}${k}.json`, 'utf8'))), parts = read(''), round = read('round-');
  const map = { ids: parts[0].ids, jaw: JAW, muscles: parts[0].muscles, passive: parts.map((p) => p.passive), gain: parts.map((p) => p.gain), round: { level: LEVEL, passive: round.map((p) => p.passive), gain: round.map((p) => p.gain) } };
  if (PUCKER) writeFileSync(new URL('../src/sim/puckerMap.data.ts', import.meta.url), `// GENERATED by tools/muscle-map.ts (PUCKER=1). Do not edit by hand.
import type { MuscleMap } from './muscleDrive';
export const PUCKER_MAP: MuscleMap = ${JSON.stringify(map)};
`);
  else writeFileSync(new URL('../src/sim/muscleMap.data.ts', import.meta.url), `// GENERATED by tools/muscle-map.ts. Do not edit by hand.
import type { MuscleMap } from './muscleDrive';
/** stress-free shape: node, x, y, z offset (um), repeated */
export const RELAXED: { nNodes: number; d: number[] } = ${readFileSync(`${OUT}-relaxed.json`, 'utf8')};
export const MUSCLE_MAP: MuscleMap = ${JSON.stringify(map)};
`);
} else throw new Error('STEP=relaxed|map|write');
