// Muscle realism and cost (decision log 38).
// Run: npx tsx bench/muscle-realism.ts            (MUSCLES=v1 old 2D regions | v2 anatomical, default v2)
//      PART=speed|express|all (default all)
//
// Speed: the app's simulator (full head, rigid scalp, skull, collisions on, teeth OFF as in the
// app, every generic muscle, h = 1/60 s, 6 iterations) on two 240-frame streams:
//   webcam  - a new lab-pose landmark target every frame (AU 12+25 <-> EH at 1 Hz plus noise),
//             same stream as bench/webcam-speed.ts;
//   muscles - muscle activations only, smile <-> frown preset at 1 Hz (no landmarks).
// Expressivity (how realistic the muscles are as actuators): what the muscles ALONE can do.
//   1. basis: each muscle instance at activation A0 = 0.6, 20-frame minimum-jerk ramp + 40-frame
//      hold from neutral, no landmarks, jaw 0; skin displacement at the 468 MediaPipe ids.
//   2. for each Face Cap ARKit shape at weight 0.6 (artist-made expressions, 464 ids; jaw-driven
//      jawOpen / mouthClose and air-driven cheekPuff left out), activations a in [0, 1] fitted by
//      bounded least squares on the linear (superposition) model.
//   3. the fitted activations are simulated for real (nonlinear, contact) and scored:
//      relErr = |s - P| / |P| over all ids (1 = no better than not moving, 0 = exact),
//      cos = cosine between simulated and target displacement fields.
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { FaceSim, lerpPose, minJerk, NEUTRAL, type Pose } from '../src/sim/faceSim';
import { DEFAULT_FACE_OPTIONS, DEFAULT_HEAD } from '../src/sim/faceMesh';
import { decodeSkull } from '../src/sim/skull';
import { GENERIC_MUSCLES, GENERIC_MUSCLES_V1 } from '../src/sim/anatomy';
import { LAB_POSES, labPose } from '../src/sim/labPoses';
import { DEFAULT_VISEMES } from '../src/sim/visemes';
import { ARKIT_SHAPES_FULL } from '../src/sim/arkitShapesFull.data';

const which = process.env.MUSCLES ?? 'v2';
const part = process.env.PART ?? 'all';
const defs = which === 'v1' ? GENERIC_MUSCLES_V1 : GENERIC_MUSCLES;
const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
const skull = decodeSkull(readFileSync(new URL('../public/anatomy/skull.bin', import.meta.url)));
const extra = process.env.SIMOPTS ? JSON.parse(process.env.SIMOPTS) : {};
const t0 = performance.now();
const sim = new FaceSim(obj, { h: 1 / 60, maxIters: 6, mesh: { ...DEFAULT_FACE_OPTIONS, head: { ...DEFAULT_HEAD, scalp: 'rigid' }, skull }, muscles: defs, teethSetback: 0.006, ...extra });
sim.setTeeth(false);
const buildMs = performance.now() - t0;
if (process.env.SIGMA_SCALE) for (let i = 0; i < sim.model.fiber!.sigma.length; i++) sim.model.fiber!.sigma[i] *= +process.env.SIGMA_SCALE;
const fb = sim.model.fiber!;
const names = sim.muscleNames;
let muscleTets = 0, slots = 0;
for (let e = 0; e < sim.model.nt; e++) { if (fb.muscle[e] >= 0) muscleTets++; }
slots = (fb as any).muscle2 ? Array.from((fb as any).muscle2 as Int16Array).filter((v) => v >= 0).length : 0;
const out: any = { muscles: which, instances: names.length, muscleTets, secondSlots: slots, buildMs: +buildMs.toFixed(0) };
console.log(JSON.stringify(out));

const both = (n: string, a: number) => Object.fromEntries(names.filter((q) => q.replace(/ [RL]$/, '') === n).map((q) => [q, a]));
if (part === 'all' || part === 'speed') {
  const side = (id: number) => Math.sign(sim.mesh.rest[id * 3]) || 1;
  const a = labPose(LAB_POSES.find((p) => p.name === 'AU 12+25')!, DEFAULT_VISEMES, side), b = labPose(LAB_POSES.find((p) => p.name === 'Phoneme EH')!, DEFAULT_VISEMES, side);
  const ids = [...new Set([...Object.keys(a.landmarks), ...Object.keys(b.landmarks)])].map(Number);
  const fill = (p: Pose) => ({ ...p, ...(process.env.NOACT ? { muscles: {} } : {}), landmarks: Object.fromEntries(ids.map((id) => [id, p.landmarks[id] ?? [0, 0, 0]])) });
  const smile: Pose = { jaw: (2 * Math.PI) / 180, landmarks: {}, muscles: { ...both('zygomaticus major', 0.9), ...both('levator labii', 0.3), ...both('risorius', 0.3) } };
  const frown: Pose = { jaw: 0, landmarks: {}, muscles: { ...both('corrugator', 1), ...both('depressor anguli oris', 0.8), ...both('depressor labii inf.', 0.4) } };
  const streams: Record<string, [Pose, Pose]> = { webcam: [fill(a), fill(b)], muscles: [smile, frown] };
  for (const [name, [A, B]] of Object.entries(streams)) {
    sim.reset(); sim.setPose(NEUTRAL); sim.step();
    const ms: number[] = []; let its = 0, inner = 0;
    for (let f = 0; f < 240; f++) {
      const s = 0.5 - 0.5 * Math.cos((f / 60) * 2 * Math.PI) + 0.02 * Math.sin(f * 1.7);
      const t = performance.now(); sim.setPose(lerpPose(A, B, s)); const res = sim.step(); ms.push(performance.now() - t); its += res.iters; inner += res.innerIters ?? 0;
    }
    ms.sort((p, q) => p - q);
    const r = { stream: name, meanMs: +(ms.reduce((p, q) => p + q, 0) / ms.length).toFixed(1), p50: +ms[120].toFixed(1), p95: +ms[228].toFixed(1), iters: +(its / 240).toFixed(2), inner: +(inner / 240).toFixed(2) };
    out[`speed_${name}`] = r;
    console.log(JSON.stringify(r));
  }
}

if (part === 'all' || part === 'express') {
  const A0 = 0.6, W = 0.6;
  const N = sim.mesh.nSurf, ids = Array.from({ length: Math.min(N, 468) }, (_, i) => i);
  const tmp = new Float64Array(3);
  const disp = () => ids.flatMap((id) => { sim.carrier(id, 0, tmp, 0); return [0, 1, 2].map((c) => sim.x[id * 3 + c] - tmp[c]); });
  const runAct = (act: Record<string, number>) => {
    sim.reset(); sim.setPose(NEUTRAL); sim.step();
    const tgt: Pose = { jaw: 0, landmarks: {}, muscles: act };
    for (let f = 1; f <= 60; f++) { sim.setPose(lerpPose(NEUTRAL, tgt, minJerk(Math.min(1, f / 20)))); sim.step(); }
    return disp();
  };
  const tb = performance.now();
  const rest0 = runAct({});
  const basis = names.map((n) => runAct({ [n]: A0 }).map((v, k) => v - rest0[k]));
  const basisMs = performance.now() - tb;
  const peak = names.map((n, i) => { let m = 0; for (let k = 0; k < basis[i].length; k += 3) m = Math.max(m, Math.hypot(basis[i][k], basis[i][k + 1], basis[i][k + 2])); return [n, +(m * 1e3).toFixed(2)]; });
  out.basisPeakMm = Object.fromEntries(peak);
  const lsq = (J: number[][], r: number[], hi: number) => {
    const n = J.length;
    const JtJ = J.map((ci) => J.map((cj) => ci.reduce((s, v, k) => s + v * cj[k], 0)));
    const Jtr = J.map((ci) => ci.reduce((s, v, k) => s + v * r[k], 0));
    for (let i = 0; i < n; i++) JtJ[i][i] += 1e-3 * (JtJ[i][i] + 1e-12);
    const x = new Array(n).fill(0);
    for (let it = 0; it < 2000; it++) for (let i = 0; i < n; i++) {
      let g = -Jtr[i]; for (let k = 0; k < n; k++) g += JtJ[i][k] * x[k];
      x[i] = Math.min(hi, Math.max(0, x[i] - g / JtJ[i][i]));
    }
    return x;
  };
  const score = (s: number[], P: number[]) => {
    let e2 = 0, p2 = 0, s2 = 0, sp = 0;
    for (let k = 0; k < P.length; k++) { e2 += (s[k] - P[k]) ** 2; p2 += P[k] ** 2; s2 += s[k] ** 2; sp += s[k] * P[k]; }
    return { relErr: Math.sqrt(e2 / p2), cos: sp / Math.sqrt(s2 * p2 + 1e-30), rmsErrMm: Math.sqrt(e2 / (P.length / 3)) * 1e3 };
  };
  const skip = new Set(['jawOpen', 'mouthClose', 'cheekPuff']);
  const rows: any[] = [];
  for (const [shape, s] of Object.entries(ARKIT_SHAPES_FULL)) {
    if (skip.has(shape)) continue;
    const P = ids.flatMap((id) => (s.d[id] ?? [0, 0, 0]).map((v) => v * W * 1e-3));
    const c = lsq(basis, P, +(process.env.HI ?? 1) / A0);
    const act: Record<string, number> = {};
    names.forEach((n, i) => { if (c[i] * A0 > 1e-3) act[n] = +(c[i] * A0).toFixed(3) });  // HI > 1 (linear only): pattern, not strength
    const lin = basis[0].map((_, k) => basis.reduce((acc, b, i) => acc + c[i] * b[k], 0));
    const sNl = process.env.LINONLY ? lin : runAct(act).map((v, k) => v - rest0[k]);
    const L = score(lin, P), NL = score(sNl, P);
    const top = Object.entries(act).sort((p, q) => q[1] - p[1]).slice(0, 3).map(([n, a]) => `${n} ${a}`).join(', ');
    rows.push({ shape, linRelErr: +L.relErr.toFixed(3), relErr: +NL.relErr.toFixed(3), cos: +NL.cos.toFixed(3), rmsErrMm: +NL.rmsErrMm.toFixed(2), top });
    console.log(JSON.stringify(rows[rows.length - 1]));
  }
  const mean = (k: string) => +(rows.reduce((p, r) => p + r[k], 0) / rows.length).toFixed(3);
  out.express = { shapes: rows.length, meanRelErr: mean('relErr'), meanLinRelErr: mean('linRelErr'), meanCos: mean('cos'), meanRmsErrMm: mean('rmsErrMm'), basisSeconds: +(basisMs / 1e3).toFixed(1) };
  out.expressRows = rows;
  console.log(JSON.stringify(out.express));
}
mkdirSync(new URL('./results/', import.meta.url), { recursive: true });
writeFileSync(new URL(`./results/muscle-realism-${which}${process.env.TAG ? '-' + process.env.TAG : ''}.json`, import.meta.url), JSON.stringify(out, null, 1));
