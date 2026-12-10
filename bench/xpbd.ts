// XPBD vs the app's FEM solver (L-BFGS on the backward-Euler incremental potential), same mesh,
// material energy, attachments and targets. Decision log section 23.
// Run: npx tsx bench/xpbd.ts   (writes bench/results/xpbd.json and xpbd.md)
//
// D  dynamic: the S2 transition of bench.ts (jaw 0.2 rad + lip targets, 0.3 s min-jerk, 24 frames
//    at 60 Hz). References: converged Newton backward Euler, one step per frame (what the app
//    solves) and 20 substeps per frame (closer to the continuous motion, what XPBD substeps aim at).
// Q  quasi-static: hold a random target pose (bench.ts S1 seeds) and step at 60 Hz until the
//    skin is within 0.1 mm of the static equilibrium (Newton, h = inf). XPBD has no static mode
//    (compliance / h^2 -> 0 makes every constraint rigid), so it must reach rest through dynamics.
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { FaceSim, lerpPose, minJerk, NEUTRAL, type Pose } from '../src/sim/faceSim';
import { CONTROL_LANDMARKS } from '../src/sim/landmarks';
import { SolverCache, solveLbfgs, solveNewton } from '../src/sim/solvers';
import { stepXPBD } from '../src/sim/xpbd';
import type { StepState, TetModel } from '../src/sim/model';

const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
const OPTS = { boneMode: 'penalty' as const, collision: false as const };
const skinErr = (sim: FaceSim, x: Float64Array, ref: Float64Array) => {
  let s = 0, mx = 0;
  for (let i = 0; i < sim.mesh.nSurf; i++) {
    const d = Math.hypot(x[i * 3] - ref[i * 3], x[i * 3 + 1] - ref[i * 3 + 1], x[i * 3 + 2] - ref[i * 3 + 2]);
    s += d * d; mx = Math.max(mx, d);
  }
  return { rms: Math.sqrt(s / sim.mesh.nSurf) * 1e3, max: mx * 1e3 };
};
const reference = (m: TetModel, st: StepState, x0: Float64Array, c: SolverCache) => {
  const x = x0.slice();
  solveNewton(m, st, x, { maxIters: 100, gradTol: 1e-9, project: true, precond: 'laplacian', maxCG: 2000 }, c);
  return x;
};
type Stepper = (sim: FaceSim, st: StepState, cache: SolverCache) => { x: Float64Array; ms: number };
const xpbd = (substeps: number, iters: number): Stepper => (sim, st) => {
  const x = new Float64Array(sim.x.length);
  const r = stepXPBD(sim.model, st, sim.x, sim.v, x, { substeps, iters });
  return { x, ms: r.computeMs };
};
const lbfgs = (iters: number): Stepper => (sim, st, cache) => {
  const x = sim.x.slice();
  const r = solveLbfgs(sim.model, st, x, { maxIters: iters, gradTol: 1e-7, history: 8, h0: 'mu2lam' }, cache);
  return { x, ms: r.computeMs };
};
const METHODS: [string, Stepper][] = [
  ['L-BFGS (app), 5 it', lbfgs(5)], ['L-BFGS (app), 10 it', lbfgs(10)], ['L-BFGS (app), 20 it', lbfgs(20)],
  ['XPBD 1 substep x 5 it', xpbd(1, 5)], ['XPBD 1 x 20 it', xpbd(1, 20)], ['XPBD 1 x 100 it', xpbd(1, 100)],
  ['XPBD 5 substeps x 1 it', xpbd(5, 1)], ['XPBD 10 x 1 it', xpbd(10, 1)], ['XPBD 20 x 1 it', xpbd(20, 1)], ['XPBD 20 x 5 it', xpbd(20, 5)], ['XPBD 100 x 1 it', xpbd(100, 1)],
];

// ------------------------------------------------------------------ D
const target: Pose = { jaw: 0.2, landmarks: { 61: [-0.006, 0.007, -0.003], 291: [0.006, 0.007, -0.003], 0: [0, 0.002, 0.002], 17: [0, -0.002, 0.002] } };
const frames = 24;
const poseAt = (f: number) => lerpPose(NEUTRAL, target, minJerk((f / 60) / 0.3));
const refSim = new FaceSim(obj, { ...OPTS, h: 1 / 60 });
const cache = new SolverCache(refSim.model);
const refTraj: Float64Array[] = [];
for (let f = 1; f <= frames; f++) {
  refSim.setPose(poseAt(f));
  const x = reference(refSim.model, refSim.stepState(), refSim.x, cache);
  for (let i = 0; i < x.length; i++) refSim.v[i] = (x[i] - refSim.x[i]) * 60;
  refSim.x.set(x);
  refTraj.push(x.slice());
}
// fine reference: 20 backward-Euler substeps per frame (closer to the continuous dynamics;
// XPBD with substeps approximates this one, not the single 1/60 s step)
const SUB = 20;
const fineSim = new FaceSim(obj, { ...OPTS, h: 1 / (60 * SUB) });
const fineTraj: Float64Array[] = [];
for (let f = 1; f <= frames; f++) {
  fineSim.setPose(poseAt(f));
  for (let s = 0; s < SUB; s++) {
    // small steps are mass-dominated and well conditioned: L-BFGS to |grad| < 1e-9 N is exact
    const x = fineSim.x.slice();
    solveLbfgs(fineSim.model, fineSim.stepState(), x, { maxIters: 400, gradTol: 1e-9, history: 8, h0: 'mu2lam' }, cache);
    for (let i = 0; i < x.length; i++) fineSim.v[i] = (x[i] - fineSim.x[i]) * 60 * SUB;
    fineSim.x.set(x);
  }
  fineTraj.push(fineSim.x.slice());
  console.log('fine frame', f);
}
console.log('fine reference done');
// peak motion of the reference (to put errors in proportion)
let peak = 0;
{ const r0 = refSim.mesh.rest; const xe = refTraj[frames - 1]; for (let i = 0; i < refSim.mesh.nSurf; i++) peak = Math.max(peak, Math.hypot(xe[i * 3] - r0[i * 3], xe[i * 3 + 1] - r0[i * 3 + 1], xe[i * 3 + 2] - r0[i * 3 + 2]) * 1e3); }
const D: { method: string; msPerFrame: number; rms: number; max: number; rmsFine: number; minJ: number }[] = [];
for (const [name, run] of METHODS) {
  const sim = new FaceSim(obj, { ...OPTS, h: 1 / 60 });
  sim.setPose(poseAt(1));
  run(sim, sim.stepState(), cache); // warm factors / JIT
  sim.x.set(sim.mesh.rest); sim.v.fill(0);
  let ms = 0, s2 = 0, mx = 0, minJ = Infinity, sf = 0;
  for (let f = 1; f <= frames; f++) {
    sim.setPose(poseAt(f));
    const r = run(sim, sim.stepState(), cache);
    ms += r.ms;
    for (let i = 0; i < r.x.length; i++) sim.v[i] = (r.x[i] - sim.x[i]) * 60;
    sim.x.set(r.x);
    const e = skinErr(sim, r.x, refTraj[f - 1]);
    s2 += e.rms * e.rms; mx = Math.max(mx, e.max);
    sf += skinErr(sim, r.x, fineTraj[f - 1]).rms ** 2;
  }
  // smallest volume ratio J over all tets at the end (inversion check)
  const m = sim.model, F = new Float64Array(9);
  for (let e = 0; e < m.nt; e++) {
    F.fill(0);
    for (let a = 0; a < 4; a++) for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) F[i * 3 + j] += sim.x[m.tets[e * 4 + a] * 3 + i] * m.grad[e * 12 + a * 3 + j];
    const J = F[0] * (F[4] * F[8] - F[5] * F[7]) - F[1] * (F[3] * F[8] - F[5] * F[6]) + F[2] * (F[3] * F[7] - F[4] * F[6]);
    minJ = Math.min(minJ, J);
  }
  D.push({ method: name, msPerFrame: ms / frames, rms: Math.sqrt(s2 / frames), max: mx, rmsFine: Math.sqrt(sf / frames), minJ });
  console.log('D', name, (ms / frames).toFixed(1), 'ms/frame', Math.sqrt(s2 / frames).toFixed(3), 'mm');
}

// ------------------------------------------------------------------ Q
function rng(seed: number) { let s = seed; return () => ((s = (s * 16807) % 2147483647) / 2147483647); }
function randomPose(seed: number): Pose {
  const r = rng(seed), lm: Pose['landmarks'] = {};
  const chosen = CONTROL_LANDMARKS.filter(() => r() < 0.35);
  if (chosen.length === 0) chosen.push(CONTROL_LANDMARKS[0]);
  for (const c of chosen) lm[c.id] = [(r() * 2 - 1) * 0.008, (r() * 2 - 1) * 0.008, (r() * 2 - 1) * 0.004];
  return { jaw: r() * 0.25, landmarks: lm };
}
const QM: [string, Stepper][] = [['L-BFGS (app), 10 it', lbfgs(10)], ['XPBD 1 x 20 it', xpbd(1, 20)], ['XPBD 10 x 1 it', xpbd(10, 1)], ['XPBD 20 x 1 it', xpbd(20, 1)]];
const Q: { method: string; seed: number; frames: number | null; ms: number | null; finalRms: number }[] = [];
const MAXF = 600; // 10 s of simulated time
for (const seed of [11, 23, 37]) {
  const qs = new FaceSim(obj, { ...OPTS, h: Infinity });
  qs.setPose(randomPose(seed));
  const ref = reference(qs.model, qs.stepState(), qs.mesh.rest, new SolverCache(qs.model));
  for (const [name, run] of QM) {
    const sim = new FaceSim(obj, { ...OPTS, h: 1 / 60 });
    sim.setPose(randomPose(seed));
    let ms = 0, hit: number | null = null, hitMs: number | null = null, last = Infinity;
    for (let f = 1; f <= MAXF; f++) {
      const r = run(sim, sim.stepState(), cache);
      ms += r.ms;
      for (let i = 0; i < r.x.length; i++) sim.v[i] = (r.x[i] - sim.x[i]) * 60;
      sim.x.set(r.x);
      last = skinErr(sim, r.x, ref).rms;
      if (last < 0.1) { hit = f; hitMs = ms; break; }
    }
    Q.push({ method: name, seed, frames: hit, ms: hitMs, finalRms: last });
    console.log('Q', seed, name, hit, hitMs?.toFixed(0), last.toFixed(3));
  }
}

mkdirSync(new URL('./results/', import.meta.url), { recursive: true });
const meta = { date: new Date().toISOString(), node: process.version, nodes: refSim.mesh.nNodes, tets: refSim.model.nt, peakMotionMm: peak };
writeFileSync(new URL('./results/xpbd.json', import.meta.url), JSON.stringify({ meta, D, Q }, null, 1));
let md = `# XPBD vs FEM (L-BFGS)\n\n${meta.date}, Node ${meta.node}, ${meta.nodes} nodes / ${meta.tets} tets, collisions off, same stable neo-Hookean energy. Peak skin motion of the reference: ${peak.toFixed(1)} mm.\n\n`;
md += `## D dynamic 60 Hz (bench S2 transition), error vs converged backward Euler\n\n| method | ms/frame | RMS err vs BE 60 Hz (mm) | max err (mm) | RMS err vs BE 20 substeps (mm) | min J at end |\n|---|---|---|---|---|---|\n`;
for (const r of D) md += `| ${r.method} | ${r.msPerFrame.toFixed(1)} | ${r.rms.toFixed(3)} | ${r.max.toFixed(3)} | ${r.rmsFine.toFixed(3)} | ${r.minJ.toFixed(3)} |\n`;
md += `\n## Q time to settle within 0.1 mm RMS of the static pose (60 Hz frames, max ${MAXF})\n\n| method | seed | frames | compute ms | final RMS (mm) |\n|---|---|---|---|---|\n`;
for (const r of Q) md += `| ${r.method} | ${r.seed} | ${r.frames ?? 'not reached'} | ${r.ms === null ? '-' : r.ms.toFixed(0)} | ${r.finalRms.toFixed(3)} |\n`;
writeFileSync(new URL('./results/xpbd.md', import.meta.url), md);
console.log(md);
